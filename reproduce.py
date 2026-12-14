"""Python reproduction of Chicco & Jurman (2020), BMC Med Inform Decis Mak 20:16."""
import warnings, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (matthews_corrcoef, f1_score, accuracy_score, recall_score,
                             average_precision_score, roc_auc_score)
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")

RUNS, SEED = 100, 42
COLS = ["MCC", "F1", "accuracy", "TP_rate", "TN_rate", "PR_AUC", "ROC_AUC"]
df = pd.read_csv("data/S1Data_EDITED2.csv")
y = df.DEATH_EVENT.values
X = df.drop(columns=["DEATH_EVENT", "TIME_DAYS", "TIME_MONTH"])
TOP2 = ["ejection_fraction", "serum_creatinine"]
scaled = lambda m: make_pipeline(StandardScaler(), m)

def scores(yte, s):
    p = (s >= 0.5).astype(int)
    return [matthews_corrcoef(yte, p), f1_score(yte, p), accuracy_score(yte, p), recall_score(yte, p),
            recall_score(yte, p, pos_label=0), average_precision_score(yte, s), roc_auc_score(yte, s)]

def predict(m, A):
    if hasattr(m, "predict_proba"): return m.predict_proba(A)[:, 1]
    return m.predict(A).astype(float)

def evaluate(build, data, train, val=0.0):
    """Mean over RUNS random splits. build(seed) returns a list of candidate models."""
    out = []
    for r in range(RUNS):
        idx = np.random.RandomState(SEED + r).permutation(len(y))
        a, b = round(len(y) * train), round(len(y) * (train + val))
        tr, va, te = idx[:a], idx[a:b], idx[b:]
        models = [m.fit(data.iloc[tr], y[tr]) for m in build(r)]
        best = models[0] if len(models) == 1 else max(
            models, key=lambda m: matthews_corrcoef(y[va], predict(m, data.iloc[va]) >= 0.5))
        out.append(scores(y[te], predict(best, data.iloc[te])))
    return dict(zip(COLS, np.mean(out, axis=0)))

# Table 4: all clinical features (without follow-up time)
ALL = {
 "Random forests": (lambda s: [RandomForestClassifier(500, random_state=s)], .8, 0),
 "Decision tree": (lambda s: [DecisionTreeClassifier(max_depth=3, random_state=s)], .8, 0),
 "Gradient boosting": (lambda s: [XGBClassifier(n_estimators=2, max_depth=2, learning_rate=1.0, random_state=s, n_jobs=1)], .8, 0),
 "Linear regression": (lambda s: [LinearRegression()], .8, 0),
 "One rule": (lambda s: [DecisionTreeClassifier(max_depth=1, random_state=s)], .8, 0),
 "Artificial neural network": (lambda s: [scaled(MLPClassifier((h,), max_iter=300, random_state=s)) for h in (10, 100)], .6, .2),
 "Naive Bayes": (lambda s: [GaussianNB()], .8, 0),
 "SVM radial": (lambda s: [scaled(SVC(C=c, probability=True, random_state=s)) for c in (.001,.01,.1,1,10)], .6, .2),
 "SVM linear": (lambda s: [scaled(SVC(kernel="linear", C=c, probability=True, random_state=s)) for c in (.001,.01,.1,1,10)], .6, .2),
 "k-nearest neighbors": (lambda s: [KNeighborsClassifier(k) for k in range(1, 11)], .6, .2),
}
P = {"Random forests": [.384,.547,.740,.491,.864,.657,.800], "Decision tree": [.376,.554,.737,.532,.831,.506,.681],
     "Gradient boosting": [.367,.527,.738,.477,.860,.594,.754], "Linear regression": [.332,.475,.730,.394,.892,.495,.643],
     "One rule": [.319,.465,.729,.383,.892,.482,.637], "Artificial neural network": [.262,.483,.680,.428,.815,.750,.559],
     "Naive Bayes": [.224,.364,.696,.279,.898,.437,.589], "SVM radial": [.159,.182,.690,.122,.967,.587,.749],
     "SVM linear": [.107,.115,.684,.072,.981,.594,.754], "k-nearest neighbors": [-.025,.148,.624,.121,.866,.323,.493]}
# Table 9: two features. The paper's F1 and accuracy columns look swapped, so they are swapped back here.
P2 = {"Random forests": [.418,.585,.754,.541,.855,.541,.698], "Gradient boosting": [.414,.585,.750,.550,.845,.673,.792],
      "SVM radial": [.348,.543,.720,.519,.816,.494,.667]}
# Table 11: follow-up month included
P3 = {"LR, EF + creatinine + month": [.616,.719,.838,.785,.860,.617,.822], "LR, all features": [.607,.714,.833,.780,.856,.612,.818]}

rows = []
def record(table, name, ours, paper):
    for c, pv in zip(COLS, paper):
        rows.append({"table": table, "model": name, "metric": c, "paper": pv, "ours": round(ours[c], 3),
                     "difference": round(ours[c] - pv, 3)})
    print(table, name, {c: round(v, 3) for c, v in ours.items()}, flush=True)

for n, (build, tr, va) in ALL.items():
    record("Table 4", n, evaluate(build, X, tr, va), P[n])
TWO = {"Random forests": ALL["Random forests"][0],
       "Gradient boosting": lambda s: [XGBClassifier(n_estimators=25, random_state=s, n_jobs=1)],
       "SVM radial": lambda s: [scaled(SVC(probability=True, random_state=s))]}
for n, build in TWO.items():
    record("Table 9", n, evaluate(build, X[TOP2], .7), P2[n])
month = pd.get_dummies(df.TIME_MONTH, prefix="month", drop_first=True, dtype=float)
lr = lambda s: [LogisticRegression(C=1e6, max_iter=5000)]
for n, data in zip(P3, [X[TOP2].join(month), X.join(month)]):
    record("Table 11", n, evaluate(lr, data, .7), P3[n])

res = pd.DataFrame(rows); res.to_csv("results/comparison.csv", index=False)
print("\nMean absolute difference:\n", res.assign(d=res.difference.abs()).groupby("table").d.mean().round(3))
