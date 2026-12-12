import json
import numpy as np, pandas as pd, joblib
import plotly.graph_objects as go
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from evidently import Report, Dataset, DataDefinition
from evidently.presets import DataDriftPreset

df = pd.read_csv("features.csv")
emb = np.load("embeddings.npy")
tr = (df.split == "train").values

clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
clf.fit(emb[tr], df.label[tr])
joblib.dump(clf, "clf.joblib")
df["pred"] = clf.predict(emb)
print("exactitude sur train :", round(accuracy_score(df.label[tr], df.pred[tr]), 3))

cols = ["luminosite", "contraste", "nettete"] + [f"pca_{i}" for i in range(5)]
dd = DataDefinition(numerical_columns=cols)
ref = Dataset.from_pandas(df[tr][cols].reset_index(drop=True), data_definition=dd)

rows = []
for (cond, niv), g in df[~tr].groupby(["condition", "niveau"], sort=False):
    cur = Dataset.from_pandas(g[cols].reset_index(drop=True), data_definition=dd)
    snap = Report([DataDriftPreset()]).run(cur, ref)
    part = json.loads(snap.json())["metrics"][0]["value"]["share"]
    rows.append({"condition": cond, "niveau": niv,
                 "exactitude": round(accuracy_score(g.label, g.pred), 3),
                 "f1_macro": round(f1_score(g.label, g.pred, average="macro"), 3),
                 "part_drift": round(part, 2)})
res = pd.DataFrame(rows)
res.to_csv("courbe.csv", index=False)
print(res.to_string(index=False))

base = res[res.condition == "aucune"].iloc[0]
fig = go.Figure()
for cond in ["lumiere", "flou", "bruit"]:
    sub = res[res.condition == cond]
    ys = [base.exactitude] + sub.exactitude.tolist()
    fig.add_trace(go.Scatter(x=["aucune", "niveau 1", "niveau 2", "niveau 3"], y=ys, mode="lines+markers", name=cond))
fig.update_layout(title="Exactitude selon la sévérité de la dégradation", yaxis_title="exactitude")
fig.write_html("courbe_exactitude.html")
print("OK : courbe_exactitude.html")
