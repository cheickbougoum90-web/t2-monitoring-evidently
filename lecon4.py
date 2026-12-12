import json, datetime
import numpy as np, pandas as pd, joblib
from sklearn.metrics import accuracy_score
from evidently import Report, Dataset, DataDefinition
from evidently.metrics import ValueDrift
from evidently.tests import lt

SEUIL_COL = 0.3
D_AVERT, D_CRIT = 0.3, 0.8
CHUTE_AVERT, CHUTE_CRIT = 0.06, 0.15
ORDRE = {"OK": 0, "AVERTISSEMENT": 1, "CRITIQUE": 2}

df = pd.read_csv("features.csv")
emb = np.load("embeddings.npy")
df["pred"] = joblib.load("clf.joblib").predict(emb)
cols = ["luminosite", "contraste", "nettete"] + [f"pca_{i}" for i in range(5)]
pcs = [c for c in cols if c.startswith("pca_")]
dd = DataDefinition(numerical_columns=cols)
tr = (df.split == "train").values
ref = Dataset.from_pandas(df[tr][cols].reset_index(drop=True), data_definition=dd)

def pire(a, b):
    return a if ORDRE[a] >= ORDRE[b] else b

def cause(en_alerte):
    if "luminosite" in en_alerte:
        return "changement d'éclairage"
    if "nettete" in en_alerte:
        return "flou ou bruit sur les images"
    if en_alerte:
        return "changement de texture ou de contraste"
    return "contenu des images (embeddings)"

base = df[(~tr) & (df.condition == "aucune")]
acc0 = accuracy_score(base.label, base.pred)
print("exactitude de référence (test propre) :", round(acc0, 3))

lignes, journal = [], []
for (cond, niv), g in df[~tr].groupby(["condition", "niveau"], sort=False):
    nom = f"{cond}_{niv:g}"
    cur = Dataset.from_pandas(g[cols].reset_index(drop=True), data_definition=dd)
    rapport = Report([ValueDrift(column=c, method="wasserstein", tests=[lt(SEUIL_COL)]) for c in cols])
    snap = rapport.run(cur, ref)
    snap.save_html(f"alertes_{nom}.html")
    valeurs = [x["value"] for x in json.loads(snap.json())["metrics"]]
    v = dict(zip(cols, valeurs))

    D = float(np.mean([v[c] for c in pcs]))
    en_alerte = [c for c in cols if v[c] > SEUIL_COL]
    n_data = "CRITIQUE" if D > D_CRIT else ("AVERTISSEMENT" if D > D_AVERT else "OK")
    if en_alerte and n_data == "OK":
        n_data = "AVERTISSEMENT"

    acc = accuracy_score(g.label, g.pred)
    chute = acc0 - acc
    n_perf = "CRITIQUE" if chute > CHUTE_CRIT else ("AVERTISSEMENT" if chute > CHUTE_AVERT else "OK")
    final = pire(n_data, n_perf)

    lignes.append({"condition": nom, "D": round(D, 2), "exactitude": round(acc, 3),
                   "chute": round(chute, 3), "alerte_data": n_data,
                   "alerte_perf": n_perf, "final": final})
    if final != "OK":
        journal.append(f"{datetime.datetime.now().isoformat(timespec='seconds')} | {final} | {nom} | "
                       f"D={D:.2f} | chute exactitude={chute:.3f} | colonnes: {', '.join(en_alerte) or 'aucune'} | "
                       f"cause probable: {cause(en_alerte)}")

res = pd.DataFrame(lignes)
res.to_csv("alertes.csv", index=False)
print(res.to_string(index=False))
with open("alertes.log", "a", encoding="utf-8") as f:
    f.write("\n".join(journal) + "\n")
print("\n" + "\n".join(journal))
