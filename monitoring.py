import os, json, datetime
import numpy as np, pandas as pd, joblib
from sklearn.metrics import accuracy_score
from evidently import Report, Dataset, DataDefinition, MulticlassClassification
from evidently.metrics import ValueDrift, Accuracy
from evidently.tests import lt, gte

SEUIL_COL = 0.3
D_AVERT, D_CRIT = 0.3, 0.8
CHUTE_AVERT, CHUTE_CRIT = 0.06, 0.15
ACC_REF = 0.875
COLS = ["luminosite", "contraste", "nettete"] + [f"pca_{i}" for i in range(5)]
PCS = [c for c in COLS if c.startswith("pca_")]
ORDRE = {"OK": 0, "AVERTISSEMENT": 1, "CRITIQUE": 2}
DD = DataDefinition(numerical_columns=COLS,
                    classification=[MulticlassClassification(target="label", prediction_labels="pred")])

def reference():
    df = pd.read_csv("features.csv")
    df["pred"] = joblib.load("clf.joblib").predict(np.load("embeddings.npy"))
    return df[df.split == "train"]

def _ds(d):
    return Dataset.from_pandas(d[COLS + ["label", "pred"]].reset_index(drop=True), data_definition=DD)

def _pire(a, b):
    return a if ORDRE[a] >= ORDRE[b] else b

def cause(en_alerte):
    if "luminosite" in en_alerte:
        return "changement d'éclairage"
    if "nettete" in en_alerte:
        return "flou ou bruit sur les images"
    if en_alerte:
        return "changement de texture ou de contraste"
    return "contenu des images (embeddings)"

def evaluer(batch, nom, ref, ws=None, projet_id=None, timestamp=None):
    os.makedirs("rapports", exist_ok=True)
    metriques = [ValueDrift(column=c, method="wasserstein", tests=[lt(SEUIL_COL)]) for c in COLS]
    metriques.append(Accuracy(tests=[gte(ACC_REF - CHUTE_AVERT)]))
    snap = Report(metriques).run(_ds(batch), _ds(ref), timestamp=timestamp, name=nom)
    snap.save_html(f"rapports/{nom}.html")
    if ws is not None:
        ws.add_run(projet_id, snap)
    valeurs = [m["value"] for m in json.loads(snap.json())["metrics"]][:len(COLS)]
    v = dict(zip(COLS, valeurs))
    D = float(np.mean([v[c] for c in PCS]))
    en_alerte = [c for c in COLS if v[c] > SEUIL_COL]
    n_data = "CRITIQUE" if D > D_CRIT else ("AVERTISSEMENT" if D > D_AVERT else "OK")
    if en_alerte and n_data == "OK":
        n_data = "AVERTISSEMENT"
    acc = accuracy_score(batch.label, batch.pred)
    chute = ACC_REF - acc
    n_perf = "CRITIQUE" if chute > CHUTE_CRIT else ("AVERTISSEMENT" if chute > CHUTE_AVERT else "OK")
    final = _pire(n_data, n_perf)
    ligne = (f"{datetime.datetime.now().isoformat(timespec='seconds')} | {final} | {nom} | D={D:.2f} | "
             f"chute exactitude={chute:.3f} | colonnes: {', '.join(en_alerte) or 'aucune'} | "
             f"cause probable: {cause(en_alerte)}")
    return {"nom": nom, "D": round(D, 2), "exactitude": round(acc, 3), "chute": round(chute, 3),
            "alerte_data": n_data, "alerte_perf": n_perf, "final": final, "journal": ligne}
