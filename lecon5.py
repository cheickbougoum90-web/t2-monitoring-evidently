import shutil, datetime
import numpy as np, pandas as pd, joblib
from evidently import Report, Dataset, DataDefinition, MulticlassClassification
from evidently.metrics import ValueDrift, Accuracy
from evidently.tests import lt, gte
from evidently.ui.workspace import Workspace
from evidently.sdk.models import PanelMetric
from evidently.sdk.panels import DashboardPanelPlot

df = pd.read_csv("features.csv")
df["pred"] = joblib.load("clf.joblib").predict(np.load("embeddings.npy"))
cols = ["luminosite", "contraste", "nettete"] + [f"pca_{i}" for i in range(5)]
dd = DataDefinition(numerical_columns=cols,
                    classification=[MulticlassClassification(target="label", prediction_labels="pred")])
tr = (df.split == "train").values
def ds(d):
    return Dataset.from_pandas(d[cols + ["label", "pred"]].reset_index(drop=True), data_definition=dd)
ref = ds(df[tr])

ORDRE = [("aucune", 0.0), ("lumiere", 0.7), ("bruit", 10.0), ("lumiere", 0.5), ("lumiere", 0.3),
         ("flou", 2.0), ("bruit", 25.0), ("flou", 4.0), ("flou", 8.0), ("bruit", 50.0)]

shutil.rmtree("workspace", ignore_errors=True)
ws = Workspace.create("workspace")
projet = ws.create_project("Monitoring iBean", description="Drift et performance du classificateur de feuilles de haricot")

debut = datetime.datetime(2026, 12, 1)
for i, (cond, niv) in enumerate(ORDRE):
    g = df[(~tr) & (df.condition == cond) & (df.niveau == niv)]
    metriques = [ValueDrift(column=c, method="wasserstein", tests=[lt(0.3)]) for c in cols]
    metriques.append(Accuracy(tests=[gte(0.815)]))
    snap = Report(metriques).run(ds(g), ref, timestamp=debut + datetime.timedelta(days=i),
                                 name=f"jour {i + 1} : {cond} {niv:g}")
    ws.add_run(projet.id, snap)
    print("snapshot ajouté :", f"jour {i + 1}", cond, niv)

def panneau(titre, sous_titre, valeurs, tab):
    try:
        projet.dashboard.add_panel(
            DashboardPanelPlot(title=titre, subtitle=sous_titre, size="full", values=valeurs,
                               plot_params={"plot_type": "line"}), tab=tab)
        print("panneau ajouté :", titre)
    except Exception as e:
        print("ERREUR panneau", titre, "->", repr(e))

panneau("Drift des embeddings", "Distance de Wasserstein par composante PCA (bruit normal : environ 0,1)",
        [PanelMetric(legend=f"pca_{i}", metric="ValueDrift", metric_labels={"column": f"pca_{i}"}) for i in range(5)],
        "Drift")
panneau("Drift des métadonnées d'image", "Luminosité, contraste, netteté",
        [PanelMetric(legend=c, metric="ValueDrift", metric_labels={"column": c}) for c in cols[:3]],
        "Drift")
panneau("Exactitude du modèle", "Chute de performance (avertissement sous 0,815)",
        [PanelMetric(legend="exactitude", metric="Accuracy")], "Performance")
projet.save()
print("OK : projet", projet.id)
