import json
import numpy as np, pandas as pd
from evidently import Report, Dataset, DataDefinition
from evidently.presets import DataDriftPreset

def run(n, decalage, nom):
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"luminosite": rng.normal(120, 15, n), "nettete": rng.normal(50, 5, n)})
    cur = pd.DataFrame({"luminosite": rng.normal(120 - decalage, 15, n), "nettete": rng.normal(50, 5, n)})
    dd = DataDefinition(numerical_columns=["luminosite", "nettete"])
    snap = Report([DataDriftPreset()]).run(
        Dataset.from_pandas(cur, data_definition=dd),
        Dataset.from_pandas(ref, data_definition=dd))
    snap.save_html(f"{nom}.html")
    with open(f"{nom}.json", "w") as f:
        f.write(snap.json())
    d = json.load(open(f"{nom}.json"))
    print("=====", nom, f"(n={n}, décalage={decalage})")
    for m in d.get("metrics", []):
        print(m.get("metric_id"), "->", m.get("value"))

run(500, 0, "a_aucun_drift")
run(500, 10, "b_drift_modere")
run(500, 40, "c_drift_fort")
run(5000, 10, "d_modere_grand_n")
