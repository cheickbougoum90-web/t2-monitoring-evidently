import json
import pandas as pd
from evidently import Report, Dataset, DataDefinition
from evidently.presets import DataDriftPreset

df = pd.read_csv("features.csv")
cols = ["luminosite", "contraste", "nettete"] + [f"pca_{i}" for i in range(5)]
dd = DataDefinition(numerical_columns=cols)
tr = (df.split == "train").values
ref = Dataset.from_pandas(df[tr][cols].reset_index(drop=True), data_definition=dd)

cas = [("aucune", 0.0), ("lumiere", 0.3), ("flou", 2.0), ("bruit", 25.0)]
out = {}
for cond, niv in cas:
    g = df[(~tr) & (df.condition == cond) & (df.niveau == niv)]
    cur = Dataset.from_pandas(g[cols].reset_index(drop=True), data_definition=dd)
    m = json.loads(Report([DataDriftPreset()]).run(cur, ref).json())["metrics"]
    out[f"{cond} {niv:g}"] = [round(x["value"], 2) for x in m[1:1 + len(cols)]]
print(pd.DataFrame(out, index=cols).to_string())
