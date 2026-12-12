import pandas as pd
import monitoring as M

df = pd.read_csv("features_nouveaux.csv")
ref = M.reference()
res = []
for (cond, niv), g in df.groupby(["condition", "niveau"], sort=False):
    r = M.evaluer(g, f"nouveau_{cond}_{niv:g}", ref)
    res.append(r)
    print(r["journal"])
    with open("alertes.log", "a", encoding="utf-8") as f:
        f.write(r["journal"] + "\n")
print(pd.DataFrame(res).drop(columns="journal").to_string(index=False))
