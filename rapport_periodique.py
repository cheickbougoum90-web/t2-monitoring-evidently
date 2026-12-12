import sys, os, json, html, datetime
import numpy as np, pandas as pd, joblib
import monitoring as M

ORDRE = [("aucune", 0.0), ("lumiere", 0.7), ("bruit", 10.0), ("lumiere", 0.5), ("lumiere", 0.3),
         ("flou", 2.0), ("bruit", 25.0), ("flou", 4.0), ("flou", 8.0), ("bruit", 50.0)]
ETAT, HISTO = "etat_periodique.json", "historique.csv"
COULEUR = {"OK": "#2e7d32", "AVERTISSEMENT": "#ef6c00", "CRITIQUE": "#c62828"}

def lots():
    df = pd.read_csv("features.csv")
    df["pred"] = joblib.load("clf.joblib").predict(np.load("embeddings.npy"))
    test = df[df.split == "test"]
    res = [(f"{c}_{n:g}", test[(test.condition == c) & (test.niveau == n)]) for c, n in ORDRE]
    nouv = pd.read_csv("features_nouveaux.csv")
    res += [(f"nouveau_{c}_{n:g}", g) for (c, n), g in nouv.groupby(["condition", "niveau"], sort=False)]
    return res

def page(histo, dernier, prefixe_lien):
    lignes = ""
    for _, r in histo.tail(15).iloc[::-1].iterrows():
        c = COULEUR[r["final"]]
        lignes += (f"<tr><td>{html.escape(str(r['date']))}</td><td>{html.escape(str(r['lot']))}</td>"
                   f"<td>{r['D']}</td><td>{r['exactitude']}</td><td>{r['alerte_data']}</td>"
                   f"<td>{r['alerte_perf']}</td><td style='color:{c};font-weight:bold'>{r['final']}</td>"
                   f"<td>{html.escape(str(r['cause']))}</td></tr>")
    c = COULEUR[dernier["final"]]
    return f"""<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8"><title>Rapport périodique</title>
<style>body{{font-family:sans-serif;max-width:1000px;margin:30px auto;padding:0 12px}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccc;padding:6px;text-align:left;font-size:14px}}
th{{background:#eee}}.etat{{border-left:8px solid {c};padding:10px 16px;background:#fafafa}}</style></head><body>
<h1>Rapport périodique : monitoring du classificateur iBean</h1>
<p>Généré le {html.escape(str(dernier['date']))}</p>
<div class="etat"><h2 style="margin:0;color:{c}">État : {dernier['final']}</h2>
<p>Lot évalué : <b>{html.escape(str(dernier['lot']))}</b> | distance D des embeddings : {dernier['D']} |
exactitude : {dernier['exactitude']} (référence {M.ACC_REF})</p>
<p>Cause probable : {html.escape(str(dernier['cause']))}<br>Colonnes en alerte : {html.escape(str(dernier['colonnes']))}</p>
<p><a href="{prefixe_lien}rapports/{html.escape(str(dernier['rapport']))}.html">Rapport détaillé Evidently (tests par colonne)</a></p></div>
<h2>Historique des 15 dernières exécutions</h2>
<table><tr><th>Date</th><th>Lot</th><th>D</th><th>Exactitude</th><th>Alerte data</th><th>Alerte perf.</th><th>Final</th><th>Cause</th></tr>{lignes}</table>
<p style="color:#666;font-size:13px">Seuils : colonne &gt; {M.SEUIL_COL}, D &gt; {M.D_AVERT} (avertissement) ou {M.D_CRIT} (critique),
chute d'exactitude &gt; {M.CHUTE_AVERT} ou {M.CHUTE_CRIT}. Les lots sont simulés pour la démonstration.</p></body></html>"""

i = json.load(open(ETAT))["i"] if os.path.exists(ETAT) else 0
tous = lots()
nom_lot, lot = tous[i % len(tous)]
json.dump({"i": i + 1}, open(ETAT, "w"))

maintenant = datetime.datetime.now()
nom_rapport = f"periodique_{maintenant:%Y%m%d_%H%M%S}_{nom_lot}"

ws, pid = None, None
try:
    from evidently.ui.workspace import Workspace
    ws = Workspace("workspace")
    pid = ws.search_project("Monitoring iBean")[0].id
except Exception as e:
    print("dashboard non mis à jour :", repr(e))
    ws = None

r = M.evaluer(lot, nom_rapport, M.reference(), ws=ws, projet_id=pid, timestamp=maintenant)
parts = r["journal"].split(" | ")
ligne = {"date": maintenant.isoformat(timespec="seconds"), "lot": nom_lot, "D": r["D"],
         "exactitude": r["exactitude"], "alerte_data": r["alerte_data"], "alerte_perf": r["alerte_perf"],
         "final": r["final"], "colonnes": parts[-2].replace("colonnes: ", ""),
         "cause": parts[-1].replace("cause probable: ", ""), "rapport": nom_rapport}

h = pd.DataFrame([ligne])
h.to_csv(HISTO, mode="a", header=not os.path.exists(HISTO), index=False)
histo = pd.read_csv(HISTO)

if r["final"] != "OK":
    with open("alertes.log", "a", encoding="utf-8") as f:
        f.write(r["journal"] + "\n")
os.makedirs("rapports_periodiques", exist_ok=True)
open("rapport_periodique.html", "w", encoding="utf-8").write(page(histo, ligne, ""))
open(f"rapports_periodiques/rapport_{maintenant:%Y%m%d_%H%M%S}.html", "w", encoding="utf-8").write(page(histo, ligne, "../"))

print(r["journal"])
sys.exit({"OK": 0, "AVERTISSEMENT": 1, "CRITIQUE": 2}[r["final"]])
