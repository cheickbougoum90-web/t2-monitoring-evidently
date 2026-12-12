# T2 Monitoring de modèles ML avec Evidently AI

Ticket FOR44A_26-164 (Formuloo, Formation IA, sprint S3). Dispositif de monitoring d'un classificateur d'images : détection de data drift et de model drift, niveaux d'alerte, dashboard Evidently et rapport périodique planifié.

## Principe

Un modèle (régression logistique sur embeddings ResNet18 figés, jeu iBean à 3 classes) est surveillé sur des lots dégradés artificiellement (lumière, flou, bruit). Le dispositif distingue deux choses :

* le **data drift** : les données d'entrée ont changé (luminosité, contraste, netteté, 5 composantes PCA des embeddings) ;
* la **dégradation du modèle** : l'exactitude baisse réellement.

Les deux ne vont pas toujours ensemble. Une lumière à 0,3 fait dériver 100 % des colonnes pour 7 points d'exactitude perdus, alors qu'un flou de 2 à 8 fait chuter l'exactitude de 0,688 à 0,438.

## Règles d'alerte

* D = moyenne des 5 distances PCA : avertissement au dessus de 0,3, critique au dessus de 0,8.
* Chute d'exactitude : avertissement au dessus de 6 points, critique au dessus de 15 points.
* Niveau final = le pire des deux signaux.
* Seuil par colonne fixé à 0,3 : avec le réglage par défaut, le test propre déclarait 50 % de colonnes en drift (bruit d'échantillonnage, distances de 0,08 à 0,14).

## Installation

Python 3.12, CPU seul. Les versions sont figées : pandas 3 casse l'import d'Evidently.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --default-timeout=120 --retries 10 -r requirements.txt
```

## Ordre d'exécution

1. `prepare_features.py` : extrait les embeddings et les caractéristiques d'image.
2. `lecon3.py`, `lecon4.py` : rapports de drift et niveaux d'alerte sur les dix dégradations.
3. `prepare_nouveaux.py` puis `valider_nouveaux.py` : validation des seuils sur quatre cas jamais vus.
4. `lecon5.py` : crée le workspace et le dashboard (attention, il recrée le workspace à chaque exécution).
5. `rapport_periodique.py` : rapport planifié, code de sortie 0 (ok), 1 (avertissement), 2 (critique).

`monitoring.py` est le module commun. `lecon1.py` et `lecon3b.py` sont des scripts d'exploration des leçons. Les fichiers volumineux ou régénérables (`embeddings.npy`, modèles `.joblib`, rapports HTML, workspace) ne sont pas versionnés.

Dashboard :

```bash
evidently ui --workspace workspace
```

Puis ouvrir http://localhost:8000.

Planification (cron, dans WSL avec systemd) :

```bash
0 8 * * * cd ~/dev/t2-monitoring && .venv/bin/python rapport_periodique.py
```

## Résultats

Sur quatre cas jamais vus (lumière 0,85, bruit 15, flou 1, flou 3 avec lumière 0,6), le niveau d'alerte final est correct 4 fois sur 4.

## Limites

* Les lots sont simulés : l'axe du temps est ordinal, pas réel.
* 128 images par cas : une image vaut 0,8 point d'exactitude.
* Le modèle est une sonde linéaire sur embeddings, pas le modèle de T1.
* Le signal data sous-estime le bruit, la lumière 0,85 donne un avertissement inoffensif, et la cause affichée est unique même pour un cas combiné.
* Le cron ne tourne que si WSL est actif.

## Réutilisation

Mini-projet CNN (T5) : référence = embeddings du CNN, PCA apprise sur la référence, dégradations comme test de robustesse. Les seuils 0,3 et 0,8 ne se transfèrent pas, ils sont à recalibrer.

## Ressources

* Evidently AI : https://docs.evidentlyai.com
* MLOps Community (YouTube) : https://www.youtube.com/@MLOps
