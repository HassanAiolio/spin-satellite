# SPIN

*Satellite Prediction with Informed Networks*. Projet du cours de deep learning, CentraleSupélec, 2026.

Un satellite en panne tourne sur lui-même, et il peut se retourner d'un coup (effet Djanibékov). J'entraîne des réseaux de neurones à prédire ce mouvement pendant 100 secondes, et je regarde si ajouter de la physique dans l'architecture aide à prédire plus loin.

Je compare trois modèles :

- un MLP, qui prédit la variation entre deux instants ;
- une Neural ODE, qui apprend la pente du mouvement et laisse un solveur avancer dans le temps ;
- un réseau hamiltonien, qui apprend une énergie dont on déduit le mouvement.

## Résultats

Le temps valide est l'instant où l'erreur dépasse 10 %. Il est limité à 100 s. Moyenne sur l'ensemble de test, avec 3 seeds.

| Modèle | Satellite rigide | Satellite souple (perd de l'énergie) |
|---|---|---|
| Réseau hamiltonien | 94,0 s | 18,1 s |
| Réseau hamiltonien avec freinage | 92,0 s | 97,7 s |
| Neural ODE | 46,2 s | 53,3 s |
| MLP, 1 pas | 44,1 s | 43,8 s |

Les détails et les limites sont dans le rapport (`rapport/main.tex`). Les chiffres viennent des fichiers de `resultats/`.

## Installation

J'ai utilisé Python 3.12 et 3.13.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
```

Les courbes d'entraînement partent sur wandb. Pour s'en passer, mettre la variable d'environnement `WANDB_MODE` à `offline`.

## Données

Elles sont simulées, donc je ne les mets pas dans le dépôt. Les seeds sont fixées dans le code et ces trois commandes les recréent (environ 150 Mo) :

```bash
python -m scripts.make_data --jeu base           # satellite rigide
python -m scripts.make_data --jeu dissipation    # satellite souple
python -m scripts.make_data --jeu inerties       # un satellite différent par trajectoire
```

## Entraîner et évaluer un modèle

Le MLP à un pas est le plus rapide, environ 2 minutes. Le réseau hamiltonien demande environ 50 minutes.

```bash
python -m src.train --config configs/final_mlp_K1.yaml --seed 1 --sortie runs/essai_mlpK1_seed1
python -m src.evaluate runs/essai_mlpK1_seed1 --experience essai --ensemble test
```

La première commande écrit les poids et les courbes dans `runs/essai_mlpK1_seed1`. La seconde écrit `resultats/essai.csv`, avec une ligne par trajectoire.

Le GRU, pour un satellite inconnu, a son propre script :

```bash
python -m src.train_obs --config configs/gru.yaml --seed 1 --sortie runs/gru_long_s0.05_seed1
```

## Refaire tout le rapport

Chaque fichier de `lots/` contient une liste d'entraînements, un par ligne. Je les ai lancés sur le DCE, le centre de calcul de l'école, avec Slurm :

```bash
sbatch scripts/job.sbatch lots/final.txt
```

Il faut les lots `etudes`, `complement`, `final` et `dissipatif`, le GRU avec les seeds 1 à 3, et `recherche` pour refaire le choix des réglages. Ensuite :

```bash
bash scripts/tout_evaluer.sh test    # remplit resultats/
python -m src.plots test             # refait les figures et les tableaux
```

Les figures du rapport se refont aussi sans rien entraîner, avec la seconde commande, car `resultats/` est dans le dépôt.

## Organisation

```
src/         simulateur, données, modèles, entraînement, évaluation, figures
scripts/     génération des données, régression, comparaisons, lancement sur le DCE
configs/     réglages de chaque modèle (final_* : ceux du rapport)
lots/        listes d'entraînements
tests/       tests du simulateur, des modèles et de l'évaluation
resultats/   chiffres du rapport, en CSV et NPZ
figs/        figures
rapport/     source LaTeX du rapport
```

`data/` et `runs/` sont créés par les commandes et ne sont pas dans le dépôt.
