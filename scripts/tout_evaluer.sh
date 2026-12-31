#!/bin/bash
# usage : bash scripts/tout_evaluer.sh test
# lit runs/ et remplit resultats/, ensuite python -m src.plots fait les figures et les tableaux
set -e
ensemble=$1

# E1 vient de l'étude : même MLP, seul K change
python -m src.evaluate runs/etude_K{1,5,20}_s0.0_seed? --experience e1 --ensemble "$ensemble"
for e in e2 e3 e4 dissipation controle e5a; do
    python -m src.evaluate runs/${e}_* --experience $e --ensemble "$ensemble"
done
# le MLP large de l'étude, choisi sur la validation : le meilleur MLP que j'ai entraîné
python -m src.evaluate runs/etude_largeur512_it50000_seed? --experience e2_large --ensemble "$ensemble"
python -m scripts.trajectoire_exemple --ensemble "$ensemble"

# les repères sans réseau, avec les degrés choisis sur la validation
python -m scripts.regression --jeu base --degre 2 --ensemble "$ensemble" > /dev/null
python -m scripts.regression --jeu dissipation --degre 3 --ensemble "$ensemble" > /dev/null
python -m scripts.regression --jeu inerties --degre 2 --degre_I 3 --ensemble "$ensemble" > /dev/null
python -m scripts.comparer_observer runs/gru_long_* --ensemble "$ensemble" > /dev/null

# runs/ n'est pas dans le dépôt, je garde donc une copie des courbes d'entraînement de E2
mkdir -p resultats/courbes
for r in runs/e2_*; do
    cp "$r/courbes.csv" "resultats/courbes/$(basename "$r").csv"
done
echo "tout est dans resultats/"
