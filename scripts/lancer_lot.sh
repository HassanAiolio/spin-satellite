#!/bin/bash
# usage : bash scripts/lancer_lot.sh lots/test.txt
# chaque ligne du lot est une commande complète, avec --sortie en dernier

lot=$1
export echecs=logslurms/echecs_$(basename "$lot")
mkdir -p logslurms
rm -f "$echecs"

# un calcul par coeur physique, et un seul thread par calcul
coeurs=$(lscpu -p=CORE,SOCKET | grep -v '^#' | sort -u | wc -l)
export OMP_NUM_THREADS=1
echo "$(grep -c . "$lot") entrainements sur $coeurs coeurs"

lancer() {
    # --sortie est à la fin, donc basename me donne le nom du run
    nom=$(basename "$1")
    if bash -c "$1" > "logslurms/$nom.log" 2>&1; then
        echo "fini : $nom"
    else
        echo "ECHEC : $nom"
        echo "$nom" >> "$echecs"
    fi
}
export -f lancer

# train.py saute tout seul les runs déjà finis, je peux donc relancer le même lot
grep . "$lot" | xargs -d '\n' -P "$coeurs" -I {} bash -c 'lancer "$1"' _ {}

if [ -f "$echecs" ]; then
    echo "runs en echec :"
    cat "$echecs"
else
    echo "aucun echec"
fi
