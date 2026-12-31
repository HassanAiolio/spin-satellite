#!/bin/bash
#SBATCH --job-name=spin
#SBATCH --partition=cpu_prod
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=logslurms/job_%j.out

# usage : sbatch scripts/job.sbatch lots/test.txt online
source .venv/bin/activate
export WANDB_MODE=${2:-offline}
echo "noeud $(hostname), lot $1, wandb $WANDB_MODE"

# je mesure tout le noeud, une seule fois pour tout le lot
codecarbon monitor --tracking-mode machine --offline --country-iso-code FRA --output-dir resultats -- bash scripts/lancer_lot.sh "$1"
