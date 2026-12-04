#!/usr/bin/env bash
#SBATCH --job-name=gdi-arm-fusion
#SBATCH --account=iucp
#SBATCH --partition=p02
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --exclude=DIS04,DIS05,DIS06
#SBATCH --output=job-%j.log
set -eu
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$HOME/gdi-stt692-full-20261031/vendor"
exec /usr/bin/python3.8 -u -B run.py "$1"
