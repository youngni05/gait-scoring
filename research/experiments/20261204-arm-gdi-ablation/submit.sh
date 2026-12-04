#!/usr/bin/env bash
#SBATCH --job-name=arm-gdi
#SBATCH --account=iucp
#SBATCH --partition=p02
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --exclude=DIS04,DIS05,DIS06
#SBATCH --output=job-%j.log
set -eu
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec /usr/bin/python3.8 -u train.py "$1"
