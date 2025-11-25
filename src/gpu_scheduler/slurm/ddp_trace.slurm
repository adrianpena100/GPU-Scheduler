#!/bin/bash
#SBATCH --job-name=ddp-ddp_trace
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH--cpus-per-task=4
#SBATCH --time=01:00:00

module load anaconda
conda activate yourenv

srun python ddp_trace.python
