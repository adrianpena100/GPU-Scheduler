#!/bin/bash
#SBATCH --job-name=train_ddp
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00

module load cuda cudnn
source activate myenv
srun puthon train_ddp.py --batch-size 64 --iterations 20 --use-cude --backend nccl