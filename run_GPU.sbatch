#!/bin/bash
#SBATCH --job-name=GUP:1node,1task,1core   # Corrected the job name syntax
#SBATCH --account=gts-ikimchi3             # Charge account
#SBATCH --nodes=1                          # Request 1 node
#SBATCH --ntasks=1                         # single rank
#SBATCH --ntasks-per-node=1                # Request 1 tasks per node
#SBATCH --gres=gpu:1                       # Request 1 V100 GPU
#SBATCH --cpus-per-task=8                  # optional, still needed for data loading etc
#SBATCH --time=12:00:00                    # Corrected time limit syntax
#SBATCH --qos=inferno                      # QoS specification   
#SBATCH --output=Report-%j.out             # Corrected output file syntax
#SBATCH --mail-type=BEGIN,END,FAIL         # Email notifications
#SBATCH --mail-user=miaoli@gatech.edu      # Your email address


module load anaconda3
conda activate NetKet_GPU


cd $SLURM_SUBMIT_DIR
#export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
#export XLA_FLAGS=--xla_gpu_enable_command_buffer=''
export JAX_TRACEBACK_FILTERING=off
python run.py
