#!/bin/bash
#SBATCH --job-name=GUP:1node,1task,2core    # Job name
#SBATCH --account=gts-ikimchi3              # Charge account
#SBATCH --hint=nomultithread                # Disable Hyperthreading
#SBATCH --nodes=1                           # Request 1 node
#SBATCH --ntasks=1                          # single rank
#SBATCH --gres=gpu:2                        # 2 GPU
#SBATCH --cpus-per-task=4                   # optional, still needed for data loading etc
#SBATCH --time=12:00:00                     # Time limit (hh:mm:ss)
#SBATCH --qos=inferno                       # QoS
#SBATCH --output=Report-%j.out              # Output file
#SBATCH --mail-type=BEGIN,END,FAIL          # Email notifications
#SBATCH --mail-user=miaoli@gatech.edu       # Your email address

module load anaconda3
conda activate NetKet_GPU


cd $SLURM_SUBMIT_DIR
#export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
#export XLA_FLAGS=--xla_gpu_enable_command_buffer=''
export USE_SHARDING=1                       #Turn on Sharding
export JAX_TRACEBACK_FILTERING=off
srun python run.py


