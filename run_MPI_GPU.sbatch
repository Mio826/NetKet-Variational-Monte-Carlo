#!/bin/bash
#SBATCH --job-name=GUP:1node,2task,2core   # Corrected the job name syntax
#SBATCH --account=gts-ikimchi3             # Charge account
#SBATCH --hint=nomultithread               # Disable Hyperthreading
#SBATCH --nodes=1                          # Request 1 node
#SBATCH --ntasks=2                         # 2 rank
#SBATCH --gres=gpu:2                       # Request 1 V100 GPU
#SBATCH --cpus-per-task=6                  # optional, still needed for data loading etc
#SBATCH --time=12:00:00                    # Corrected time limit syntax
#SBATCH --qos=inferno                      # QoS specification   
#SBATCH --output=Report-%j.out             # Corrected output file syntax
#SBATCH --mail-type=BEGIN,END,FAIL         # Email notifications
#SBATCH --mail-user=miaoli@gatech.edu      # Your email address


module load anaconda3
conda activate NetKet_MPI_GPU


cd $SLURM_SUBMIT_DIR
#export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
#export XLA_FLAGS=--xla_gpu_enable_command_buffer=''
mpirun -np $SLURM_NTASKS python3 test.py    # MPI run
