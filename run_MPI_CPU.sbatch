#!/bin/bash
#SBATCH --job-name=CUP:1node,8task,8core  # Job name
#SBATCH --account=gts-ikimchi3              # Charge account
#SBATCH --nodes=1                           # Request 1 node
#SBATCH --ntasks=8                          # 8 rank
#SBATCH --cpus-per-task=1                   # 1 CPU/rank
#SBATCH --mem=120G                          # Total memory (adjust if needed)
#SBATCH --time=12:00:00                     # Time limit (hh:mm:ss)
#SBATCH --qos=inferno                       # QoS
#SBATCH --output=Report-%j.out              # Output file
#SBATCH --mail-type=BEGIN,END,FAIL          # Email notifications
#SBATCH --mail-user=miaoli@gatech.edu       # Your email address

module load anaconda3
conda activate NetKet_CPU


cd $SLURM_SUBMIT_DIR
export JAX_PLATFORMS=cpu                    # Force the platform to be CPU
mpirun -np $SLURM_NTASKS python3 run.py     # MPI run
