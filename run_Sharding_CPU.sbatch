#!/bin/bash
#SBATCH --job-name=CUP:1node,1task,8core    # Job name
#SBATCH --account=gts-ikimchi3              # Charge account
#SBATCH --nodes=1                           # Request 1 node
#SBATCH --ntasks=1                          # single rank
#SBATCH --cpus-per-task=8                   # 8 CPU/rank
#SBATCH --mem=120G                          # Total memory 
#SBATCH --time=12:00:00                     # Time limit (hh:mm:ss)
#SBATCH --qos=inferno                       # QoS
#SBATCH --output=Report-%j.out              # Output file
#SBATCH --mail-type=BEGIN,END,FAIL          # Email notifications
#SBATCH --mail-user=miaoli@gatech.edu       # Your email address

module load anaconda3
conda activate NetKet_CPU


cd $SLURM_SUBMIT_DIR
export JAX_PLATFORMS=cpu                    #Force the platform to be CPU
export USE_SHARDING=1                       #Turn on Sharding
srun python test.py
