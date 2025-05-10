#!/bin/bash
#SBATCH --job-name=CUP:1node,1task,1core    # Job name
#SBATCH --account=gts-ikimchi3              # Charge account
#SBATCH --nodes=1                           # Request 1 node
#SBATCH --ntasks-per-node=1                 # Request 1 tasks per node 
#SBATCH --ntasks=1                          # 1 CUP cores
#SBATCH --mem=40G                           # Total memory  
#SBATCH --time=12:00:00                     # Time limit (hh:mm:ss)
#SBATCH --qos=inferno                       # QoS
#SBATCH --output=Report-%j.out              # Output file
#SBATCH --mail-type=BEGIN,END,FAIL          # Email notifications
#SBATCH --mail-user=miaoli@gatech.edu       # Your email address

module load anaconda3
conda activate NetKet_CPU


cd $SLURM_SUBMIT_DIR
export JAX_PLATFORMS=cpu                    #Force the platform to be CPU
srun python run.py
