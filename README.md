# Kagome-VMC
 VMC for Kagome lattice, supporting real space simulation. Real space Hamiltonian is provided, including real hopping, KaneMele SOC, Rashab SOC, Zeeman field, Peirls substitution, Hubbard and Coulomb interaction. Sbatch files to control Gatech Cluster are provided. Three kinds of VMC variational state models are provided. Some limited exact diagonalization functions are provided. \\

Sbatch Field Using:\\
	> run_Sharding_CPU.sbatch should ONLY be used for toy models\\
	> run_MPI_GPU.sbatch currently cannot be used in gatech cluster because of version incompatibility\\
	> all CPU based sbatch files use JAX and JAXLib 0.4.38, FLAX 0.10.2, mpi4JAX 0.7.0, NetKet 3.11.4.\\
	> all GPU based sbatch files use JAX and JAXLib 0.5.3, FLAX 0.10.5, NetKet 3.16.1, CUDA 12.6 \\

Cluster Using Paradigm:\\
   sbatch file: \\
	1. request calculation resources, \\
	2. configure environment variables, \\
	3. activate model.py file ---> 3.1 read device platform, 3.2 load lattice and VMC models, 3.3 test compatibility, \\
	4. activate run.py file   ---> 4.1 setup training parameters, 4.2 conduct optimization, 4.3 save results,\\
