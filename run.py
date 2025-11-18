import jax
using_gpu = any(device.platform == "gpu" for device in jax.devices())
if using_gpu:
    print("GPU detected")
    from model_GPU import *
else:
    print("Fall to CPU")
    from model_CPU import *

n_fermions,t,v0,v1,v2,lambda_NNN,lambda_NN,lambda_R=90,1.0,0.0,0,0,0.0,0.3,0
k_model = Lattice_Model(Geo="Kagome",n_fermions=n_fermions,v0=v0,v1=v1,v2=v2,t=t,h=0.0,lambda_R=lambda_R,lambda_K=lambda_NNN,lambda_K_tri=lambda_NN,extent=[6,6] ,spin_conservation=True)
hi = k_model.hi
graph = k_model.graph
# model = LogNeuralJastrowSlater(hi, hidden_units=graph.n_nodes)
model = LogNeuralBackflow(hi, hidden_units=graph.n_nodes)
# clusters = k_model.disjoint_cluster
# sampler = nk.sampler.MetropolisExchange(hilbert=hi,clusters=clusters,d_max=24,n_chains=mpi.n_nodes,sweep_size=hi.n_orbitals,machine_pow=2,reset_chains=False)
sampler = nk.sampler.MetropolisFermionHop(hi,graph=graph,spin_symmetric=True,d_max=24,n_chains=mpi.n_nodes,sweep_size=hi.n_orbitals,machine_pow=2,reset_chains=False)
vstate = nk.vqs.MCState(sampler,model,n_samples =2**(5 if mpi.n_nodes==1 else 6),n_discard_per_chain=2*5,seed=None,sampler_seed=None)
op = nk.optimizer.Adam(learning_rate=0.005,eps=1e-8)
if mpi.n_nodes==1:
    preconditioner = nk.optimizer.SR(diag_shift=0.05) 
else:
    preconditioner = None
    #SR is conjugate gradient in default. For small system, nk.optimizer.SR(solver=nk.optimizer.solver.cholesky) can be used
gs = nk.VMC(k_model.H, op, variational_state=vstate, preconditioner=preconditioner)
bf_log=nk.logging.RuntimeLog()
gs.run(n_iter=1000,out=bf_log)
data_jastrow = bf_log.data
plt.errorbar(data_jastrow["Energy"].iters, data_jastrow["Energy"].Mean, yerr=data_jastrow["Energy"].Sigma)
plt.plot(data_jastrow["Energy"].Mean.real,label="Neural-Jastrow Model")
plt.xlabel('Iterations')
plt.ylabel('Energy')
plt.legend()
plt.savefig("VMC_Energy_Plot.png", dpi=300)
with open("V1_"+f"{v1}"+".mpack", 'wb') as file:
    file.write(flax.serialization.to_bytes(gs.state))