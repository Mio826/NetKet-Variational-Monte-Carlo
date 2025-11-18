#for cup simulation, compatible with netket==11.6.0
import os
print("Current working directory:", os.getcwd())
if os.environ.get("USE_SHARDING", "0") == "1":
    os.environ["NETKET_EXPERIMENTAL_SHARDING"] = "1"
import netket as nk
import jax
from netket.utils import mpi
if os.environ.get("USE_SHARDING", "0") == "1" and mpi.n_nodes > 1:
    raise RuntimeError("Error: Hybrid-Parallelization is not supported!")
print("Hello from Sharding! ","Sharding is enabled:",nk.config.netket_experimental_sharding,jax.devices())   
print("Hello from MPI! The available devices are:", f"[Rank {mpi.rank}/{mpi.n_nodes}]")
print("XLA paltform",jax.lib.xla_bridge.get_backend().platform_version)

from netket.operator.fermion import destroy as c
from netket.operator.fermion import create as cdag
from netket.operator.fermion import identity as ID
import flax.linen as nn
from netket.utils.types import NNInitFunc
from netket.nn.masked_linear import default_kernel_init
from typing import Any, Callable, Sequence
from functools import partial
DType = Any
import jax.numpy as jnp
from scipy.sparse.linalg import eigsh
import jax 
import flax
import flax.linen as nn
from functools import partial
import matplotlib.pyplot as plt
from netket.graph import Graph
import numpy as np
import igraph
import matplotlib.cm as cm

#Graph 
def netket_to_igraph(netket_graph):
    num_nodes = len(netket_graph.nodes())
    edges = list(netket_graph.edges())
    igraph_graph = igraph.Graph()
    igraph_graph.add_vertices(num_nodes)
    igraph_graph.add_edges(edges)
    return igraph_graph
def find_secondneighbors(graph, a=1):
    # find second-nearest edges in honeycomb or kagome, complexity: O(9*N^2)=O(N^2)
    # a : length of single U.C
    extent = a * graph.extent
    positions = np.array(graph.positions)
    num_sites = len(positions)
    distances = np.zeros((num_sites, num_sites))

    Lx = np.array([extent[0], 0])
    Ly = np.array([extent[1] / 2, extent[1] * np.sqrt(3) / 2])
    translations = [
        np.array([dx, dy]) for dx in range(-1, 2) for dy in range(-1, 2)
    ]  # translation vectors

    for i in range(num_sites):
        for j in range(i + 1, num_sites):
            min_distance = np.inf
            for t in translations:
                shifted_position = positions[j] + t[0] * Lx + t[1] * Ly
                distance = np.linalg.norm(positions[i] - shifted_position)
                min_distance = min(min_distance, distance)
            distances[i, j] = min_distance
    second_neighbor_distance = np.sqrt(3) * a / 2
    second_neighbors = np.argwhere(
        (distances >= second_neighbor_distance - 1e-4) &
        (distances <= second_neighbor_distance + 1e-4)
    )
    return second_neighbors
def find_com_node(second_edge,graph):
    #find the shared node of two second nearest nodes
    # second_edge: tuple with length 2, e.g. [0,1]
    [i,j]=second_edge
    for x in graph.nodes():
        if (i, x) in graph.edges() or (x, i) in graph.edges():
            if (j, x) in graph.edges() or (x, j) in graph.edges():
                break
                if x == graph.n_nodes - 1 or x == i or x == j:
                    raise ValueError("Wrong Graph Structure!! ")
    return x
def chirality(second_edge,graph,a=1):
    #find the chirality of second nearest edge, complexity: O(N+9^2)=O(N)
    #second_edge: tuple with length 2, e.g. [0,1]
    Lx = np.array([graph.extent[0], 0])
    Ly = np.array([graph.extent[1] / 2, graph.extent[1] * np.sqrt(3) / 2])
    translations = [
        np.array([dx, dy]) for dx in range(-1, 2) for dy in range(-1, 2)
    ]  # translation vectors
    [i, j] = second_edge
    x = find_com_node(second_edge,graph)
    for t in translations:
        shifted_position = graph.positions[x] + t[0] * Lx + t[1] * Ly
        d_ix = shifted_position - graph.positions[i]
        distance = np.linalg.norm(d_ix)
        if (distance >= a / 2 - 1e-4) & (distance <= a / 2 + 1e-4):
            break
    for t in translations:
        shifted_position = graph.positions[x] + t[0] * Lx + t[1] * Ly
        d_xj = graph.positions[j] - shifted_position
        distance = np.linalg.norm(d_xj)
        if (distance >= a / 2 - 1e-4) & (distance <= a / 2 + 1e-4):
            break
    chi = np.sign(np.cross(d_ix,d_xj))
    if chi==0:
        raise ValueError("Wrong Chirality!!")
    return chi,x

#Basic Function
def nup(hi,i):
    return cdag(hi,i,1)*c(hi,i,1)
def ndown(hi,i):
    return cdag(hi,i,-1)*c(hi,i,-1)
def n(hi,i):
    return nup(hi,i)+ndown(hi,i)
def bond(hi,i,j):
    return sum(cdag(hi,j,s)*c(hi,i,s)+cdag(hi,i,s)*c(hi,j,s) for s in [1,-1])
def electron_spin(hi,i):
  Sx = 0.5*(cdag(hi,i,1)*c(hi,i,-1)+cdag(hi,i,-1)*c(hi,i,1))
  Sy = 0.5*(-1j*cdag(hi,i,1)*c(hi,i,-1)+1j*cdag(hi,i,-1)*c(hi,i,1))
  Sz = 0.5*(cdag(hi,i,1)*c(hi,i,1)-cdag(hi,i,-1)*c(hi,i,-1))
  return [Sx,Sy,Sz]
def logdet_cmplx(A,floor=1e-100):
    sign, logabsdet = jnp.linalg.slogdet(A)
    sign = jnp.where(sign==0,floor,sign) #eliminate 0 value
    return logabsdet.astype(complex) + jnp.log(sign.astype(complex))
def current(hi,i,j):
    return 1j*sum(cdag(hi,i,s)*c(hi,j,s)-cdag(hi,j,s)*c(hi,i,s) for s in [1,-1])
def current_up(hi,i,j):
    return 1j*(cdag(hi,i,1)*c(hi,j,1)-cdag(hi,j,1)*c(hi,i,1))
def current_down(hi,i,j):
    return 1j*(cdag(hi,i,-1)*c(hi,j,-1)-cdag(hi,j,-1)*c(hi,i,-1))
def spin_polarized_current(hi,i,j):
    return current_up(hi,i,j) - current_down(hi,i,j)
def expect_ED(OP,eig_vec):
    OP = np.array(OP)
    ket = np.array(eig_vec).reshape(-1,1)
    bra = np.array(ket.conjugate().reshape(1,-1))
    return (bra@(OP@ket)).item()


#Lattice Model
class Lattice_Model:
    """
    parameters:
        n_fermions: fermion number
        v0: Hubbard interaction
        v1: NN-Coulomb interaction
        v2: NNN-Coulomb interaction
        h: external Field
        t: hopping interaction
        lambda_R: Rashba SOC
        lambda_K: Kane-Mele SOC
        lambda_K_tri: NN Kane-Mele SOC, only on Kagome
        extent: graph structure
        spin_conservation: do we need a spin_conserved space or not?
    """

    def __init__(self, Geo, n_fermions, v0, v1, v2=0, t=1, h=0, lambda_R=0, lambda_K=0, lambda_K_tri=0, extent=[2,2], pbc=True, s=1/2, peierls_subs=False, spin_conservation=False):
        self.Geo, self.v0, self.v1, self.v2, self.h, self.t, self.lambda_R, self.lambda_K, self.lambda_K_tri, self.peierls_subs = Geo, v0, v1, v2, h, t, lambda_R, lambda_K, lambda_K_tri, peierls_subs
        if self.Geo == "Kagome":
            self.graph = nk.graph.Kagome(extent=extent,pbc=True)
        elif self.Geo == "Honeycomb":
            self.graph = nk.graph.Honeycomb(extent=extent,pbc=True)
        else:
            raise ValueError("Cannot find the lattice within Kagome, Honeycomb, ")
        self.disjoint_cluster = nk.graph.disjoint_union(self.graph, self.graph).edges() #used when spin_conservation is True
        self.complete_cluster = igraph.Graph.Full(self.graph.n_nodes*2).get_edgelist() #otherwise
        if spin_conservation:
            self.hi=nk.hilbert.SpinOrbitalFermions(self.graph.n_nodes, s=s, n_fermions_per_spin=([int(n_fermions/2),int(n_fermions/2)]))
        else:
            self.hi =nk.hilbert.SpinOrbitalFermions(self.graph.n_nodes, s=s, n_fermions=n_fermions)
        self._H = None

    def Hop(self, t):
        hi = self.hi
        graph = self.graph
        H_t = 0.0
        for (i, j) in graph.edges():
            H_t -= t * sum((cdag(hi, i, s) * c(hi, j, s) + cdag(hi, j, s) * c(hi, i, s)) for s in [1, -1])
        return H_t

    def Hubbard(self, v0):
        hi = self.hi
        graph = self.graph
        H_v0 = 0
        for i in graph.nodes():
            H_v0 += v0 * nup(hi, i) * ndown(hi, i)
        return H_v0

    def Coulomb(self, v1):
        hi = self.hi
        graph = self.graph
        H_v1 = 0
        for (i, j) in graph.edges():
            H_v1 += v1 * (n(hi, i) * n(hi, j))
        return H_v1

    def Coulomb2(self, v2):
        hi = self.hi
        graph = self.graph
        second_neighbors = find_secondneighbors(graph)
        H_v2 = 0
        for (i, j) in second_neighbors:
            H_v2 += v2 * (n(hi, i) * n(hi, j))
        return H_v2

    def Zeeman(self, h):
        hi = self.hi
        graph = self.graph
        H_h = 0
        for i in graph.nodes():
            H_h += h * electron_spin(hi, i)[2]
        return H_h

    def Hop_Peierls(self, t, h):
        """
        h: Zeeman coupling
        t: Hopping without external field
        """
        H_t = 0
        graph = self.graph
        hi = self.hi
        def peierls_phase(pos_i, pos_j, h):
            """
            Peierls phase:  phi_{ij} = (q/hbar) * integral(A . dl).
            Symmetric Gauge: A = (B/2)(-y, x, 0), where h ~ B_z
                Assume: charge/hbar = 1
            """
            x_i, y_i = pos_i
            x_j, y_j = pos_j
            # Gauge: A = (B/2)(-y, x, 0)
            A_i_x, A_i_y = -h * y_i / 2, h * x_i / 2
            A_j_x, A_j_y = -h * y_j / 2, h * x_j / 2
            # integral(A . dl)
            dx, dy = x_j - x_i, y_j - y_i
            A_avg_x, A_avg_y = (A_i_x + A_j_x) / 2, (A_i_y + A_j_y) / 2
            phi_ij = A_avg_x * dx + A_avg_y * dy
            return np.exp(1j * phi_ij)
        for (i, j) in graph.edges():
            pos_i = graph.positions[i]
            pos_j = graph.positions[j]
            phase_factor = peierls_phase(pos_i, pos_j, h)
            H_t -= t * sum((
                                   phase_factor.conjugate() * cdag(hi, i, s) * c(hi, j, s) +
                                   phase_factor * cdag(hi, j, s) * c(hi, i, s))
                           for s in [1, -1])
        return H_t

    def Rashba_SOC(self, lambda_R):
        hi = self.hi
        graph = self.graph
        H_soc = 0.0
        for (i, j) in graph.edges():
            pos_i = np.array(graph.positions[i])
            pos_j = np.array(graph.positions[j])
            e_ij = pos_j - pos_i
            e_ij = e_ij / np.linalg.norm(e_ij)
            e_ij_x, e_ij_y = e_ij[0], e_ij[1]

            # Combine spin operators with e_ij components for Rashba SOC
            H_soc += lambda_R * (
                    1j * e_ij_y * (cdag(hi, i,1) * c(hi, j, -1) + cdag(hi, i,-1) * c(hi, j,1))
                    - 1j * e_ij_x * (cdag(hi, i,1) * c(hi, j, -1) * (-1j) + cdag(hi, i,-1) * c(hi, j,1) * (1j))
            )
            #symmetrize
            H_soc += -lambda_R * (
                    1j * e_ij_y * (cdag(hi, j,1) * c(hi, i, -1) + cdag(hi, j,-1) * c(hi, i,1))
                    - 1j * e_ij_x * (cdag(hi, j,1) * c(hi, i, -1) * (-1j) + cdag(hi, j,-1) * c(hi, i,1) * (1j))
            )
        return H_soc

    def KaneMele_SOC(self, lambda_K, a=1):
        hi = self.hi
        graph = self.graph
        second_neighbors = find_secondneighbors(graph,a=a)
        H_soc = 0
        for (i, j) in second_neighbors:
            mu,_ = chirality((i,j),graph)
            H_soc += 1j*lambda_K*mu*((cdag(hi,i,1)*c(hi,j,1))-cdag(hi,i,-1)*c(hi,j,-1))
            H_soc += -1j*lambda_K*mu*((cdag(hi,j,1)*c(hi,i,1))-cdag(hi,j,-1)*c(hi,i,-1))
        return -1*H_soc
    
    def KaneMele_SOC_tri(self, lambda_K_tri,a=1):
        if self.Geo == "Kagome":
            hi = self.hi
            graph = self.graph
            second_neighbors = find_secondneighbors(graph,a=a)
            H_soc = 0
            for (i, j) in second_neighbors:
                mu,x = chirality((i,j),graph)
                H_soc += 0.5j*lambda_K_tri*mu*((cdag(hi,i,1)*c(hi,x,1))-cdag(hi,i,-1)*c(hi,x,-1))
                H_soc += -0.5j*lambda_K_tri*mu*((cdag(hi,x,1)*c(hi,i,1))-cdag(hi,x,-1)*c(hi,i,-1))
                H_soc += 0.5j*lambda_K_tri*mu*((cdag(hi,x,1)*c(hi,j,1))-cdag(hi,x,-1)*c(hi,j,-1))
                H_soc += -0.5j*lambda_K_tri*mu*((cdag(hi,j,1)*c(hi,x,1))-cdag(hi,j,-1)*c(hi,x,-1))
            return H_soc
        elif lambda_K_tri == 0:
            return 0
        else:
            raise ValueError("Better not Define this.")

    @property
    def H(self):
        if self._H is None:
            if self.peierls_subs is False:
                H = self.Hop(t=self.t) + self.Zeeman(h=self.h) + self.Hubbard(v0=self.v0) + self.Coulomb(v1=self.v1) + self.Coulomb2(
                    v2=self.v2) + self.Rashba_SOC(lambda_R=self.lambda_R) + self.KaneMele_SOC(lambda_K=self.lambda_K) + self.KaneMele_SOC_tri(lambda_K_tri=self.lambda_K_tri)
            else:
                H = self.Hop_Peierls(t=self.t,h=self.h) + self.Zeeman(h=self.h) + self.Hubbard(v0=self.v0) + self.Coulomb(v1=self.v1) + self.Coulomb2(
                    v2=self.v2) + self.Rashba_SOC(lambda_R=self.lambda_R) + self.KaneMele_SOC(lambda_K=self.lambda_K) + self.KaneMele_SOC_tri(lambda_K_tri=self.lambda_K_tri)
            if not H.is_hermitian:
                raise ValueError("H is not hermitian!")
            self._H = H
        return self._H

    def ED(self, k=5, which="SA"):
        if self.hi.n_states>1e3: #sparse matrix
            sp_h = self.H.to_sparse()
            eig_vals, eig_vecs = eigsh(sp_h, k=k, which=which)
            sort_idx = np.argsort(eig_vals)
            eig_vals_sorted = eig_vals[sort_idx]
            eig_vecs_sorted = eig_vecs[:, sort_idx]
        else:
            eig_vals_sorted, eig_vecs_sorted = np.linalg.eigh(np.array(self.H.to_qobj()))
        E0 = np.min(eig_vals_sorted)
        degeneracy = np.sum(np.abs(eig_vals_sorted - E0) < 1e-8)
        return eig_vals_sorted, eig_vecs_sorted, degeneracy

#VMC
@partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3))
def eig(x, type_complex=jnp.complex128, perturbation=1E-10, device='cpu'):
    _eig = jax.jit(jnp.linalg.eigh, device=jax.devices('cpu')[0])
    eigenvalues_shape = jax.ShapeDtypeStruct(x.shape[:-1], type_complex)
    eigenvectors_shape = jax.ShapeDtypeStruct(x.shape, type_complex)
    result_shape_dtype = (eigenvalues_shape, eigenvectors_shape)
    if device == 'cpu':
        res = _eig(x)
    else:
        res = jax.pure_callback(_eig, result_shape_dtype, x)
    return res

def eig_fwd(x, type_complex, perturbation, device):
    return eig(x, type_complex, perturbation, device), (eig(x, type_complex, perturbation, device), x)

def eig_bwd(type_complex, perturbation, device, res, g):
    (eig_val, eig_vector), x = res
    grad_eigval, grad_eigvec = g
    grad_eigval = jnp.diag(grad_eigval)
    W_H = eig_vector.T.conj()
    Fij = eig_val.reshape((1, -1)) - eig_val.reshape((-1, 1))
    Fij = Fij / (jnp.abs(Fij) ** 2 + perturbation)
    Fij = Fij.at[jnp.diag_indices_from(Fij)].set(0)

    grad = jnp.linalg.inv(W_H) @ (grad_eigval.conj() + Fij * (W_H @ grad_eigvec.conj())) @ W_H
    grad = grad.conj()
    if not jnp.iscomplexobj(x):
        grad = grad.real
    return grad,

eig.defvjp(eig_fwd, eig_bwd)

def generate_basis(length=24, n_ones_per_half=2, batch=5):
    half_length = length // 2
    original_list = []
    swapped_list = []

    for _ in range(batch):
        first_half = np.zeros(half_length, dtype=int)
        first_half[np.random.choice(half_length, n_ones_per_half, replace=False)] = 1

        second_half = np.zeros(half_length, dtype=int)
        second_half[np.random.choice(half_length, n_ones_per_half, replace=False)] = 1

        original = np.concatenate([first_half, second_half])
        swapped = np.concatenate([second_half, first_half])

        original_list.append(original)
        swapped_list.append(swapped)

    return jnp.array(original_list), jnp.array(swapped_list)

class LogSlaterDeterminant(nn.Module):
    hilbert: nk.hilbert.SpinOrbitalFermions
    kernel_init: NNInitFunc = default_kernel_init
    param_dtype: DType = float
    spin_degree: int = 2

    @nn.compact
    def __call__(self, x):  # x.shape = (batch_size, hilbert.size)
        M = self.param(
            'M', self.kernel_init,
            (self.hilbert.n_orbitals * self.spin_degree, self.hilbert.n_fermions),
            self.param_dtype
        )
        Mj = self.param(
            'Mj', self.kernel_init,
            (self.hilbert.n_orbitals * self.spin_degree, self.hilbert.n_fermions),
            self.param_dtype
        )

        def log_sd_single(x_single):  # x_single.shape = (hilbert.size,)
            R = x_single.nonzero(size=self.hilbert.n_fermions)[0]
            A = M[R] + Mj[R] * 1j
            return logdet_cmplx(A)

        log_sd = jax.vmap(log_sd_single, in_axes=0, out_axes=0)
        return log_sd(x)

class LogNeuralJastrowSlater(nn.Module):
    hilbert: nk.hilbert.SpinOrbitalFermions
    hidden_units: int
    kernel_init: NNInitFunc = default_kernel_init
    param_dtype: DType = float
    spin_degree: int = 2

    @nn.compact
    def __call__(self, n):  # n.shape = (batch_size, hilbert.size)
        M = self.param(
            'M', self.kernel_init,
            (self.hilbert.n_orbitals * self.spin_degree, self.hilbert.n_fermions),
            self.param_dtype
        )
        Mj = self.param(
            'Mj', self.kernel_init,
            (self.hilbert.n_orbitals * self.spin_degree, self.hilbert.n_fermions),
            self.param_dtype
        )

        def log_wf_single(n_single):  # n_single.shape = (hilbert.size,)
            J = nn.Dense(self.hidden_units, param_dtype=self.param_dtype)(n_single)
            J = jax.nn.tanh(J)
            J = J.sum()

            R = n_single.nonzero(size=self.hilbert.n_fermions)[0]
            A = M[R] + Mj[R] * 1j
            return logdet_cmplx(A) + J

        log_wf = jax.vmap(log_wf_single, in_axes=0, out_axes=0)
        return log_wf(n)

class LogNeuralBackflow(nn.Module):
    hilbert: nk.hilbert.SpinOrbitalFermions
    hidden_units: int
    kernel_init: NNInitFunc = default_kernel_init
    param_dtype: DType = float
    spin_degree: int = 2

    @nn.compact
    def __call__(self, n):  # n.shape = (batch_size, hilbert.size)
        M = self.param(
            'M', self.kernel_init,
            (self.hilbert.n_orbitals * self.spin_degree, self.hilbert.n_fermions),
            self.param_dtype
        )
        Mj = self.param(
            'Mj', self.kernel_init,
            (self.hilbert.n_orbitals * self.spin_degree, self.hilbert.n_fermions),
            self.param_dtype
        )

        def log_sd_single(n_single):  # n_single.shape = (hilbert.size,)
            F = nn.Dense(self.hidden_units, param_dtype=self.param_dtype)(n_single)
            F = jax.nn.tanh(F)
            F = nn.Dense(
                self.hilbert.n_orbitals * self.spin_degree * self.hilbert.n_fermions,
                param_dtype=self.param_dtype
            )(F)
            F = F.reshape(M.shape)
            M_backflow = M + F

            R = n_single.nonzero(size=self.hilbert.n_fermions)[0]
            A = M_backflow[R] + Mj[R] * 1j
            return logdet_cmplx(A)

        log_sd = jax.vmap(log_sd_single, in_axes=0, out_axes=0)
        return log_sd(n)



#Order Parameters
def site_dens(MCstate, graph):
    site_density = []
    site_density_std = []
    for i in range(graph.n_nodes):
        site_density.append(MCstate.expect(n(MCstate.hilbert, i)).mean.real.item())
        site_density_std.append(MCstate.expect(n(MCstate.hilbert, i)).Sigma.item())
    return site_density,site_density_std

def site_dens_ED(state,hi,graph):
    site_density = []
    for i in range(graph.n_nodes):
        # site_density.append(MCstate.expect(n(MCstate.hilbert, i)).mean.real.item())
        site_density.append(expect_ED(n(hi,i).to_qobj(),state).real)
    return site_density 

def site_dens_up(MCstate, graph):
    site_density = []
    site_density_std = []
    for i in range(graph.n_nodes):
        site_density.append(MCstate.expect(nup(MCstate.hilbert, i)).mean.real.item())
        site_density_std.append(MCstate.expect(nup(MCstate.hilbert, i)).Sigma.item())
    return site_density,site_density_std

def site_dens_down(MCstate, graph):
    site_density = []
    site_density_std = []
    for i in range(graph.n_nodes):
        site_density.append(MCstate.expect(ndown(MCstate.hilbert, i)).mean.real.item())
        site_density_std.append(MCstate.expect(ndown(MCstate.hilbert, i)).Sigma.item())
    return site_density,site_density_std

def spin_dens(MCstate, graph):
    hi=MCstate.hilbert
    spin_density = []
    spin_density_std = []
    for i in range(graph.n_nodes):
        spin_density.append(MCstate.expect(electron_spin(hi,i)[-1]).mean.real.item())
        spin_density_std.append(MCstate.expect(electron_spin(hi,i)[-1]).Sigma.item())
    return spin_density,spin_density_std

def bond_dens(MCstate, graph):
    hi=MCstate.hilbert
    bond_density = []
    bond_sigma = []
    hi = MCstate.hilbert
    for i in graph.edges():
        bond = sum(cdag(hi, i[1], s) * c(hi, i[0], s) for s in [-1, 1]) + sum(
            cdag(hi, i[0], s) * c(hi, i[1], s) for s in [-1, 1])
        bond_density.append(MCstate.expect(bond).mean.real.item())
        bond_sigma.append(MCstate.expect(bond).Sigma.item())
    return bond_density,bond_sigma
    
def current_dens(MCstate, graph):
    hi=MCstate.hilbert
    flux_density = []
    flux_sigma = []
    for i in graph.edges():
        flux = sum(cdag(hi, i[1], s) * c(hi, i[0], s) for s in [-1, 1]) - sum(
            cdag(hi, i[0], s) * c(hi, i[1], s) for s in [-1, 1])
        flux_density.append(MCstate.expect(flux).mean.imag.item())
        flux_sigma.append(MCstate.expect(flux).Sigma.item())
    return flux_density,flux_sigma
    
def polarized_current_dens(MCstate, graph, s=1):
    hi=MCstate.hilbert
    flux_density = []
    flux_sigma = []
    for i in graph.edges():
        flux = cdag(hi, i[1], s) * c(hi, i[0], s) - cdag(hi, i[0], s) * c(hi, i[1], s) 
        flux_density.append(MCstate.expect(flux).mean.imag.item())
        flux_sigma.append(MCstate.expect(flux).Sigma.item())
    return flux_density,flux_sigma
    
#Correlation Function
def correlation(vstate, op1, op2, connect=True):
    if connect:
        return vstate.expect(op1 * op2).mean.real.item() - vstate.expect(op1).mean.real.item() * vstate.expect(
            op2).mean.real.item()
    else:
        return vstate.expect(op1 * op2).mean.real.item()

def loop_current_correlation(vstate,positions,connect=False,NN=1):
    #positions should form a closed loop
    hi = vstate.hilbert
    edges = [[positions[i], positions[(i + 1) % len(positions)]] for i in range(len(positions))]
    CC_correlation = []
    for i,edge in enumerate(edges):
        op1 = current(hi,edge[0],edge[1])
        op2 = current(hi,edges[(i+NN)%len(positions)][0],edges[(i+NN)%len(positions)][1])
        CC_correlation.append(correlation(vstate,op1,op2,connect=connect))
    return CC_correlation

def loop_site_correlation(vstate,positions,connect=False,NN=1):
    #positions should form a closed loop
    hi=vstate.hilbert
    CC_correlation = []
    for i,site in enumerate(positions):
        op1 = n(hi,site)
        op2 = n(hi,positions[(i+NN)%len(positions)])
        CC_correlation.append(correlation(vstate,op1,op2,connect=connect))
    return CC_correlation
    
def loop_spin_correlation(vstate,positions,connect=False,NN=1):
    #positions should form a closed loop
    hi=vstate.hilbert
    CC_correlation = []
    for i,site in enumerate(positions):
        op1 = electron_spin(hi,site)[2]
        op2 = electron_spin(hi,positions[(i+NN)%len(positions)])[2]
        CC_correlation.append(correlation(vstate,op1,op2,connect=connect))
    return CC_correlation