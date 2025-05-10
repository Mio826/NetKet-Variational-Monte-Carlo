import os
print("Current working directory:", os.getcwd())
USE_SHARDING = os.environ.get("USE_SHARDING", "0") == "1"
if USE_SHARDING:
    os.environ["NETKET_EXPERIMENTAL_SHARDING"] = "1"
import jax
print(jax.devices())
print(jax.local_devices())
import netket as nk
print("test on NetKet done!")
import flax 
print("test on Flax done!")
from netket.utils import mpi
if USE_SHARDING and mpi.n_nodes > 1:
    raise RuntimeError("Error: Hybrid-Parallelization is not supported!")
print("Hello from Sharding! ","Sharding is enabled:",nk.config.netket_experimental_sharding,jax.devices())   
print("Hello from MPI! The available devices are:", f"[Rank {mpi.rank}/{mpi.n_nodes}]")


using_gpu = any(device.platform == "gpu" for device in jax.devices())
if using_gpu:
    print("GPU detected")
    print("XLA paltform",jax.lib.xla_bridge.get_backend().platform_version)
else:
    print("Fall back to cpu")

import jax.numpy as jnp
a = jnp.ones((500, 500))
jnp.dot(jnp.ones((500, 500)), jnp.ones((500, 500)))
print("test on Jax/Jaxlib done!")

