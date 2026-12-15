import os
import time
cpu = True
if cpu:
    N = 8
    os.environ['XLA_FLAGS'] = f'--xla_force_host_platform_device_count={N}'

# Import all required libraries
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import jax
import jax.numpy as jnp
import copy
import optax
from scipy import io
import equinox as eqx

# Jax enable x64
jax.config.update("jax_enable_x64", True)

# Import from tvboptim
from tvboptim.types import Parameter, BoundedParameter
from tvboptim.types.stateutils import show_parameters
from tvboptim.utils import set_cache_path, cache
from tvboptim.optim.optax import OptaxOptimizer
from tvboptim.optim.callbacks import MultiCallback, DefaultPrintCallback, SavingLossCallback

# Network dynamics imports
from tvboptim.experimental.network_dynamics import Network, solve, prepare
from tvboptim.experimental.network_dynamics.dynamics.tvb import ReducedWongWang
from tvboptim.experimental.network_dynamics.coupling import LinearCoupling
from tvboptim.experimental.network_dynamics.graph import DenseDelayGraph, DenseGraph
from tvboptim.experimental.network_dynamics.solvers import Heun, BoundedSolver
from tvboptim.experimental.network_dynamics.noise import AdditiveNoise
from tvboptim.data import load_structural_connectivity, load_functional_connectivity

# BOLD monitoring
from tvboptim.observations.tvb_monitors.bold import Bold

# Observation functions
from tvboptim.observations.observation import compute_fc, fc_corr, rmse

# Caching utilities
from tvboptim.utils import set_cache_path, cache

# Set cache path for tvboptim
set_cache_path("./ei_tuning")

import matplotlib.colors as mcolors

from typing import Tuple
from tvboptim.experimental.network_dynamics.dynamics.base import AbstractDynamics
from tvboptim.experimental.network_dynamics.core.bunch import Bunch

from tvboptim.experimental.network_dynamics.coupling.base import InstantaneousCoupling
from scipy.stats import ks_2samp

#Get fc + sc
fc_hc = jnp.load("fc_enigma.npy")
fc_prop = jnp.load("fc_prop.npy")

weights = jnp.load("sc_enigma.npy")
weights = weights / jnp.max(weights)        
region_labels = np.load("region_labels.npy").tolist()
n_nodes = weights.shape[0]

#optimal weights + J_i
J_i  = jnp.load("J_i.npy")
wLRE = jnp.load("wLRE.npy")
wFFI = jnp.load("wFFI.npy")

#Original RWWexcinh
class ReducedWongWangEIB(AbstractDynamics):
    """Two-population Reduced Wong-Wang model with E-I balance support"""

    STATE_NAMES = ('S_e', 'S_i')
    INITIAL_STATE = (0.001, 0.001)
    AUXILIARY_NAMES = ('H_e', 'H_i')

    DEFAULT_PARAMS = Bunch(
        # Excitatory population parameters
        a_e=310.0,         # Input gain parameter
        b_e=125.0,         # Input shift parameter [Hz]
        d_e=0.160,         # Input scaling parameter [s]
        gamma_e=0.641/1000,  # Kinetic parameter
        tau_e=100.0,       # NMDA decay time constant [ms]
        w_p=1.4,           # Excitatory recurrence weight
        W_e=1.0,           # External input scaling weight

        # Inhibitory population parameters
        a_i=615.0,         # Input gain parameter
        b_i=177.0,         # Input shift parameter [Hz]
        d_i=0.087,         # Input scaling parameter [s]
        gamma_i=1.0/1000,  # Kinetic parameter
        tau_i=10.0,        # NMDA decay time constant [ms]
        W_i=0.7,           # External input scaling weight

        # Synaptic weights
        J_N=0.15,          # NMDA current [nA]
        J_i=1.0,           # Inhibitory synaptic weight

        # External inputs
        I_o=0.382,         # Background input current
        I_ext=0.0,         # External stimulation current

        # Coupling parameters
        lamda=1.0,         # Lambda: inhibitory coupling scaling
    )

    COUPLING_INPUTS = {
        'coupling': 2,  # Long-range excitation and Feedforward inhibition
    }

    def dynamics(
        self,
        t: float,
        state: jnp.ndarray,
        params: Bunch,
        coupling: Bunch,
        external: Bunch
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Compute two-population Wong-Wang dynamics with dual coupling."""

        # Unpack state variables
        S_e = state[0]  # Excitatory synaptic gating
        S_i = state[1]  # Inhibitory synaptic gating

        # Unpack coupling inputs
        c_lre = params.J_N * coupling.coupling[0]  # Long-range excitation
        c_ffi = params.J_N * coupling.coupling[1]  # Feedforward inhibition

        # Excitatory population input
        J_N_S_e = params.J_N * S_e
        x_e_pre = (params.w_p * J_N_S_e - params.J_i * S_i +
                   params.W_e * params.I_o + c_lre + params.I_ext)

        # Excitatory transfer function
        x_e = params.a_e * x_e_pre - params.b_e
        H_e = x_e / (1.0 - jnp.exp(-params.d_e * x_e))

        # Excitatory dynamics
        dS_e_dt = -(S_e / params.tau_e) + (1.0 - S_e) * H_e * params.gamma_e

        # Inhibitory population input
        x_i_pre = J_N_S_e - S_i + params.W_i * params.I_o + params.lamda * c_ffi

        # Inhibitory transfer function
        x_i = params.a_i * x_i_pre - params.b_i
        H_i = x_i / (1.0 - jnp.exp(-params.d_i * x_i))

        # Inhibitory dynamics
        dS_i_dt = -(S_i / params.tau_i) + H_i * params.gamma_i

        # Package results
        derivatives = jnp.array([dS_e_dt, dS_i_dt])
        auxiliaries = jnp.array([H_e, H_i])

        return derivatives, auxiliaries

#EIB loop class
class EIBLinearCoupling(InstantaneousCoupling):
    """EIB Linear coupling with separate excitatory and inhibitory weight matrices.

    This coupling produces two outputs:
        c_lre: Long-range excitation (wLRE * S_e)
        c_ffi: Feedforward inhibition (wFFI * S_e)

    Both couplings are driven by the excitatory activity (S_e) from other regions.
    """

    N_OUTPUT_STATES = 2  # Produces two coupling outputs
    EDGE_PARAMS = ("wLRE", "wFFI")

    DEFAULT_PARAMS = Bunch(
        wLRE = 1.0,  # Long-range excitation weight matrix
        wFFI = 1.0,  # Feedforward inhibition weight matrix
    )

    def pre(
        self,
        incoming_states: jnp.ndarray,
        local_states: jnp.ndarray,
        params: Bunch
    ) -> jnp.ndarray:
        """Pre-synaptic transformation: multiply S_e with wLRE and wFFI."""
        # incoming_states[0] is S_e from all source nodes
        S_e = incoming_states[0]  # already aligned to nodes or prepared edges
        # EDGE_PARAMS makes both operands follow the active message layout.
        c_lre = S_e * params.wLRE
        c_ffi = S_e * params.wFFI

        # Stack only the leading output-channel dimension.
        return jnp.stack([c_lre, c_ffi], axis=0)

    def post(
        self,
        summed_inputs: jnp.ndarray,
        local_states: jnp.ndarray,
        params: Bunch
    ) -> jnp.ndarray:
        """Post-synaptic transformation: pass through without scaling."""
        return summed_inputs

#model 
graph    = DenseGraph(weights, region_labels=region_labels)
dynamics = ReducedWongWangEIB(J_i=J_i)

coupling = EIBLinearCoupling(source=["S_e"])
coupling.params.wLRE = wLRE
coupling.params.wFFI = wFFI

noise = AdditiveNoise(sigma=0.01, apply_to="S_e")

network = Network(dynamics=dynamics,
                  coupling={'coupling': coupling},
                  graph=graph,
                  noise=noise)

dt, bold_TR = 4.0, 800.0
t1 = 5 * 60_000
solver = BoundedSolver(Heun(), low=0.0, high=1.0)

model_init, state_init = prepare(network, solver, t1=t1, dt=dt)
result_init = jax.block_until_ready(model_init(state_init))
network.update_history(result_init)

model_sweep, state_sweep = prepare(network, solver, t1=t1, dt=dt)

bold_monitor = Bold(period=bold_TR, downsample_period=4.0, voi=0,
                    history=result_init.data[:, 0:1, :])

#a_e loop
a_e_default = 310.0
iu = np.triu_indices(n_nodes, k=1)

def fc_for_scale(scale, seed=0):
    _state = copy.deepcopy(state_sweep)
    _state.dynamics.a_e = a_e_default * scale
    _state.noise.key = jax.random.key(seed)
    result = model_sweep(_state)
    bold = bold_monitor(result)
    return compute_fc(bold, skip_t=30)

scales = np.arange(0.75, 1.525, 0.025)
corr_hc, corr_prop, ks_hc, ks_prop = [], [], [], []

fc_hc_vals   = np.asarray(fc_hc)[iu]
fc_prop_vals = np.asarray(fc_prop)[iu]


for s in scales:
    fc_sim = fc_for_scale(s)
    sim_vals = np.asarray(fc_sim)[iu]

    corr_hc.append(float(fc_corr(fc_sim, fc_hc)))
    corr_prop.append(float(fc_corr(fc_sim, fc_prop)))
    ks_hc.append(ks_2samp(sim_vals, fc_hc_vals).statistic)
    ks_prop.append(ks_2samp(sim_vals, fc_prop_vals).statistic)

    print(f"scale {s:.4f}: r(HC)={corr_hc[-1]:.3f} r(prop)={corr_prop[-1]:.3f} | "
          f"KS(HC)={ks_hc[-1]:.3f} KS(prop)={ks_prop[-1]:.3f}")

corr_hc, corr_prop = np.array(corr_hc), np.array(corr_prop)
ks_hc, ks_prop = np.array(ks_hc), np.array(ks_prop)

diff_r  = corr_prop - corr_hc      # > 0: closer to propofol
diff_ks = ks_hc - ks_prop          # > 0: closer to propofol (smaller KS to propofol)

# ---- 6. Crossings ----
def find_crossings(x, d):
    out = []
    for k in range(len(x) - 1):
        if d[k] == 0:
            out.append(x[k])
        elif d[k] * d[k + 1] < 0:
            out.append(x[k] - d[k] * (x[k + 1] - x[k]) / (d[k + 1] - d[k]))
    if d[-1] == 0:
        out.append(x[-1])
    return out

cross_r  = find_crossings(scales, diff_r)
cross_ks = find_crossings(scales, diff_ks)
print("r crossing(s):", cross_r)
print("KS crossing(s):", cross_ks)

#plot
def plot_metric(vals_hc, vals_prop, diff, crossings, ylabel, diff_label, fname):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(scales, vals_hc, 'o-', label='vs HC')
    ax1.plot(scales, vals_prop, 'o-', label='vs propofol')
    ax1.set_xlabel('a_i scale'); ax1.set_ylabel(ylabel)
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(scales, diff, 'o-', color='k')
    ax2.axhline(0, color='r', linestyle='--')
    for c in crossings:
        ax2.axvline(c, color='gray', linestyle=':')
    ax2.set_xlabel('a_e scale'); ax2.set_ylabel(diff_label)
    ax2.set_title('> 0: closer to propofol'); ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    plt.show()

plot_metric(corr_hc, corr_prop, diff_r, cross_r,
            'FC correlation', 'r(propofol) - r(HC)', 'ae_sweep_correlation.png')

plot_metric(ks_hc, ks_prop, diff_ks, cross_ks,
            'K-S distance', 'KS(HC) - KS(propofol)', 'ae_sweep_ks.png')