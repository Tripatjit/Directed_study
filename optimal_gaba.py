import copy
from typing import Tuple

import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
import optax
import equinox as eqx
from scipy.stats import ks_2samp
from matplotlib.animation import FuncAnimation, PillowWriter

jax.config.update("jax_enable_x64", True)

from tvboptim.types import Parameter, BoundedParameter
from tvboptim.utils import set_cache_path, cache
from tvboptim.optim.optax import OptaxOptimizer
from tvboptim.optim.callbacks import MultiCallback, DefaultPrintCallback, SavingLossCallback
from tvboptim.experimental.network_dynamics import Network, prepare
from tvboptim.experimental.network_dynamics.graph import DenseGraph
from tvboptim.experimental.network_dynamics.solvers import Heun, BoundedSolver
from tvboptim.experimental.network_dynamics.noise import AdditiveNoise
from tvboptim.experimental.network_dynamics.dynamics.base import AbstractDynamics
from tvboptim.experimental.network_dynamics.core.bunch import Bunch
from tvboptim.experimental.network_dynamics.coupling.base import InstantaneousCoupling
from tvboptim.observations.tvb_monitors.bold import Bold
from tvboptim.observations.observation import compute_fc, fc_corr, rmse
from enigmatoolbox.datasets import load_sc, load_fc

set_cache_path("./ei_tuning")

# ---------------------------------------------------------------- settings
bold_TR = 2000.0          # ms, matches Michigan propofol sedation data
dt = 4.0                  # ms
t1 = 5 * 60_000           # ms, long simulation
TAG = f"tr{int(bold_TR)}"  # cache names include TR so old caches are not reused

# Propofol FC placeholder: np.ndarray [n, n], e.g. np.load("fc_propofol.npy")
fc_propofol = None

# ---------------------------------------------------------------- data
sc_ctx, sc_ctx_labels, sc_sctx, sc_sctx_labels = load_sc(parcellation="schaefer_100")
fc_ctx, fc_ctx_labels, fc_sctx, fc_sctx_labels = load_fc(parcellation="schaefer_100")

weights = jnp.asarray(sc_ctx)
weights = weights.at[jnp.diag_indices(weights.shape[0])].set(0.0)
weights = weights / jnp.max(weights)
region_labels = list(sc_ctx_labels)
n_nodes = weights.shape[0]

fc_target = np.tanh(np.nan_to_num(fc_ctx, nan=0.0, posinf=0.0, neginf=0.0))
np.fill_diagonal(fc_target, 1.0)
fc_target = jnp.asarray(fc_target)

cividis_cmap = plt.cm.cividis
accent_blue = cividis_cmap(0.3)
accent_gold = cividis_cmap(0.85)
accent_mid = cividis_cmap(0.6)

fig, (ax1, ax3) = plt.subplots(1, 2, figsize=(5.4, 4))
im1 = ax1.imshow(weights, cmap="cividis", vmin=0, vmax=1)
ax1.set_title("Structural Weights")
plt.colorbar(im1, ax=ax1, fraction=0.046)
im3 = ax3.imshow(fc_target, vmin=0, vmax=1.0, cmap="cividis")
ax3.set_title("Target FC")
plt.colorbar(im3, ax=ax3, fraction=0.046)
plt.tight_layout()
plt.show()


# ---------------------------------------------------------------- model
class ReducedWongWangEIB(AbstractDynamics):
    """Two-population Reduced Wong-Wang model with E-I balance support"""

    STATE_NAMES = ("S_e", "S_i")
    INITIAL_STATE = (0.001, 0.001)
    AUXILIARY_NAMES = ("H_e", "H_i")

    DEFAULT_PARAMS = Bunch(
        a_e=310.0, b_e=124.93, d_e=0.160, gamma_e=0.641 / 1000, tau_e=100.0,
        w_p=1.4, W_e=1.0,
        a_i=615.0, b_i=177.12, d_i=0.087, gamma_i=1.0 / 1000, tau_i=10.0, W_i=0.7,
        J_N=0.15, J_i=1.0,
        I_o=0.382, I_ext=0.0,
        lamda=1.0,
    )

    COUPLING_INPUTS = {"coupling": 2}

    def dynamics(self, t, state, params, coupling, external) -> Tuple[jnp.ndarray, jnp.ndarray]:
        S_e = state[0]
        S_i = state[1]

        c_lre = params.J_N * coupling.coupling[0]
        c_ffi = params.J_N * coupling.coupling[1]

        J_N_S_e = params.J_N * S_e
        x_e_pre = (params.w_p * J_N_S_e - params.J_i * S_i
                   + params.W_e * params.I_o + c_lre + params.I_ext)
        x_e = params.a_e * x_e_pre - params.b_e
        H_e = x_e / (1.0 - jnp.exp(-params.d_e * x_e))
        dS_e_dt = -(S_e / params.tau_e) + (1.0 - S_e) * H_e * params.gamma_e

        x_i_pre = J_N_S_e - S_i + params.W_i * params.I_o + params.lamda * c_ffi
        x_i = params.a_i * x_i_pre - params.b_i
        H_i = x_i / (1.0 - jnp.exp(-params.d_i * x_i))
        dS_i_dt = -(S_i / params.tau_i) + H_i * params.gamma_i

        return jnp.array([dS_e_dt, dS_i_dt]), jnp.array([H_e, H_i])


class EIBLinearCoupling(InstantaneousCoupling):
    """Long-range excitation (wLRE) and feedforward inhibition (wFFI), both driven by S_e."""

    N_OUTPUT_STATES = 2
    EDGE_PARAMS = ("wLRE", "wFFI")

    DEFAULT_PARAMS = Bunch(wLRE=1.0, wFFI=1.0)

    def pre(self, incoming_states, local_states, params):
        S_e = incoming_states[0]
        c_lre = S_e * params.wLRE
        c_ffi = S_e * params.wFFI
        return jnp.stack([c_lre, c_ffi], axis=0)

    def post(self, summed_inputs, local_states, params):
        return summed_inputs


graph = DenseGraph(weights, region_labels=region_labels)
dynamics = ReducedWongWangEIB(J_i=jnp.ones((n_nodes)))

coupling = EIBLinearCoupling(incoming_states=["S_e"])
coupling.params.wLRE = jnp.ones((n_nodes, n_nodes))
coupling.params.wFFI = jnp.ones((n_nodes, n_nodes))

noise = AdditiveNoise(sigma=0.01, apply_to="S_e")

network = Network(
    dynamics=dynamics,
    coupling={"coupling": coupling},
    graph=graph,
    noise=noise,
)
print(f"Network created with {n_nodes} nodes")

solver = BoundedSolver(Heun(), low=0.0, high=1.0)
model, state = prepare(network, solver, t1=t1, dt=dt)

print("Running initial transient simulation...")
result_init = jax.block_until_ready(model(state))
network.update_history(result_init)

model_short, state_short = prepare(network, solver, t1=bold_TR, dt=dt)

print(f"Final S_e mean: {result_init.data[-1, 0, :].mean():.3f}")
print(f"Final S_i mean: {result_init.data[-1, 1, :].mean():.3f}")


def make_bold():
    return Bold(
        period=bold_TR,
        downsample_period=dt,
        voi=0,
        history=result_init.data[:, 0:1, :],
    )


bold_monitor = make_bold()
print("BOLD monitor initialized")

# ---------------------------------------------------------------- evaluation helpers
model_eval, state_eval, _state = None, None, None


def setup_eval_model():
    global model_eval, state_eval, _state
    model_eval, state_eval = prepare(network, Heun(), t1=t1, dt=dt)
    _state = copy.deepcopy(state_eval)


def eval_fc(J_i, wLRE, wFFI):
    _state.dynamics.J_i = J_i
    _state.coupling.coupling.wLRE = wLRE
    _state.coupling.coupling.wFFI = wFFI
    raw_result = model_eval(_state)
    bold_signal = bold_monitor(raw_result)
    return compute_fc(bold_signal, skip_t=20)


# ---------------------------------------------------------------- FIC
def FIC_update_rule(J_i, raw_data, eta_fic=0.1, target_fic=0.25):
    mean_S_i = jnp.mean(raw_data[:, 1], axis=0)
    mean_S_e = jnp.mean(raw_data[:, 0], axis=0)
    d_J_i = eta_fic * (mean_S_i * mean_S_e - target_fic * mean_S_i)
    return J_i + d_J_i


eta_fic = 0.5
target_fic = 0.25
n_fic_steps = 200


@cache(f"fic_tuning_{TAG}", redo=False)
def run_fic_tuning():
    state_fic = copy.deepcopy(state_short)
    bold_monitor_fic = copy.deepcopy(bold_monitor)

    raw_result_pre_fic = model_short(state_fic)

    history_accessor = lambda tree: tree.history
    bold_signal_fic = []
    mean_S_e_history = []
    key = jax.random.key(42)

    print("Starting FIC tuning...")
    for i in range(n_fic_steps):
        raw_result = model_short(state_fic)

        bold_result = bold_monitor_fic(raw_result)
        bold_signal_fic.append(bold_result.ys[0, 0, :])

        mean_S_e = jnp.mean(raw_result.data[:, 0, :])
        mean_S_e_history.append(mean_S_e)

        new_history = jnp.roll(bold_monitor_fic.history, -raw_result.data.shape[0], axis=0)
        new_history = new_history.at[-raw_result.data.shape[0]:, :, :].set(raw_result.data[:, 0:1, :])
        bold_monitor_fic = eqx.tree_at(history_accessor, bold_monitor_fic, new_history)

        state_fic.initial_state.dynamics = raw_result.data[-1]

        key, subkey = jax.random.split(key, 2)
        state_fic.noise.key = subkey

        state_fic.dynamics.J_i = FIC_update_rule(
            state_fic.dynamics.J_i, raw_result.data, eta_fic=eta_fic, target_fic=target_fic
        )

        if (i + 1) % 50 == 0:
            print(f"  Step {i+1}/{n_fic_steps}, Mean S_e: {mean_S_e:.4f}, Target: {target_fic:.4f}")

    raw_result_post_fic = model_short(state_fic)
    bold_signal_fic = jnp.array(bold_signal_fic)
    mean_S_e_history = jnp.array(mean_S_e_history)
    print(f"FIC done. Final mean S_e: {mean_S_e_history[-1]:.4f} (target {target_fic:.4f})")

    return {
        "state_fic": state_fic,
        "bold_monitor_fic": bold_monitor_fic,
        "raw_result_pre_fic": raw_result_pre_fic,
        "raw_result_post_fic": raw_result_post_fic,
        "bold_signal_fic": bold_signal_fic,
        "mean_S_e_history": mean_S_e_history,
    }


fic_results = run_fic_tuning()
state_fic = fic_results["state_fic"]
bold_monitor_fic = fic_results["bold_monitor_fic"]
raw_result_pre_fic = fic_results["raw_result_pre_fic"]
raw_result_post_fic = fic_results["raw_result_post_fic"]
bold_signal_fic = fic_results["bold_signal_fic"]
mean_S_e_history = fic_results["mean_S_e_history"]

fig = plt.figure(figsize=(8.1, 7))
gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(raw_result_pre_fic.data[:, 0, :], alpha=0.6, linewidth=0.8, color=accent_blue)
ax1.axhline(target_fic, color=accent_gold, linestyle="--", linewidth=2, label=f"Target ({target_fic})")
ax1.set(xlabel="Time step", ylabel="S_e", title="Before FIC", ylim=(0, 1))
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(raw_result_post_fic.data[:, 0, :], alpha=0.6, linewidth=0.8, color=accent_blue)
ax2.axhline(target_fic, color=accent_gold, linestyle="--", linewidth=2, label=f"Target ({target_fic})")
ax2.set(xlabel="Time step", ylabel="S_e", title="After FIC", ylim=(0, 1))
ax2.legend()
ax2.grid(True, alpha=0.3)

ax3 = fig.add_subplot(gs[1, 0])
ax3.plot(mean_S_e_history, linewidth=2, label="Mean S_e", color=accent_blue)
ax3.axhline(target_fic, color=accent_gold, linestyle="--", linewidth=2, label=f"Target ({target_fic})")
ax3.set(xlabel="FIC iteration", ylabel="Mean S_e", title="FIC Convergence")
ax3.legend()
ax3.grid(True, alpha=0.3)

ax4 = fig.add_subplot(gs[1, 1])
colors_bold = cividis_cmap(np.linspace(0.2, 0.9, bold_signal_fic.shape[1]))
for i in range(bold_signal_fic.shape[1]):
    ax4.plot(bold_signal_fic[:, i], alpha=0.3, linewidth=0.8, color=colors_bold[i])
ax4.plot(np.mean(bold_signal_fic, axis=1), color=accent_blue, linewidth=2.5, label="Mean", alpha=0.9)
ax4.set(xlabel="BOLD time point (TR)", ylabel="BOLD signal", title="BOLD Signal Evolution")
ax4.legend()
ax4.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# ---------------------------------------------------------------- EIB
def EI_update_rule(wLRE, wFFI, fc_pred, fc_target, eta_eib=0.02):
    diff_FC = fc_target - fc_pred
    rmse_FC = rmse(fc_target, fc_pred, axis=1)[:, None]
    wLRE_new = jnp.clip(wLRE + eta_eib * diff_FC * rmse_FC, 0, None)
    wFFI_new = jnp.clip(wFFI - eta_eib * diff_FC * rmse_FC, 0, None)
    return wLRE_new, wFFI_new


eta_fic = 0.1
eta_eib = 0.005
window_size = 150
n_eib_steps = 2000
snapshot_interval = 50


@cache(f"eib_tuning_{TAG}", redo=False)
def run_eib_tuning():
    state_ei = copy.deepcopy(state_fic)
    bold_monitor_ei = copy.deepcopy(bold_monitor_fic)
    history_accessor = lambda tree: tree.history

    bold_signal = bold_signal_fic[-window_size:].reshape((window_size, 1, n_nodes))

    fc_correlations = []
    fc_rmse_values = []
    key = jax.random.key(43)

    raw_result_pre_eib = model_short(state_ei)

    snapshots = {k: [] for k in
                 ["iterations", "bold_signal", "raw_timeseries", "J_i", "fc_pred",
                  "fc_corr", "fc_rmse", "wLRE", "wFFI"]}

    print("Starting combined FIC+EIB tuning...")
    for i in range(n_eib_steps):
        raw_result = model_short(state_ei)
        bold_result = bold_monitor_ei(raw_result)

        bold_signal = jnp.roll(bold_signal, -1, axis=0)
        bold_signal = bold_signal.at[-1, 0, :].set(bold_result.ys[0, 0, :])

        new_history = jnp.roll(bold_monitor_ei.history, -raw_result.data.shape[0], axis=0)
        new_history = new_history.at[-raw_result.data.shape[0]:, :, :].set(raw_result.data[:, 0:1, :])
        bold_monitor_ei = eqx.tree_at(history_accessor, bold_monitor_ei, new_history)

        state_ei.initial_state.dynamics = raw_result.data[-1]

        key, subkey = jax.random.split(key, 2)
        state_ei.noise.key = subkey

        state_ei.dynamics.J_i = FIC_update_rule(
            state_ei.dynamics.J_i, raw_result.data, eta_fic=eta_fic, target_fic=target_fic
        )

        fc_pred = compute_fc(bold_signal)
        wLRE_new, wFFI_new = EI_update_rule(
            state_ei.coupling.coupling.wLRE,
            state_ei.coupling.coupling.wFFI,
            fc_pred,
            fc_target,
            eta_eib=((i + 1) / n_eib_steps) * eta_eib,
        )
        state_ei.coupling.coupling.wLRE = wLRE_new
        state_ei.coupling.coupling.wFFI = wFFI_new

        fc_corr_val = fc_corr(fc_pred, fc_target)
        fc_rmse_val = jnp.sqrt(jnp.mean((fc_pred - fc_target) ** 2))
        fc_correlations.append(fc_corr_val)
        fc_rmse_values.append(fc_rmse_val)

        if (i + 1) % snapshot_interval == 0:
            snapshots["iterations"].append(i + 1)
            snapshots["bold_signal"].append(np.array(bold_signal[:, 0, :]))
            snapshots["raw_timeseries"].append(np.array(raw_result.data[:, 0, :]))
            snapshots["J_i"].append(np.array(state_ei.dynamics.J_i.flatten()))
            snapshots["wLRE"].append(np.array(state_ei.coupling.coupling.wLRE))
            snapshots["wFFI"].append(np.array(state_ei.coupling.coupling.wFFI))
            snapshots["fc_pred"].append(np.array(fc_pred))
            snapshots["fc_corr"].append(float(fc_corr_val))
            snapshots["fc_rmse"].append(float(fc_rmse_val))
            print(f"  Step {i+1}/{n_eib_steps}, FC corr: {fc_corr_val:.4f}, FC RMSE: {fc_rmse_val:.4f}")

    raw_result_post_eib = model_short(state_ei)
    print("FIC+EIB tuning complete")

    return {
        "state_ei": state_ei,
        "raw_result_pre_eib": raw_result_pre_eib,
        "raw_result_post_eib": raw_result_post_eib,
        "fc_correlations": jnp.array(fc_correlations),
        "fc_rmse_values": jnp.array(fc_rmse_values),
        "snapshots": snapshots,
    }


eib_results = run_eib_tuning()
state_ei = eib_results["state_ei"]
fc_correlations = eib_results["fc_correlations"]
fc_rmse_values = eib_results["fc_rmse_values"]
snapshots = eib_results["snapshots"]


def create_animation_gif(output_path="ei_tuning_animation.gif", fps=2):
    fig = plt.figure(figsize=(10, 8), layout="tight")

    def update_frame(snapshot_idx):
        fig.clear()
        gs = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.5)

        iteration = snapshots["iterations"][snapshot_idx]
        bold_sig = snapshots["bold_signal"][snapshot_idx]
        raw_ts = snapshots["raw_timeseries"][snapshot_idx]
        J_i_vals = snapshots["J_i"][snapshot_idx]
        wLRE_mat = snapshots["wLRE"][snapshot_idx]
        wFFI_mat = snapshots["wFFI"][snapshot_idx]
        fc_pred_mat = snapshots["fc_pred"][snapshot_idx]
        fc_corr_val = snapshots["fc_corr"][snapshot_idx]

        ax1 = fig.add_subplot(gs[0, 0])
        cols = cividis_cmap(np.linspace(0.2, 0.9, bold_sig.shape[1]))
        for i in range(bold_sig.shape[1]):
            ax1.plot(bold_sig[:, i], alpha=0.3, linewidth=0.8, color=cols[i])
        ax1.set(xlabel="BOLD time point (TR)", ylabel="BOLD signal", title="BOLD Signal")
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, 2)

        ax2 = fig.add_subplot(gs[0, 1])
        ax2.plot(raw_ts, alpha=0.5, linewidth=1, color=accent_blue)
        ax2.axhline(target_fic, color=accent_gold, linestyle="--", linewidth=2)
        ax2.set(xlabel="Time step", ylabel="S_e", title="Excitatory Activity", ylim=(0, 1))
        ax2.grid(True, alpha=0.3)

        ax3 = fig.add_subplot(gs[0, 2])
        ax3.bar(range(n_nodes), J_i_vals, alpha=0.7, color=accent_mid)
        ax3.set(xlabel="Region", ylabel="J_i", title="Inhibitory Weights (J_i)", ylim=(0, 2.2))
        ax3.grid(True, alpha=0.3, axis="y")

        ax4 = fig.add_subplot(gs[1, 0])
        im4 = ax4.imshow(fc_target, vmin=0, vmax=1.0, cmap="cividis")
        ax4.set_title("Target FC")
        plt.colorbar(im4, ax=ax4, fraction=0.046)

        ax5 = fig.add_subplot(gs[1, 1])
        im5 = ax5.imshow(fc_pred_mat, vmin=0, vmax=1.0, cmap="cividis")
        ax5.set_title(f"Predicted FC r = {fc_corr_val:.2f}")
        plt.colorbar(im5, ax=ax5, fraction=0.046)

        ax6 = fig.add_subplot(gs[1, 2])
        im6 = ax6.imshow(fc_pred_mat - np.asarray(fc_target), vmin=-0.5, vmax=0.5, cmap="RdBu_r")
        ax6.set_title("FC Difference")
        plt.colorbar(im6, ax=ax6, fraction=0.046)

        ax7 = fig.add_subplot(gs[2, 0])
        im7 = ax7.imshow(wLRE_mat, vmin=0.8, vmax=2.2, cmap="cividis")
        ax7.set_title(f"wLRE (r={np.corrcoef(wLRE_mat.flatten(), np.asarray(fc_target).flatten())[0, 1]:.3f})")
        plt.colorbar(im7, ax=ax7, fraction=0.046)

        ax8 = fig.add_subplot(gs[2, 1])
        im8 = ax8.imshow(wFFI_mat, vmin=0, vmax=1.2, cmap="cividis")
        ax8.set_title(f"wFFI (r={np.corrcoef(wFFI_mat.flatten(), np.asarray(fc_target).flatten())[0, 1]:.3f})")
        plt.colorbar(im8, ax=ax8, fraction=0.046)

        ax9 = fig.add_subplot(gs[2, 2])
        ax9_twin = ax9.twinx()
        line1 = ax9.plot(fc_correlations, linewidth=1.5, alpha=0.7, color=accent_blue, label="FC Correlation")
        line2 = ax9_twin.plot(fc_rmse_values, linewidth=1.5, alpha=0.7, color=accent_gold, label="FC RMSE")
        idx = min(iteration, len(fc_correlations) - 1)
        ax9.axvline(idx, color=accent_mid, linestyle="--", linewidth=2, alpha=0.8)
        ax9.plot(idx, fc_correlations[idx], "o", color=accent_blue, markersize=8, zorder=5)
        ax9_twin.plot(idx, fc_rmse_values[idx], "o", color=accent_gold, markersize=8, zorder=5)
        ax9.set(xlabel="Iteration", title="Convergence")
        ax9.set_ylabel("FC Correlation", color=accent_blue)
        ax9_twin.set_ylabel("FC RMSE", color=accent_gold)
        ax9.grid(True, alpha=0.3)
        lines = line1 + line2
        ax9.legend(lines, [l.get_label() for l in lines], loc="center left", fontsize=8)

        fig.suptitle(f"Iteration {iteration}/{n_eib_steps}", fontsize=16, fontweight="bold")

    n_frames = len(snapshots["iterations"])
    frame_sequence = list(range(n_frames)) + [n_frames - 1] * 5
    anim = FuncAnimation(fig, update_frame, frames=frame_sequence, interval=1000 / fps, repeat=True)
    anim.save(output_path, writer=PillowWriter(fps=fps))
    plt.close()
    print(f"Animation saved to {output_path}")


create_animation_gif("ei_tuning_animation.gif", fps=2)

# ---------------------------------------------------------------- evaluate tuned model
setup_eval_model()

print("Computing untuned FC...")
fc_pre_eib = eval_fc(state.dynamics.J_i, state.coupling.coupling.wLRE, state.coupling.coupling.wFFI)

print("Computing FIC+EIB tuned FC...")
fc_post_eib = eval_fc(state_ei.dynamics.J_i, state_ei.coupling.coupling.wLRE, state_ei.coupling.coupling.wFFI)

fc_corr_pre = fc_corr(fc_pre_eib, fc_target)
fc_corr_post = fc_corr(fc_post_eib, fc_target)
fc_rmse_pre = jnp.sqrt(jnp.mean((fc_pre_eib - fc_target) ** 2))
fc_rmse_post = jnp.sqrt(jnp.mean((fc_post_eib - fc_target) ** 2))

print("\nFC Quality Metrics (untuned vs FIC+EIB tuned):")
print(f"  Untuned - Correlation: {fc_corr_pre:.4f}, RMSE: {fc_rmse_pre:.4f}")
print(f"  Tuned   - Correlation: {fc_corr_post:.4f}, RMSE: {fc_rmse_post:.4f}")
print(f"  Improvement: dcorr = {fc_corr_post - fc_corr_pre:+.4f}, dRMSE = {fc_rmse_post - fc_rmse_pre:+.4f}")

fig = plt.figure(figsize=(8.1, 4.63))
gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.4, height_ratios=[1, 0.6])
for j, (mat, title) in enumerate([
    (fc_target, "Target FC\n(Empirical)"),
    (fc_pre_eib, f"Untuned FC\nCorr: {fc_corr_pre:.3f}, RMSE: {fc_rmse_pre:.3f}"),
    (fc_post_eib, f"Tuned FC\nCorr: {fc_corr_post:.3f}, RMSE: {fc_rmse_post:.3f}"),
]):
    ax = fig.add_subplot(gs[0, j])
    im = ax.imshow(mat, vmin=0, vmax=1.0, cmap="cividis")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046)

ax4 = fig.add_subplot(gs[1, :])
ax4_twin = ax4.twinx()
line1 = ax4.plot(fc_correlations, linewidth=2.5, color=accent_blue, label="FC Correlation")
ax4.set_xlabel("EIB iteration")
ax4.set_ylabel("FC Correlation with Target", color=accent_blue)
ax4.set_xlim(0, len(fc_correlations))
ax4.grid(True, alpha=0.3)
line2 = ax4_twin.plot(fc_rmse_values, linewidth=2.5, color=accent_gold, label="FC RMSE")
ax4_twin.set_ylabel("FC RMSE", color=accent_gold)
lines = line1 + line2
ax4.legend(lines, [l.get_label() for l in lines], loc="center left")
ax4.set_title("EIB Convergence")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------- gradient optimization
t1_opt = 5 * 60_000
solver_opt = BoundedSolver(Heun(), low=0.0, high=1.0)
model_opt, state_opt = prepare(network, solver_opt, t1=t1_opt, dt=dt)
bold_monitor_opt = make_bold()


def loss(state):
    ts = model_opt(state)
    bold = bold_monitor_opt(ts)
    fc_pred = compute_fc(bold, skip_t=30)
    fc_loss = rmse(fc_pred, fc_target)
    mean_activity = jnp.mean(ts.data[-500:, 0, :], axis=0)
    activity_loss = jnp.mean((mean_activity - target_fic) ** 2)
    return fc_loss + activity_loss


print(f"Initial loss: {loss(state_opt):.4f}")

state_opt.dynamics.J_i = Parameter(state_opt.dynamics.J_i)
state_opt.coupling.coupling.wLRE = BoundedParameter(jnp.ones((n_nodes, n_nodes)), low=0.0, high=jnp.inf)
state_opt.coupling.coupling.wFFI = BoundedParameter(jnp.ones((n_nodes, n_nodes)), low=0.0, high=jnp.inf)


@cache(f"gradient_optimization_{TAG}", redo=False)
def run_gradient_optimization():
    optimizer = OptaxOptimizer(
        loss,
        optax.adamaxw(learning_rate=0.033),
        callback=MultiCallback([DefaultPrintCallback(), SavingLossCallback()]),
    )
    return optimizer.run(state_opt, max_steps=66)


optimized_state, fitting_data = run_gradient_optimization()

fc_opt = eval_fc(
    optimized_state.dynamics.J_i,
    optimized_state.coupling.coupling.wLRE,
    optimized_state.coupling.coupling.wFFI,
)
fc_corr_opt = fc_corr(fc_opt, fc_target)
fc_rmse_opt = rmse(fc_opt, fc_target)

print("\nGradient optimization results:")
print(f"  Untuned   - Correlation: {fc_corr_pre:.4f}, RMSE: {fc_rmse_pre:.4f}")
print(f"  Optimized - Correlation: {fc_corr_opt:.4f}, RMSE: {fc_rmse_opt:.4f}")
print(f"  Final G value: {jnp.sum(weights * optimized_state.coupling.coupling.wLRE) / jnp.sum(weights):.4f}")
print(f"  Final J_i mean: {jnp.mean(optimized_state.dynamics.J_i):.4f}")

loss_values = fitting_data["loss"].save
n_steps = len(loss_values)

fig = plt.figure(figsize=(8.1, 6))
gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.4)

ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(loss_values, linewidth=2, color="k", alpha=0.9)
ax1.scatter(0, loss_values[0], s=80, color=accent_blue, zorder=5)
ax1.scatter(n_steps - 1, loss_values.array[-1], s=80, color=accent_gold, zorder=5)
ax1.set(xlabel="Optimization Step", ylabel="Combined Loss", title="Loss Convergence")
ax1.grid(True, alpha=0.3)

for pos, mat, title in [
    ((0, 1), optimized_state.coupling.coupling.wFFI, "Optimized wFFI"),
    ((0, 2), optimized_state.coupling.coupling.wLRE, "Optimized wLRE"),
]:
    ax = fig.add_subplot(gs[pos])
    im = ax.imshow(mat, vmin=0, vmax=2, cmap="cividis")
    ax.set(title=title, xlabel="Source", ylabel="Target")
    plt.colorbar(im, ax=ax, fraction=0.046)

for pos, mat, title in [
    ((1, 0), fc_target, "Target FC"),
    ((1, 1), fc_pre_eib, f"Untuned FC\nCorr: {fc_corr_pre:.3f}"),
    ((1, 2), fc_opt, f"Optimized FC\nCorr: {fc_corr_opt:.3f}"),
]:
    ax = fig.add_subplot(gs[pos])
    im = ax.imshow(mat, vmin=0, vmax=1.0, cmap="cividis")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046)
plt.savefig("tvb_optim_fc.png", dpi=300, bbox_inches="tight")
plt.show()

np.savez(
    "tvboptim_fitted_params.npz",
    weights=np.asarray(weights),
    fc_target=np.asarray(fc_target),
    region_labels=np.asarray(region_labels),
    opt_G_eff=float(jnp.sum(weights * optimized_state.coupling.coupling.wLRE) / jnp.sum(weights)),
    opt_J_i=np.asarray(jnp.asarray(optimized_state.dynamics.J_i)),
    opt_wLRE=np.asarray(jnp.asarray(optimized_state.coupling.coupling.wLRE)),
    opt_wFFI=np.asarray(jnp.asarray(optimized_state.coupling.coupling.wFFI)),
    eib_G_eff=float(jnp.sum(weights * state_ei.coupling.coupling.wLRE) / jnp.sum(weights)),
    eib_J_i=np.asarray(jnp.asarray(state_ei.dynamics.J_i)),
    eib_wLRE=np.asarray(jnp.asarray(state_ei.coupling.coupling.wLRE)),
    eib_wFFI=np.asarray(jnp.asarray(state_ei.coupling.coupling.wFFI)),
    dt=dt, bold_TR=bold_TR, t1=t1, noise_sigma=0.01, target_fic=target_fic,
)

# ---------------------------------------------------------------- propofol gain sweep
a_i0 = 615.0
a_e0 = 310.0
ratios = np.round(np.arange(0.0, 3.0001, 0.1), 2)   # multiples of the original gain
N_SEEDS = 1                                         # raise to 3+ for final runs


def run_gain(ratio_i=1.0, ratio_e=1.0, seed=0):
    """Simulate the tuned (awake) model with scaled a_i / a_e. J_i, wLRE, wFFI stay as tuned."""
    _state.dynamics.a_i = a_i0 * ratio_i
    _state.dynamics.a_e = a_e0 * ratio_e
    _state.dynamics.J_i = state_ei.dynamics.J_i
    _state.coupling.coupling.wLRE = state_ei.coupling.coupling.wLRE
    _state.coupling.coupling.wFFI = state_ei.coupling.coupling.wFFI
    _state.noise.key = jax.random.key(seed)
    raw = model_eval(_state)
    fc = np.nan_to_num(np.asarray(compute_fc(bold_monitor(raw), skip_t=20)))
    return fc, float(jnp.mean(raw.data[:, 0, :]))


def fc_metrics(fc, fc_ref):
    fc, ref = np.asarray(fc), np.asarray(fc_ref)
    iu_a = np.triu_indices(fc.shape[0], k=1)
    iu_b = np.triu_indices(ref.shape[0], k=1)
    ks = ks_2samp(fc[iu_a], ref[iu_b]).statistic
    r = np.corrcoef(fc[iu_a], ref[iu_b])[0, 1] if fc.shape == ref.shape else np.nan
    return ks, r


def sweep(which, fc_ref):
    out = {"ratio": [], "S_e": [], "ks": [], "r": []}
    for ratio in ratios:
        runs = [run_gain(**{f"ratio_{which}": ratio}, seed=k) for k in range(N_SEEDS)]
        fc = np.mean([x[0] for x in runs], axis=0)
        ks, r = fc_metrics(fc, fc_ref)
        out["ratio"].append(ratio)
        out["S_e"].append(np.mean([x[1] for x in runs]))
        out["ks"].append(ks)
        out["r"].append(r)
        print(f"  a_{which} x{ratio:.1f}  S_e={out['S_e'][-1]:.3f}  KS={ks:.3f}  r={r:.3f}")
    return {k: np.array(v) for k, v in out.items()}


if fc_propofol is None:
    print("\nSet fc_propofol (np.ndarray [n, n]) to run the gain sweep.")
else:
    fc_propofol = np.asarray(fc_propofol)
    ks_ref, r_ref = fc_metrics(np.asarray(fc_target), fc_propofol)
    print(f"\nReference ENIGMA vs propofol FC: KS={ks_ref:.3f}, r={r_ref:.3f}")

    print("Sweeping inhibitory gain a_i...")
    res_i = sweep("i", fc_propofol)
    print("Sweeping excitatory gain a_e...")
    res_e = sweep("e", fc_propofol)

    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for row, (res, name) in enumerate([(res_i, "a_i"), (res_e, "a_e")]):
        ax = axes[row, 0]
        ax.plot(res["ratio"], res["ks"], "o-", color=accent_blue, label="KS distance")
        ax.axhline(ks_ref, color=accent_gold, linestyle="--", label="ENIGMA vs propofol")
        ax.set(xlabel=f"{name} ratio (1 = tuned)", ylabel="KS distance", title=f"{name} sweep")
        ax.grid(True, alpha=0.3)
        ax.legend()

        ax = axes[row, 1]
        ax.plot(res["S_e"], res["ks"], "o-", color=accent_blue)
        ax.set(xlabel="Mean S_e", ylabel="KS distance", title=f"KS vs mean S_e ({name})")
        ax.grid(True, alpha=0.3)

        best = np.argmin(res["ks"])
        print(f"Best {name} ratio by KS: {res['ratio'][best]:.1f} (KS={res['ks'][best]:.3f}, S_e={res['S_e'][best]:.3f})")
    plt.tight_layout()
    plt.savefig("gain_sweep.png", dpi=300, bbox_inches="tight")
    plt.show()

    np.savez("gain_sweep.npz",
             ratios=ratios,
             i_S_e=res_i["S_e"], i_ks=res_i["ks"], i_r=res_i["r"],
             e_S_e=res_e["S_e"], e_ks=res_e["ks"], e_r=res_e["r"],
             ks_ref=ks_ref, r_ref=r_ref)