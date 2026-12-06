from enigmatoolbox.datasets import load_sc, load_fc
from nilearn import plotting
#from tvb.simulator.lab import *
import numpy as np
from matplotlib import pyplot as plt
#from tvb.simulator.lab import *
#from tvb.datatypes import graph
#from tvb.datatypes.time_series import TimeSeriesRegion
import polars as pl
import os
import re
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


#Get sc and fc from enigma
sc_ctx, sc_ctx_labels, sc_sctx, sc_sctx_labels = load_sc(parcellation="schaefer_100")
fc_ctx, fc_ctx_labels, fc_sctx, fc_sctx_labels = load_fc(parcellation="schaefer_100")

#convert z scores to pearson r
fc_ctx = np.tanh(fc_ctx)
#print(len(fc_ctx_labels))
#plot enigma fc
fc_enigma = plotting.plot_matrix(fc_ctx, labels= fc_ctx_labels, reorder = False)
plt.title("Functional Connectivity - ENIGMA")
plt.savefig("FC_Enigma.png", dpi=300, bbox_inches="tight")
plt.show()

#get empirical matrix
fc_emp = pl.read_csv(r"C:\Users\tripa\OneDrive - Simon Fraser University (1sfu)\Desktop\bpk498\ds006623_relmat_only\derivatives\xcp_d_with_GSR_bandpass_output\sub-02\func\sub-02_task-rest_run-1_space-MNI152NLin2009cAsym_seg-4S156Parcels_stat-pearsoncorrelation_relmat.tsv", separator="\t")
emp_mat = (fc_emp.drop("Node").with_columns(pl.all().cast(pl.Float64, strict=False)).to_numpy()[:100, :100])

#plot empirical matrix
fc_prop = plotting.plot_matrix(emp_mat, labels= fc_ctx_labels, reorder = False)
plt.title("Functional Connectivity - Propofol")
plt.show()

#Average fc over all subjects
pattern = re.compile(
    r"sub-(?:0[1-9]|[12][0-9]|30)_task-rest_run-[12]_.*seg-4S156Parcels_stat-pearsoncorrelation_relmat\.tsv$"
)

root = r"C:\Users\tripa\OneDrive - Simon Fraser University (1sfu)\Desktop\bpk498\ds006623_relmat_only\derivatives"
arr_3d = np.empty((0, 100, 100))

for folder, _, files in os.walk(root):
    for f in files:
        path = os.path.join(folder, f)
        if pattern.search(f) and os.path.exists(path):
            df = pl.read_csv(path, separator="\t", null_values=["n/a", "na", "NaN", "nan", ""])
            mat = df.drop("Node").with_columns(pl.all().cast(pl.Float64, strict=False)).to_numpy()[:100, :100]
            arr_3d = np.concatenate([arr_3d, mat[None, :, :]], axis=0)

avg_fc = np.nanmean(arr_3d, axis=0)

#Plot average matrix
fc_prop = plotting.plot_matrix(avg_fc, labels= fc_ctx_labels, reorder = False)
plt.title("Functional Connectivity - Propofol (avg)")
plt.savefig("FC_propofol.png", dpi=300, bbox_inches="tight")
plt.show()

region_labels = list(sc_ctx_labels)
np.save("region_labels.npy", np.asarray(region_labels))
sc_enigma_mat = jnp.asarray(sc_ctx)
jnp.save("sc_enigma.npy", np.tanh(sc_ctx))
fc_enigma_mat = jnp.asarray(fc_ctx)
jnp.save("fc_enigma.npy", fc_enigma_mat)
fc_prop_mat = jnp.asarray(avg_fc)
jnp.save("fc_prop.npy", fc_prop_mat)
