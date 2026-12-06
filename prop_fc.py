import re
from pathlib import Path
import datalad.api as dl
import jax.numpy as jnp
import numpy as np
import pandas as pd
from enigmatoolbox.datasets import load_fc


def normalize_schaefer_label(label: str) -> str:
    """Extract canonical '7Networks_<HEMI>_<NET>_<ID>' core for matching."""
    lbl = str(label).strip()
    lbl = re.sub(r"^(lh|rh)_", "", lbl, flags=re.IGNORECASE)
    lbl = re.sub(r"-(lh|rh)$", "", lbl, flags=re.IGNORECASE)
    lbl = re.sub(r"^\d+Parcels_", "", lbl, flags=re.IGNORECASE)
    return lbl


def fetch_and_average_ds006623_fc(
    clone_dir: str | Path = "./ds006623_datalad",
    drop_after: bool = True,
    dtype: jnp.dtype = jnp.float32,
) -> tuple[jnp.ndarray, list[str]]:
    """Clone ds006623 index via DataLad, fetch only 4S156 resting-state FCs, and return JAX array."""
    ds_path = Path(clone_dir).resolve()
    repo_url = "https://github.com"

    # 1. Clone lightweight Git/git-annex metadata (does NOT download MRI/NIfTI files)
    if not ds_path.exists():
        print(f"Cloning ds006623 metadata index into {ds_path}...")
        ds = dl.clone(source=repo_url, path=str(ds_path))
    else:
        ds = dl.Dataset(str(ds_path))

    # 2. Find matching symlinks in the cloned file tree before downloading content
    fc_files = sorted(ds_path.rglob("*task-rest*seg-4S156Parcels*relmat.tsv"))
    if not fc_files:
        fc_files = sorted(ds_path.rglob("*task-rest*atlas-4S156Parcels*corrmat.tsv"))

    if not fc_files:
        raise FileNotFoundError("No resting-state 4S156 correlation TSVs found in ds006623 index.")

    print(f"Fetching {len(fc_files)} small TSV files via DataLad...")
    rel_paths = [str(f.relative_to(ds_path)) for f in fc_files]
    ds.get(rel_paths)

    # 3. Load, slice first 100 Schaefer parcels, and Fisher r-to-z average
    z_matrices = []
    ds_labels = None

    for fpath in fc_files:
        df = pd.read_csv(fpath, sep="\t", index_col=0)
        if ds_labels is None:
            ds_labels = list(df.columns[:100])

        fc_100 = df.iloc[:100, :100].to_numpy(dtype=np.float64)
        fc_clipped = np.clip(fc_100, -0.999999, 0.999999)
        z_matrices.append(np.arctanh(fc_clipped))

    mean_z = np.nanmean(np.stack(z_matrices, axis=0), axis=0)
    mean_fc = np.tanh(mean_z)
    np.fill_diagonal(mean_fc, 1.0)

    # 4. Free annexed file contents if you don't want to keep them on disk
    if drop_after:
        ds.drop(rel_paths, reckless="kill")
        print("Dropped downloaded TSV contents from local disk.")

    return jnp.asarray(mean_fc, dtype=dtype), ds_labels


def align_fc_to_enigma(
    fc_jax: jnp.ndarray,
    ds_labels: list[str],
) -> tuple[jnp.ndarray, list[str]]:
    """Compare ds006623 labels against ENIGMA Schaefer 100 and reorder the JAX FC matrix."""
    _, enigma_labels_raw, _, _ = load_fc(parcellation="schaefer_100")
    enigma_labels = [str(lbl) for lbl in enigma_labels_raw]

    print("\n=== Label Comparison: ds006623 vs. ENIGMA ===")
    print(f"ds006623 sample : {ds_labels[:2]}")
    print(f"ENIGMA sample   : {enigma_labels[:2]}")

    ds_norm_to_idx = {normalize_schaefer_label(lbl): i for i, lbl in enumerate(ds_labels)}
    perm_idx = np.array([ds_norm_to_idx[normalize_schaefer_label(lbl)] for lbl in enigma_labels], dtype=int)

    moved = int(np.sum(perm_idx != np.arange(100)))
    print(f"Re-arranged {moved}/100 parcels to match ENIGMA order.")

    fc_aligned = fc_jax[jnp.ix_(perm_idx, perm_idx)]
    return fc_aligned, enigma_labels


if __name__ == "__main__":
    raw_fc, ds_labels = fetch_and_average_ds006623_fc()
    aligned_fc, enigma_labels = align_fc_to_enigma(raw_fc, ds_labels)
    print(f"\nFinal JAX array: shape={aligned_fc.shape}, dtype={aligned_fc.dtype}")
