"""
Training data QC: bag size and feature norm, healthy (M_idx=0) vs non-healthy (M_idx=1).

    from training_qc import collect_slide_stats, summarize, bag_size_confound, plot_bag_size_hist, plot_norm_vs_bag_size

    slide_df, tile_df = collect_slide_stats(df_training_clean, zarr_dir, feature_key="features_h-optimus-0_mpp0.5")
    summarize(slide_df, tile_df)
    bag_size_confound(slide_df)
    plot_bag_size_hist(slide_df)
    plot_norm_vs_bag_size(slide_df)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from wsidata import open_wsi

from paper_style import MM, NEG_C, POS_C

CLASS_NAMES = {0: "Healthy", 1: "Non-healthy"}
CLASS_COLORS = {0: NEG_C, 1: POS_C}


def collect_slide_stats(df, zarr_dir, feature_key="features_h-optimus-0_mpp0.5",
                        filename_col="filename", label_col="M_idx"):
    """
    Open every slide in `df` and read its feature table.

    Returns
    -------
    slide_df : one row per slide (filename, M_idx, bag_size, mean_norm, median_norm)
    tile_df  : one row per tile (filename, M_idx, feature_norm)
    """
    labels = df.drop_duplicates(filename_col).set_index(filename_col)[label_col].to_dict()
    print(f"Slides in list: {len(labels)}")

    slide_rows, tile_parts, skipped = [], [], []
    for slide_path, label in labels.items():
        zarr_path = os.path.join(zarr_dir, os.path.basename(str(slide_path)).replace(".mrxs", ".zarr"))
        try:
            wsi = open_wsi(slide_path, zarr_path)
        except Exception as e:
            skipped.append((slide_path, f"open failed: {e}"))
            continue

        if feature_key not in wsi.tables:
            skipped.append((slide_path, f"no table '{feature_key}'"))
            continue
        X = np.asarray(wsi.tables[feature_key].X)
        if X.size == 0:
            skipped.append((slide_path, "empty feature table"))
            continue

        norms = np.linalg.norm(X, axis=1)
        slide_rows.append({
            "filename": slide_path,
            "M_idx": label,
            "bag_size": X.shape[0],
            "mean_norm": float(norms.mean()),
            "median_norm": float(np.median(norms)),
        })
        tile_parts.append(pd.DataFrame({"filename": slide_path, "M_idx": label, "feature_norm": norms}))

    print(f"Slides with features: {len(slide_rows)}, skipped: {len(skipped)}")
    for path, reason in skipped:
        print(f"  skipped {os.path.basename(str(path))}: {reason}")

    slide_df = pd.DataFrame(slide_rows)
    tile_df = pd.concat(tile_parts, ignore_index=True) if tile_parts else pd.DataFrame(
        columns=["filename", "M_idx", "feature_norm"])
    return slide_df, tile_df


def _by_class(series, labels, decimals):
    out = series.groupby(labels).agg(["count", "mean", "std", "median"]).round(decimals)
    return out.rename(index=CLASS_NAMES)


def summarize(slide_df, tile_df):
    """Print bag size and feature norm summaries per class. Returns the tables as a dict."""
    tables = {
        "bag_size_per_slide": _by_class(slide_df["bag_size"], slide_df["M_idx"], 2),
        "norm_per_slide": _by_class(slide_df["mean_norm"], slide_df["M_idx"], 4),
        "norm_per_tile": _by_class(tile_df["feature_norm"], tile_df["M_idx"], 4),
    }
    print("\nBag size (per slide):\n", tables["bag_size_per_slide"])
    print("\nMean feature norm (per slide):\n", tables["norm_per_slide"])
    print("\nFeature norm (per tile):\n", tables["norm_per_tile"])
    return tables


def bag_size_confound(slide_df, n_splits=5, seed=42):
    """
    Does bag size alone separate the classes?
    Mann-Whitney U (non-healthy vs healthy) plus out-of-fold AUC of label ~ log(bag_size).
    """
    healthy = slide_df.loc[slide_df["M_idx"] == 0, "bag_size"]
    disease = slide_df.loc[slide_df["M_idx"] == 1, "bag_size"]

    u_stat, p_value = mannwhitneyu(disease, healthy, alternative="two-sided")
    # r > 0: non-healthy slides tend to have larger bags
    rank_biserial = 2 * u_stat / (len(disease) * len(healthy)) - 1

    print("\nMann-Whitney U (bag_size, non-healthy vs healthy):")
    print(f"  U = {u_stat:.1f}, p = {p_value:.2e}, rank-biserial r = {rank_biserial:.3f}")
    print(f"  Median bag_size: healthy {healthy.median():.0f} (n={len(healthy)}), "
          f"non-healthy {disease.median():.0f} (n={len(disease)})")

    y = slide_df["M_idx"].to_numpy()
    X = np.log(slide_df["bag_size"].to_numpy(dtype=float)).reshape(-1, 1)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    fold_aucs = []
    for train_idx, test_idx in skf.split(X, y):
        clf = LogisticRegression().fit(X[train_idx], y[train_idx])
        fold_aucs.append(roc_auc_score(y[test_idx], clf.predict_proba(X[test_idx])[:, 1]))

    mean_auc, std_auc = float(np.mean(fold_aucs)), float(np.std(fold_aucs))
    print(f"\nlabel ~ log(bag_size): out-of-fold AUC = {mean_auc:.3f} ± {std_auc:.3f} "
          f"(folds: {', '.join(f'{a:.3f}' for a in fold_aucs)})")
    print("  ~0.5 = no bag-size confound; well above 0.5 = bag size alone predicts the label")

    return {"U": u_stat, "p": p_value, "rank_biserial": rank_biserial,
            "fold_aucs": fold_aucs, "mean_auc": mean_auc, "std_auc": std_auc}


def _legend_label(slide_df, cls):
    return f"{CLASS_NAMES[cls]} (n={(slide_df['M_idx'] == cls).sum()})"


def plot_bag_size_hist(slide_df, bins=50, save_path=None):
    """Stacked bag size histogram per class; mean (solid) and median (dashed) lines, values in the legend."""
    fig, ax = plt.subplots(figsize=(89 * MM, 65 * MM))
    edges = np.histogram_bin_edges(slide_df["bag_size"], bins=bins)

    classes = [c for c in [0, 1] if (slide_df["M_idx"] == c).any()]
    values = [slide_df.loc[slide_df["M_idx"] == c, "bag_size"] for c in classes]
    labels = [f"{CLASS_NAMES[c]} (n={len(v)}, mean={v.mean():.1f}, median={v.median():.1f})"
              for c, v in zip(classes, values)]
    colors = [CLASS_COLORS[c] for c in classes]

    ax.hist(values, bins=edges, stacked=True, color=colors, alpha=0.5, label=labels,
            edgecolor="white", linewidth=0.5)
    for v, color in zip(values, colors):
        ax.axvline(v.mean(), color=color, linestyle="-", linewidth=1)
        ax.axvline(v.median(), color=color, linestyle="--", linewidth=1)

    # Legend above the axes so it never covers bars or the mean/median lines
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), borderaxespad=0.2)
    ax.set_xlabel("Tiles per slide (bag size)")
    ax.set_ylabel("Number of slides")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path)
    return fig, ax


def plot_norm_vs_bag_size(slide_df, save_path=None):
    """Per-slide mean feature norm against bag size, coloured by class."""
    fig, ax = plt.subplots(figsize=(89 * MM, 65 * MM))
    for cls in [0, 1]:
        sub = slide_df[slide_df["M_idx"] == cls]
        if sub.empty:
            continue
        ax.scatter(sub["bag_size"], sub["mean_norm"], s=20, alpha=0.6, color=CLASS_COLORS[cls],
                   label=_legend_label(slide_df, cls), edgecolor="white", linewidth=0.5)

    ax.set_xlabel("Tiles per slide (bag size)")
    ax.set_ylabel("Mean feature norm (L2)")
    ax.legend(frameon=False)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path)
    return fig, ax
