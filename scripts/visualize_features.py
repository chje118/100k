"""
Example usage:
from visualize_features import FeatureVisualizer

viz = FeatureVisualizer(
    meta,                      
    zarr_dir=zarr_dir,
    cache_path=wsi_cache,
    model="h-optimus-0",
    label_col="diagnose", 
    filename_col="path",
)"""
import os
import gc
import pickle
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tqdm import tqdm
from wsidata import open_wsi

from helper_functions import subset_df_processed
from paper_style import MM, PALETTE  # shared figure style
from tissue_artifact_segmentation import _load_cache, label_tiles_by_artifact

# Fixed colors, so each artifact has the same color in every figure
ARTIFACT_COLORS = dict(zip(
    ["Fold", "Dark spot & Foreign Object", "PenMarking", "Edge & Air Bubble", "Out of Focus"], PALETTE))
SAME_ARTIFACT = {"Darkspot & Foreign Object": "Dark spot & Foreign Object"}  # spelling differs between lazyslide versions


class FeatureVisualizer:
    def __init__(self, df: pd.DataFrame, zarr_dir: str, cache_path: str, model: str, label_col: str, aggregated: bool = True, filename_col: str = "filename"):
        self.df = df.copy()
        self.zarr_dir = zarr_dir
        self.cache_path = cache_path
        self.model = str(model)
        self.feature_key = f"features_{self.model}_mpp0.5"
        self.label_col = label_col
        self.aggregated = aggregated
        self.filename_col = filename_col

    def processed_entries(self):
        return subset_df_processed(
            self.df,
            self.cache_path,
            category="features",
            status="complete",
            model=self.model,
            filename_col=self.filename_col,
        ).reset_index(drop=True)

    def _load_adata(self, wsi_path: str):
        zarr_path = os.path.join(self.zarr_dir, os.path.basename(wsi_path).replace(".mrxs", ".zarr"))
        wsi = open_wsi(wsi_path, zarr_path) if os.path.exists(zarr_path) else open_wsi(wsi_path)
        return wsi.tables[self.feature_key]

    def _get_slide_embedding(self, adata) -> np.ndarray:
        if "agg_slide" not in adata.varm:
            raise KeyError(f"'agg_slide' not found in {self.feature_key}.varm")
        emb = np.asarray(adata.varm["agg_slide"]).ravel().astype(np.float32)
        return emb

    def _get_tile_embeddings(self, adata, every_nth: int = 1) -> np.ndarray:
        X = adata.X[::every_nth] if every_nth > 1 else adata.X  # slice first: only these tiles are copied
        return np.asarray(X, dtype=np.float32)

    def build_embedding_table(self, mode: str = "aggregated", every_nth: int = 1):
        df_proc = self.processed_entries()

        embeddings = []
        labels = []
        slide_paths = []

        for _, row in tqdm(df_proc.iterrows(), total=len(df_proc), desc="Loading embeddings..."):
            wsi_path = row[self.filename_col]
            label = row[self.label_col]

            try:
                adata = self._load_adata(wsi_path)

                if mode == "aggregated":
                    emb = self._get_slide_embedding(adata)
                    embeddings.append(emb)
                    labels.append(label)
                    slide_paths.append(wsi_path)

                elif mode == "tile":
                    X = self._get_tile_embeddings(adata, every_nth=every_nth)
                    if len(X) == 0:
                        del adata
                        gc.collect()
                        continue

                    embeddings.append(X)
                    labels.extend([label] * len(X))
                    slide_paths.extend([wsi_path] * len(X))

                else:
                    raise ValueError("mode must be 'aggregated' or 'tile'")

                del adata
                gc.collect()

            except Exception as e:
                print(f"Skipping {os.path.basename(wsi_path)}: {type(e).__name__}: {e}")
                gc.collect()

        if not embeddings:
            raise ValueError("No embeddings could be loaded.")

        if mode == "aggregated":
            emb = np.vstack(embeddings).astype(np.float32)
        else:
            emb = np.concatenate(embeddings, axis=0).astype(np.float32)

        out = pd.DataFrame({
            "slide_path": slide_paths,
            self.label_col: labels,
        })

        del embeddings
        gc.collect()

        return emb, out

    def _standardize_features(self, emb: np.ndarray) -> np.ndarray:
        return StandardScaler().fit_transform(emb).astype(np.float32)

    def _encode_labels(self, labels: np.ndarray) -> np.ndarray:
        return LabelEncoder().fit_transform(labels)

    def _reduce_pca(self, emb: np.ndarray, n_components: int = 2):
        emb_scaled = self._standardize_features(emb)
        reduced = PCA(
            n_components=n_components,
            svd_solver="randomized",
            random_state=42
        ).fit_transform(emb_scaled)
        return reduced, emb_scaled

    def _reduce_tsne(self, emb: np.ndarray, n_components: int = 2, perplexity: int | None = None):
        emb_scaled = self._standardize_features(emb)

        if perplexity is None:
            perplexity = max(5, min(30, len(emb_scaled) // 3))

        # PCA to 50 dims first (standard for t-SNE): much less memory/time on many tiles
        n_pca = min(50, *emb_scaled.shape)
        emb_pca = PCA(n_components=n_pca, svd_solver="randomized", random_state=42).fit_transform(emb_scaled)

        reduced = TSNE(
            n_components=n_components,
            perplexity=perplexity,
            learning_rate="auto",
            init="pca",
            random_state=42,
        ).fit_transform(emb_pca)

        return reduced, emb_scaled

    def silhouette_score(self, emb: np.ndarray, labels: np.ndarray):
        emb_scaled = self._standardize_features(emb)
        labels_encoded = self._encode_labels(labels)

        if len(np.unique(labels_encoded)) > 1:
            sil = silhouette_score(emb_scaled, labels_encoded)  # exact; sklearn computes distances in chunks
        else:
            sil = np.nan

        return sil

    def plot_embeddings(self, method: str = "pca", mode: str = "aggregated", every_nth: int = 1,
                        shade_by_slide: bool = False):
        """shade_by_slide: one hue per label, a different shade of it per slide (legend shows labels only)."""
        emb, meta = self.build_embedding_table(mode=mode, every_nth=every_nth)
        labels = meta[self.label_col].to_numpy()
        print(f"{len(emb):,} points x {emb.shape[1]} features ({emb.nbytes / 1e9:.1f} GB)")

        sil = self.silhouette_score(emb, labels)

        if method == "pca":
            reduced, _ = self._reduce_pca(emb, n_components=2)
            xlab, ylab = "PC1", "PC2"
            title = f"PCA ({mode}, silhouette score: {sil:.3f})"

        elif method == "tsne":
            reduced, _ = self._reduce_tsne(emb, n_components=2)
            xlab, ylab = "Dim 1", "Dim 2"
            title = f"t-SNE ({mode}, silhouette score: {sil:.3f})"

        else:
            raise ValueError("method must be 'pca' or 'tsne'")

        unique_labels = pd.unique(labels)
        color_of = lambda i: PALETTE[i % len(PALETTE)]
        size = 1 if mode == "tile" else 10

        plt.figure(figsize=(89 * MM, 89 * MM))

        if shade_by_slide:
            slides = meta["slide_path"].to_numpy()
            for i, lbl in enumerate(unique_labels):
                lbl_slides = pd.unique(slides[labels == lbl])
                for slide, color in zip(lbl_slides, _shades(color_of(i), len(lbl_slides))):
                    idx = slides == slide
                    plt.scatter(reduced[idx, 0], reduced[idx, 1], s=size, alpha=0.8,
                                color=color, lw=0, rasterized=(mode == "tile"))
                plt.scatter([], [], s=12, color=color_of(i), label=f"{lbl} ({len(lbl_slides)} slides)")
            unique_labels = []

        for i, lbl in enumerate(unique_labels):
            idx = labels == lbl
            plt.scatter(
                reduced[idx, 0],
                reduced[idx, 1],
                s=size,
                alpha=0.8,
                lw=0,
                color=color_of(i),
                label=str(lbl),
                rasterized=(mode == "tile"),
            )

        plt.title(title)
        plt.xlabel(xlab)
        plt.ylabel(ylab)
        # Legend under the plot; no tight_layout, so the plot area keeps its size
        plt.legend(title=self.label_col, bbox_to_anchor=(0.5, -0.14), loc="upper center", frameon=False)
        plt.show()



    def tsne_selected_tiles(self, selected: pd.DataFrame, inference_cache: str):
        """t-SNE of the selected (LMD) tiles. Color = diagnose, filled = non-healthy-like (disease arm),
        open = healthy-like (healthy arm), size = attention percentile within the slide.

        selected: well assignment sheet(s) as one DataFrame (slide_path, tile_id, arm, diagnose).
        inference_cache: ABMILInference cache (.pkl), for the attention percentile within each slide
        """
        sel = selected.dropna(subset=["tile_id"]).copy()  # wells without a tile
        sel["tile_id"] = sel["tile_id"].astype(float).astype(int)
        with open(inference_cache, "rb") as f:
            cache = pickle.load(f)["slide_cache"]

        feats, rows = [], []
        for slide, s in tqdm(sel.groupby("slide_path", sort=False), desc="Loading tiles..."):
            adata = self._load_adata(slide)
            row_of = pd.Series(np.arange(len(adata.obs)), index=adata.obs["tile_id"].astype(int).to_numpy())
            feats.append(np.asarray(adata.X[row_of[s["tile_id"]].to_numpy()], dtype=np.float32))
            tt = cache[slide]["tile_table"]
            pct = pd.Series(tt["attention"].rank(pct=True).to_numpy(), index=tt["tile_id"].astype(int).to_numpy())
            rows.append(pd.DataFrame({"slide": slide, "label": s["diagnose"].to_numpy(), "arm": s["arm"].to_numpy(),
                                      "attention_pct": pct[s["tile_id"]].to_numpy()}))

        emb, info = np.concatenate(feats), pd.concat(rows, ignore_index=True)
        print(f"{len(emb):,} selected tiles ({info['arm'].value_counts().to_dict()}) from {info['slide'].nunique()} slides")

        xy, _ = self._reduce_tsne(emb, n_components=2)

        size = lambda pct: 2 + 22 * pct ** 2  # area grows with attention percentile
        unique_labels = pd.unique(info["label"])
        plt.figure(figsize=(89 * MM, 89 * MM))
        for i, lbl in enumerate(unique_labels):
            c = PALETTE[i % len(PALETTE)]
            for arm, filled in [("healthy", False), ("disease", True)]:
                m = ((info["label"] == lbl) & (info["arm"] == arm)).to_numpy()
                plt.scatter(xy[m, 0], xy[m, 1], s=size(info.loc[m, "attention_pct"].to_numpy()),
                            facecolors=c if filled else "none", edgecolors=c, lw=0.6, alpha=0.85, zorder=2)

        # One legend with bold headings: diagnosis (color), tile (filled/open), attention (size)
        h = lambda **kw: plt.scatter([], [], **kw)
        bold = lambda t: r"$\bf{" + t.replace(" ", r"\ ") + "}$"
        blank = h(s=0, color="none")
        n_slides = info.groupby("label")["slide"].nunique()
        handles = [blank] + [h(s=12, color=PALETTE[i % len(PALETTE)], lw=0) for i in range(len(unique_labels))]
        names = [bold(self.label_col)] + [f"{l} ({n_slides[l]} slides)" for l in unique_labels]
        handles += [blank, h(s=12, color="#52514e", lw=0), h(s=12, facecolors="none", edgecolors="#52514e", lw=0.6)]
        names += [bold("Tiles"), "Disease arm", "Healthy arm"]
        handles += [blank] + [h(s=size(q), color="#52514e", lw=0) for q in (0.25, 0.5, 0.75, 1.0)]
        names += [bold("Attention (percentile in slide)"), "25th", "50th", "75th", "100th"]
        plt.legend(handles, names, bbox_to_anchor=(0.5, -0.14), loc="upper center", frameon=False)

        sil = self.silhouette_score(emb, info["label"].to_numpy())
        plt.title(f"t-SNE (selected tiles, silhouette score: {sil:.3f})")
        plt.xlabel("Dim 1")
        plt.ylabel("Dim 2")
        plt.show()
        return info.assign(x=xy[:, 0], y=xy[:, 1])

    def _reduce_umap(self, emb: np.ndarray, n_components: int = 2):
        import umap  # package umap-learn, only needed here
        emb_scaled = self._standardize_features(emb)
        n_pca = min(50, *emb_scaled.shape)  # same PCA first as for t-SNE
        emb_pca = PCA(n_components=n_pca, svd_solver="randomized", random_state=42).fit_transform(emb_scaled)
        return umap.UMAP(n_components=n_components, random_state=42).fit_transform(emb_pca), emb_scaled

    def plot_tiles_by_artifact(self, version: str, method: str = "tsne", max_tiles: int = 100_000,
                               min_pct: float = 10):
        """PCA, t-SNE or UMAP of tile features colored by artifact. Tiles without artifact are grey.

        method: "pca", "tsne" or "umap" (needs the umap-learn package).
        version: artifact segmentation to use, "default" (7x) or "10x".
        min_pct: minimum artifact coverage (%) of a tile, see label_tiles_by_artifact.
        max_tiles: number of tiles to use, shared equally between the slides (limits memory use).
                   Slides with more tiles than their share get a random sample.
        Slides without artifact segmentation and tiles that were not checked for artifacts are left out.
        """
        if method not in ("pca", "tsne", "umap"):
            raise ValueError("method must be 'pca', 'tsne' or 'umap'")
        if method == "umap":
            import umap  # fails here, before loading the slides, if umap-learn is not installed
        cache = _load_cache(self.cache_path)
        paths = self.processed_entries()[self.filename_col]
        per_slide = max(1, max_tiles // max(1, len(paths)))
        rng = np.random.default_rng(42)
        feats, rows = [], []
        for path in tqdm(paths, desc="Loading tiles..."):
            slide_name = os.path.basename(path)
            entry = cache.get(slide_name, {}).get("artifact", {}).get(version, {})
            status = entry.get("status", "not processed")
            try:
                if status == "complete":
                    artifact_key, tile_key = entry["artifact_key"], entry["tile_key"]
                elif status.endswith("No artifacts detected"):  # keys are not cached for these slides
                    artifact_key, tile_key = None, f"tiles_px512_mpp{'1.0' if version == '10x' else '1.5'}_overlap0"
                else:
                    raise RuntimeError(f"artifact segmentation: {status}")

                wsi = open_wsi(path, os.path.join(self.zarr_dir, slide_name.replace(".mrxs", ".zarr")))
                adata = wsi.tables[self.feature_key]
                idx = np.arange(adata.n_obs)
                if len(idx) > per_slide:
                    idx = np.sort(rng.choice(idx, per_slide, replace=False))
                tile_ids = adata.obs["tile_id"].astype(int).to_numpy()[idx]
                tiles = wsi.shapes[self.feature_key.replace(f"features_{self.model}", "tiles_224")]
                tiles = tiles.set_index(tiles["tile_id"].astype(int)).loc[tile_ids]  # same order as the features

                labels = label_tiles_by_artifact(wsi, tiles, artifact_key, tile_key, min_pct)
                keep = labels != "Not checked"
                feats.append(np.asarray(adata.X[idx[keep]], dtype=np.float32))  # only these tiles are kept in memory
                rows.append(pd.DataFrame({"slide_path": path, "tile_id": tile_ids, "artifact": labels}))
                del wsi, adata, tiles
                gc.collect()
            except Exception as e:
                print(f"Skipping {slide_name}: {type(e).__name__}: {e}")

        if not feats:
            raise ValueError("No tiles could be loaded.")
        info = pd.concat(rows, ignore_index=True).replace({"artifact": SAME_ARTIFACT})
        print(f"{info['slide_path'].nunique()} slides\n{info['artifact'].value_counts().to_string()}")
        info = info[info["artifact"] != "Not checked"].reset_index(drop=True)

        colors = info["artifact"].map(ARTIFACT_COLORS)
        has_artifact = (info["artifact"] != "No artifact").to_numpy()
        if colors[has_artifact].isna().any():
            raise ValueError(f"Add a color for: {set(info['artifact'][has_artifact]) - set(ARTIFACT_COLORS)}")

        emb = np.concatenate(feats)
        del feats
        print(f"{len(emb):,} tiles x {emb.shape[1]} features ({emb.nbytes / 1e9:.1f} GB)")
        if method == "pca":
            xy, _ = self._reduce_pca(emb, n_components=2)
            title, xlab, ylab = "PCA (tiles)", "PC1", "PC2"
        elif method == "tsne":
            xy, _ = self._reduce_tsne(emb, n_components=2)
            title, xlab, ylab = "t-SNE (tiles)", "Dim 1", "Dim 2"
        else:
            xy, _ = self._reduce_umap(emb, n_components=2)
            title, xlab, ylab = "UMAP (tiles)", "UMAP 1", "UMAP 2"

        m = rng.permutation(np.flatnonzero(has_artifact))  # random order, so no class is always on top
        plt.figure(figsize=(89 * MM, 89 * MM))
        plt.scatter(xy[~has_artifact, 0], xy[~has_artifact, 1], s=1, lw=0, color="#d9d8d4", alpha=0.8, rasterized=True)
        plt.scatter(xy[m, 0], xy[m, 1], s=2, lw=0, color=colors.iloc[m].tolist(), alpha=0.8, rasterized=True)

        n_tiles = info["artifact"].value_counts()
        for name, color in [*ARTIFACT_COLORS.items(), ("No artifact", "#d9d8d4")]:
            plt.scatter([], [], s=12, lw=0, color=color, label=f"{name} (n={n_tiles.get(name, 0):,})")
        plt.title(title)
        plt.xlabel(xlab)
        plt.ylabel(ylab)
        plt.legend(bbox_to_anchor=(0.5, -0.14), loc="upper center", ncol=2, frameon=False)
        plt.show()
        return info.assign(x=xy[:, 0], y=xy[:, 1])

def _shades(base, n, darker=0.15, lighter=0.5):
    """n shades of one color: from a bit darker (mixed with black) to lighter (mixed with white).
    Only a little black, so e.g. orange does not turn brown."""
    rgb = np.array(mcolors.to_rgb(base))
    if n == 1:
        return [rgb]
    return [rgb * (1 + f) if f < 0 else rgb + (1 - rgb) * f for f in np.linspace(-darker, lighter, n)]
