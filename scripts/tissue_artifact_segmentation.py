from wsidata import open_wsi
import pandas as pd
import lazyslide as zs
import os
from tqdm import tqdm
from datetime import datetime
import pickle
import shutil
from collections import Counter
import torch
from huggingface_hub import hf_hub_download
from shapely import union_all
from lazyslide_models.segmentation import GrandQCArtifact


class GrandQCArtifactJit(GrandQCArtifact):
    """GrandQC artifact model using the older TorchScript weights, loaded offline."""

    def __init__(self, variant="7x"):
        weights = {
            "5x": "GrandQC_MPP2_jit.pt",
            "7x": "GrandQC_MPP15_jit.pt",
            "10x": "GrandQC_MPP1_jit.pt",
        }
        path = hf_hub_download(
            "RendeiroLab/LazySlide-models",
            f"GrandQC/{weights[variant]}",
            local_files_only=True,
        )
        self.model = torch.jit.load(path, map_location="cpu")
        self.model.eval()

# --------------------
# Cache handling
# --------------------

def _load_cache(cache_file):
    """Load segmentation cache from pickle file. Returns empty dict if file doesn't exist."""
    if os.path.exists(cache_file):
        with open(cache_file, "rb") as f:
            return pickle.load(f)
    return {}

def _save_cache(data, cache_file):
    """Atomically save segmentation cache to pickle file using temp file."""
    tmp_file = cache_file + ".tmp"
    with open(tmp_file, "wb") as f:
        pickle.dump(data, f)
    os.replace(tmp_file, cache_file)

def _get_processed_entries(cache):
    """Extract all processed (slide, category, model) entries from cache.
    
    Returns:
        dict: {(slide_name, category, model): entry_data}
    """
    processed = {}
    for slide_name, categories in cache.items():
        if not isinstance(categories, dict):
            continue
        for category, models in categories.items():
            if not isinstance(models, dict):
                continue
            for model, data in models.items():
                if isinstance(data, dict):
                    processed[(slide_name, category, model)] = data
    return processed

def print_cache_summary(cache_file):
    """Print summary of processed slides."""
    cache = _load_cache(cache_file)
    entries = _get_processed_entries(cache)

    total = 0
    by_category = Counter()
    by_cat_model = Counter()
    by_cat_model_status = Counter()

    for (_, category, model), data in entries.items():
        total += 1
        status = str(data.get("status", "unknown"))

        by_category[category] += 1
        by_cat_model[(category, model)] += 1
        by_cat_model_status[(category, model, status)] += 1

    print(f"Total entries: {total}\n")

    print("\nProcessed WSIs:")
    for (cat, model, status), cnt in sorted(by_cat_model_status.items()):
        print(f"{cat} / {model} / {status}: {cnt}")

def _store_processed_entry(cache, slide_name, category, model, data):
    """Store a processed entry using the slide -> category -> model layout."""
    cache.setdefault(slide_name, {}).setdefault(category, {})[model] = data

def _should_force(force_rerun, path):
    """Return True if this slide must be rerun regardless of cache.

    force_rerun: bool (all slides) or an iterable of slide paths / file names.
    """
    if isinstance(force_rerun, bool):
        return force_rerun
    names = {os.path.basename(p) for p in force_rerun}
    return os.path.basename(path) in names

def _drop_wsi_elements(wsi, keys, zarr_path):
    """Remove shapes/tables from the WSI in memory and from its zarr store, so they get recomputed."""
    for key in keys:
        for store in (wsi.shapes, wsi.tables):
            if key not in store:
                continue
            if os.path.exists(zarr_path):
                try:
                    wsi.delete_element_from_disk(key)
                except Exception as e:
                    print(f"Could not delete {key} from {zarr_path}: {e}")
            del store[key]
            print(f"Dropped existing {key} for rerun")

def _remove_zarr_path(zarr_path):
    """Safely remove Zarr directory or file."""
    if os.path.isdir(zarr_path):
        shutil.rmtree(zarr_path)
    elif os.path.exists(zarr_path):
        os.remove(zarr_path)

def validate_zarr_caches(wsi_paths, zarr_dir):
    """Validate and recover Zarr caches for all WSI paths. Removes corrupted caches."""
    for path in wsi_paths:
        zarr_path = os.path.join(zarr_dir, os.path.basename(path).replace(".mrxs", ".zarr"))
        if not os.path.exists(zarr_path):
            continue
        try:
            open_wsi(path, zarr_path)
            print(f"Opened WSI with zarr cache: {zarr_path}")
            continue
        except Exception as e:
            print(f"Existing zarr at {zarr_path} failed to open: {e}; removing it.")
            _remove_zarr_path(zarr_path)
            continue

def is_empty_array(arr) -> bool:
    """Check if array/geometry collection is empty. Handles None, empty geometries, and zero arrays."""
    if arr is None:
        return True
    if hasattr(arr, "is_empty"):
        return arr.is_empty.all()
    try:
        return arr.sum() == 0
    except Exception:
        return len(arr) == 0

def get_failed_slides(cache_file, slide_paths=None, categories=("tissue", "features")) -> pd.DataFrame:
    """
    List slides from slide_paths whose tissue detection or feature extraction failed.

    cache_file:  one cache path.
    slide_paths: optional list of slide paths or file names; only these slides are
                 returned (matched by file name, so directories don't need to agree).
    categories:  which steps to include ("tissue", "artifact", "features").
    """
    names = {os.path.basename(p): p for p in slide_paths}
    entries = _get_processed_entries(_load_cache(cache_file))

    rows = [
        {"slide_path": names[slide], "step": category, "model": model,
         "error": str(data.get("status"))[len("error:"):].strip()}
        for (slide, category, model), data in entries.items()
        if slide in names
        and category in ("tissue", "features")
        and str(data.get("status", "")).startswith("error:")
    ]
    return pd.DataFrame(rows, columns=["slide_path", "step", "model", "error"])


# --------------------
# Tissue Segmentation
# --------------------
 
class SegmentTissue:
    """
    Segment tissue regions from WSI.

    Supports multiple tissue segmentation methods:
    - 'default': Basic morphological finding
    - 'grandqc': Deep learning-based segmentation
    - 'threshold': Threshold-based with HSV conversion (threshold=5)
    """
    VALID_VERSIONS = ["default", "grandqc", "threshold", "entropy"]
    
    def __init__(self, wsi_path, zarr_dir, version="default", overwrite=False):
        if version not in self.VALID_VERSIONS:
            raise ValueError(f"version must be one of {self.VALID_VERSIONS}")
        
        self.wsi_path = wsi_path
        self.zarr_path = os.path.join(zarr_dir, os.path.basename(wsi_path).replace(".mrxs", ".zarr"))
        os.makedirs(zarr_dir, exist_ok=True)
        self.wsi = open_wsi(wsi_path, self.zarr_path, attach_images = True) if os.path.exists(self.zarr_path) else open_wsi(wsi_path, attach_images = True)
        self.version = version
        self.tissue_key = f"tissue_{version}"
        self.elapsed_time = None
        if overwrite:
            _drop_wsi_elements(self.wsi, [self.tissue_key], self.zarr_path)
        self.process_slide()

    def process_slide(self):
        """Main processing pipeline: segment tissue and validate."""
        self._segment_tissue()
        tissue = self.wsi.get(self.tissue_key)
        if is_empty_array(tissue):
            raise RuntimeError("No tissue detected")
        print(f"Tissue processing complete for {self.wsi.path}")

    def _segment_tissue(self):
        """Apply tissue segmentation using configured method."""
        if self.tissue_key in self.wsi.shapes:
            print(f"Tissue already segmented: {self.tissue_key}")
            return
        
        start = datetime.now()
        try:
            if self.version == "default":
                zs.pp.find_tissues(self.wsi, key_added=self.tissue_key)
            elif self.version == "grandqc":
                zs.seg._tissue.tissue(self.wsi, model='grandqc', key_added=self.tissue_key, device="cpu")
            elif self.version == "threshold":
                zs.pp.find_tissues(self.wsi, threshold=5, to_hsv=True, filter_artifacts=False, key_added=self.tissue_key)
            elif self.version == "entropy":
                zs.pp.find_tissues(self.wsi, method="entropy", level=-5, key_added=self.tissue_key)
            self.elapsed_time = datetime.now() - start
            self.wsi.write(self.zarr_path)
        except Exception as e:
            raise RuntimeError(f"Error during {self.version} tissue segmentation: {e}")

    def get_full_tissue_area(self):
        """Get total tissue area in pixels."""
        return self.wsi.shapes[self.tissue_key].area.sum()

# --------------------
# Artifact Segmentation
# --------------------

class SegmentArtifacts:
    """ Detect and classify artifacts (air bubbles, out of focus, etc.) in tissue tiles.
        
    Supports two detection variants:
    - 'default': Standard artifact detection (512px tiles, 1.5 mpp, 10% overlap)
    - '10x': Alternative for 10x magnification (512px tiles, 1.0 mpp, 10% overlap)
    """
    VALID_VERSIONS = ["default", "10x"]
    
    def __init__(self, wsi_path: str, zarr_dir: str, version="default", overwrite=False):
        if version not in self.VALID_VERSIONS:
            raise ValueError(f"version must be one of {self.VALID_VERSIONS}")
        
        self.wsi_path = wsi_path
        self.zarr_path = os.path.join(zarr_dir, os.path.basename(wsi_path).replace(".mrxs", ".zarr"))
        self.wsi = open_wsi(wsi_path, self.zarr_path) if os.path.exists(self.zarr_path) else open_wsi(wsi_path)
        os.makedirs(zarr_dir, exist_ok=True)
        
        self.version = version
        self.tile_key = "tiles_px512_mpp1.5_overlap0" if version == "default" else "tiles_px512_mpp1.0_overlap0"
        self.artifact_key = "artifacts_grandqc" if version == "default" else "artifacts_grandqc_10x"
        self.tissue_key = None
        self.elapsed_time = None
        if overwrite:
            # Tiles are dropped too, since they depend on the (possibly re-segmented) tissue
            _drop_wsi_elements(self.wsi, [self.tile_key, self.artifact_key], self.zarr_path)
        self.process_slide()

    def _find_tissue_key(self):
        """Locate available tissue segmentation key."""
        tissue_candidates = [key for key in ['tissue_default', 'tissue_grandqc', 'tissue_threshold'] if key in self.wsi.shapes]
        if not tissue_candidates:
            raise KeyError("No tissue key found. ")
        return tissue_candidates

    def _tile_tissue(self, tile_px=512, mpp=1.5, overlap=0):
        """ Generate tiles from tissue regions. 
        Default: tile_px=512, mpp=1.5, overlap=0 for GrandQC 7x.
        """
        if self.tile_key not in self.wsi.shapes:
            zs.pp.tile_tissues(self.wsi, tile_px=tile_px, mpp=mpp, overlap=overlap, 
                              key_added=self.tile_key, tissue_key=self.tissue_key)
            self.wsi.write(self.zarr_path)

    def process_slide(self):
        """Main pipeline: validate tissue, generate tiles, detect artifacts."""
        try:
            tissue_keys = self._find_tissue_key()
            for key in tissue_keys:
                tissue = self.wsi.get(key)
                if not is_empty_array(tissue):
                    self.tissue_key = key
                    break
            
            if self.tile_key not in self.wsi.shapes:
                if self.version == "10x":
                    self._tile_tissue(tile_px=512, mpp=1.0, overlap=0)
                else:
                    self._tile_tissue(tile_px=512, mpp=1.5, overlap=0)
            
            self._segment_artifacts()
            artifacts = self.wsi.get(self.artifact_key)
            if is_empty_array(artifacts):
                raise RuntimeError("No artifacts detected")
            print(f"Artifact processing complete for {self.wsi.path}")
        except Exception as e:
            raise RuntimeError(f"Error processing slide: {e}")

    def _segment_artifacts(self):
        """Run artifact detection model."""
        try:
            if self.artifact_key not in self.wsi.shapes:
                start = datetime.now()
                if self.version == "default":
                    zs.seg._artifact.artifact(self.wsi, tile_key=self.tile_key, key_added=self.artifact_key,
                                                  model=GrandQCArtifactJit("7x"))
                else:
                    zs.seg._artifact.artifact(self.wsi, tile_key=self.tile_key, variant="10x", key_added=self.artifact_key,
                                                  model=GrandQCArtifactJit("10x"))
                self.elapsed_time = datetime.now() - start
                self.wsi.write(self.zarr_path)
        except Exception as e:
            raise RuntimeError(f"Error during artifact segmentation: {e}")
        
    def get_artifacts(self):
        """Get artifact geometries."""
        return self.wsi.shapes[self.artifact_key]

    def get_full_tissue_area(self):
        """Get total tissue area in pixels."""
        return self.wsi.shapes[self.tissue_key].area.sum()

    def get_artifact_dataframe(self):
        """Get artifact statistics grouped by class."""
        artifacts = self.get_artifacts()
        artifact_df = artifacts.groupby(["class"], as_index=True).agg(
            area=("geometry", lambda x: x.area.sum()),
            count=("geometry", "size")
        )
        full_area = self.get_full_tissue_area()
        artifact_df["percentage"] = (artifact_df["area"] / full_area) * 100
        return artifact_df

    def get_artifact_percentage(self):
        """Get total artifact coverage as percentage of tissue."""
        artifact_df = self.get_artifact_dataframe()
        artifact_sum = artifact_df["area"].sum()
        total_area = self.get_full_tissue_area()
        return (artifact_sum / total_area) * 100
    
    def view_artifacts(self):
        """Visualize artifacts overlaid on tissue."""
        viewer = zs.pl.WSIViewer(self.wsi)
        viewer.add_image('thumbnail')
        viewer.add_polygons(self.artifact_key, color_by='class', alpha=0.5)
        viewer.add_contours(self.tissue_key)
        viewer.show()

def get_clipped_artifact_percentages(wsi, artifact_key, tile_key, tissue_key=None):
    """
    Artifact coverage as percentage of tissue, counting only artifact area inside the tissue.

    Only reads from wsi (nothing is tiled, segmented or saved), so it can be used on existing zarrs.

    artifact_key: artifact polygons, e.g. "artifacts_grandqc".
    tile_key:     tiles the artifacts were segmented from. Used to look up the tissue mask.
                  Must be the key from the original run (e.g. "tiles_px512_mpp1.5_overlap0.1").
    tissue_key:   only needed if no tissue mask was recorded for the tiles.

    Returns:
        (DataFrame with area and percentage per class, total percentage, tissue key used)
        Overlap between classes is counted once in the total, so the classes can sum to more.
    """
    spec = wsi.tile_spec(tile_key)
    recorded_key = spec.tissue_name if spec is not None else None
    if recorded_key and tissue_key and recorded_key != tissue_key:
        raise ValueError(f"{tile_key} was made from {recorded_key}, not {tissue_key}")
    tissue_key = recorded_key or tissue_key
    if tissue_key is None:
        raise ValueError(f"No tissue mask recorded for {tile_key}, specify tissue_key")

    tissue = wsi.shapes[tissue_key].geometry.make_valid().union_all()
    if tissue.area == 0:
        raise ValueError(f"{tissue_key} has no area")

    artifacts = wsi.shapes[artifact_key]
    clipped = {
        name: group.geometry.make_valid().union_all().intersection(tissue)
        for name, group in artifacts.groupby("class")
    }
    df = pd.DataFrame({"area": {name: geom.area for name, geom in clipped.items()}}, dtype=float)
    df.index.name = "class"
    df["percentage"] = df["area"] / tissue.area * 100

    total_area = union_all(list(clipped.values())).area
    return df, total_area / tissue.area * 100, tissue_key

# --------------------
# Batch processing
# --------------------

class SegmentMany:
    """ Batch processing of tissue and artifact segmentation for multiple WSI with checkpointing. """
    
    def __init__(self, wsi_paths, cache_path, zarr_dir, segmentation_type, version="default", retry_on_previos_errors=False, force_rerun=False):
        """
        retry_on_previos_errors: rerun slides whose cached status is an error.
        force_rerun: rerun regardless of cache status and overwrite existing zarr results.
                     True for all slides, or an iterable of slide paths / file names.
                     The cache entry is replaced with the new result (complete or error).
        """
        if segmentation_type not in ["tissue", "artifact"]:
            raise ValueError("segmentation_type must be 'tissue' or 'artifact'")
        
        self.wsi_paths = wsi_paths
        self.cache_path = cache_path
        self.zarr_dir = zarr_dir
        self.segmentation_type = segmentation_type
        self.version = version
        self.retry_on_previos_errors = retry_on_previos_errors
        self.force_rerun = force_rerun
        self.version_key = f"{segmentation_type}_{version}"
        self.cache = _load_cache(cache_path)
        self.processed = _get_processed_entries(self.cache)
        self.run_segmentation()

    def run_segmentation(self):
        """Process all slides with progress tracking."""
        for path in tqdm(self.wsi_paths, desc=f"{self.segmentation_type} segmentation"):
            slide_name = os.path.basename(path)
            cache_key = (slide_name, self.segmentation_type, self.version)
            force = _should_force(self.force_rerun, path)

            if force:
                if cache_key in self.processed:
                    print(f"Force rerun of {slide_name} — ignoring cached status: {self.processed[cache_key].get('status')}")
            elif cache_key in self.processed and self.processed[cache_key].get("status") == "complete":
                print(f"Skipping {slide_name} — already processed")
                continue

            elif (
                cache_key in self.processed
                and str(self.processed[cache_key].get("status", "")).startswith("error:")
                and not self.retry_on_previos_errors
            ):
                print(
                    f"Skipping {slide_name} — previously failed: {self.processed[cache_key].get('status')}. "
                    f"Enable retry with retry_on_previos_errors=True."
                )
                continue

            try:
                if self.segmentation_type == "tissue":
                    wsiobj = SegmentTissue(path, self.zarr_dir, version=self.version, overwrite=force)
                    slide_data = {
                        "slide": slide_name,
                        "wsi_path": path,
                        "category": self.segmentation_type,
                        "model": self.version,
                        "size": wsiobj.get_full_tissue_area(),
                        "elapsed_time": wsiobj.elapsed_time,
                        "tissue_key": wsiobj.tissue_key,
                        "status": "complete"
                    }
                elif self.segmentation_type == "artifact":
                    wsiobj = SegmentArtifacts(path, self.zarr_dir, version=self.version, overwrite=force)
                    slide_data = {
                        "slide": slide_name,
                        "wsi_path": path,
                        "category": self.segmentation_type,
                        "model": self.version,
                        "pct": wsiobj.get_artifact_percentage(),
                        "df": wsiobj.get_artifact_dataframe(),
                        "elapsed_time": wsiobj.elapsed_time,
                        "tissue_key": wsiobj.tissue_key,
                        "tile_key": wsiobj.tile_key,
                        "artifact_key": wsiobj.artifact_key,
                        "status": "complete"
                    }

                _store_processed_entry(self.cache, slide_name, self.segmentation_type, self.version, slide_data)
                _save_cache(self.cache, self.cache_path)
                del wsiobj

            except Exception as e:
                print(f"Error processing {slide_name}: {e}")
                slide_data = {
                    "slide": slide_name,
                    "wsi_path": path,
                    "category": self.segmentation_type,
                    "model": self.version,
                    "status": f"error: {str(e)}",
                }
                _store_processed_entry(self.cache, slide_name, self.segmentation_type, self.version, slide_data)
                _save_cache(self.cache, self.cache_path)


if __name__ == "__main__":
    slide_paths = [
        "path/to/wsi1.mrxs",
        "path/to/wsi2.mrxs"
    ]
    zarr_dir = "path/to/zarr/directory"
    cache_file = "path/to/cache.pkl"

    # Tissue segmentation
    SegmentMany(slide_paths, cache_file, zarr_dir, segmentation_type="tissue", version="threshold")
    
    # Artifact segmentation
    SegmentMany(slide_paths, cache_file, zarr_dir, segmentation_type="artifact", version="10x")