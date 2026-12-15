"""Label volumes for the lobar viewer, using the clinical report mapping."""

import gzip
import json
from functools import lru_cache
from pathlib import Path

import nibabel as nib
import numpy as np

from scripts.atlas_resample import labels_on_grid, same_grid

OUTSIDE_ATLAS_INDEX = 7


def load_lobe_mapping(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    indices = {key: i for i, key in enumerate(data["lobes"], 1)}
    if OUTSIDE_ATLAS_INDEX in indices.values():
        raise ValueError("Lobe mapping uses the reserved outside-atlas index")
    return {
        "order": list(indices),
        "region_to_lobe": {
            int(region): indices[entry["lobe"]]
            for region, entry in data["regions"].items()
        },
        "palette": [
            {"index": indices[key], "key": key, "name_ru": entry["name_ru"],
             "color": entry["color"]}
            for key, entry in data["lobes"].items()
        ],
    }


def collapse_to_lobes(atlas: np.ndarray, region_to_lobe: dict) -> np.ndarray:
    labels = np.zeros(atlas.shape, dtype=np.uint8)
    for region, lobe in region_to_lobe.items():
        labels[atlas == region] = lobe
    return labels


def outline(labels: np.ndarray) -> np.ndarray:
    """Keep both sides of face-adjacent boundaries; outside the grid is background."""
    boundary = np.zeros(labels.shape, dtype=bool)
    for axis in range(3):
        values = np.moveaxis(labels, axis, 0)
        edges = np.moveaxis(boundary, axis, 0)
        different = values[:-1] != values[1:]
        edges[:-1] |= different
        edges[1:] |= different
        edges[0] = edges[-1] = True
    return np.where(boundary, labels, 0)


def atlas_on_grid(atlas_path: Path, mapping_path: Path, reference, style: str) -> np.ndarray:
    return _atlas_on_grid(
        atlas_path, atlas_path.stat().st_mtime_ns,
        mapping_path, mapping_path.stat().st_mtime_ns,
        reference.shape[:3], tuple(reference.affine.ravel()), style,
    )


@lru_cache(maxsize=8)
def _atlas_on_grid(atlas_path, _atlas_mtime, mapping_path, _mapping_mtime,
                   shape, affine_values, style):
    if style == "outline":
        labels = outline(_atlas_on_grid(
            atlas_path, _atlas_mtime, mapping_path, _mapping_mtime,
            shape, affine_values, "fill",
        ))
    else:
        image = nib.load(atlas_path)
        regions = np.asarray(image.dataobj)
        affine = np.reshape(affine_values, (4, 4))
        if not same_grid(regions.shape, image.affine, shape, affine):
            regions = labels_on_grid(regions, image.affine, shape, affine)
        labels = collapse_to_lobes(regions, load_lobe_mapping(mapping_path)["region_to_lobe"])
    labels.setflags(write=False)
    return labels


def legacy_report_grid_is_compatible(atlas_path: Path, mask_path: Path) -> bool:
    """Old reports resampled only on shape changes, not on equal-shape shifts."""
    atlas, mask = nib.load(atlas_path), nib.load(mask_path)
    return atlas.shape != mask.shape or same_grid(atlas.shape, atlas.affine, mask.shape, mask.affine)


def nifti_bytes(labels: np.ndarray, affine: np.ndarray) -> bytes:
    return gzip.compress(nib.Nifti1Image(labels, affine).to_bytes(), compresslevel=3, mtime=0)
