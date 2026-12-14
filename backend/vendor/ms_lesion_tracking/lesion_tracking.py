"""
Extract connected components from longitudinal lesion masks and track lesions.

This script does two things:
1. For every patient and timepoint, it converts a binary lesion mask into a
   connected-component label map and saves it as a NIfTI file.
2. It matches components between consecutive timepoints and saves lesion
   trajectories to CSV files.

Expected default input layout:

    DATA_ROOT/
        P1/
            T1/  ... mask file ...
            T2/  ... mask file ...
            T3/  ... mask file ...
        P2/
            T1/  ... mask file ...
            T2/  ... mask file ...

The script searches recursively inside each timepoint folder for files whose
name contains "mask", "MASK", "label", "LABEL", "seg", or "SEG".

Example:

    python ms_lesion/lesion_tracking.py \
        --data-root /path/to/train \
        --output-dir /path/to/output
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


MASK_PATTERNS = (
    "*mask*.nii",
    "*mask*.nii.gz",
    "*MASK*.nii",
    "*MASK*.nii.gz",
    "*label*.nii",
    "*label*.nii.gz",
    "*LABEL*.nii",
    "*LABEL*.nii.gz",
    "*seg*.nii",
    "*seg*.nii.gz",
    "*SEG*.nii",
    "*SEG*.nii.gz",
)


@dataclass(frozen=True)
class TimepointMask:
    """Container for one patient's mask at one timepoint."""

    patient_id: str
    timepoint: str
    mask_path: Path


@dataclass(frozen=True)
class MatchConfig:
    """Thresholds used for lesion matching and change classification."""

    connectivity: int = 26
    centroid_threshold_mm: float = 3.0
    surface_threshold_mm: float = 2.0
    centroid_warning_mm: float = 5.0
    surface_warning_mm: float = 3.0
    volume_change_warning_ratio: float = 3.0
    relative_change_threshold: float = 0.25
    absolute_change_threshold_mm3: float = 3.0


def natural_sort_key(value: str) -> list[Any]:
    """Sort strings naturally, e.g. T2 before T10."""
    parts = re.split(r"(\d+)", value)
    return [int(part) if part.isdigit() else part.lower() for part in parts]


def find_mask_file(timepoint_dir: Path, mask_name: str | None = None) -> Path:
    """Find one mask file inside a timepoint directory."""
    if mask_name is not None:
        matches = sorted(timepoint_dir.rglob(mask_name))
    else:
        matches = []
        for pattern in MASK_PATTERNS:
            matches.extend(timepoint_dir.rglob(pattern))
        matches = sorted(set(matches))

    if not matches:
        raise FileNotFoundError(f"No mask found in {timepoint_dir}")

    if len(matches) > 1:
        names = "\n".join(str(path) for path in matches[:10])
        raise RuntimeError(
            "More than one candidate mask was found in "
            f"{timepoint_dir}:\n{names}\n"
            "Use --mask-name to make selection explicit."
        )

    return matches[0]


def discover_dataset(
    data_root: Path,
    mask_name: str | None = None,
) -> dict[str, list[TimepointMask]]:
    """Discover patient/timepoint masks from a directory tree."""
    patients: dict[str, list[TimepointMask]] = {}

    for patient_dir in sorted(data_root.iterdir(), key=lambda x: x.name):
        if not patient_dir.is_dir():
            continue

        timepoints = []
        timepoint_dirs = [p for p in patient_dir.iterdir() if p.is_dir()]
        timepoint_dirs = sorted(timepoint_dirs, key=lambda x: natural_sort_key(x.name))

        for timepoint_dir in timepoint_dirs:
            try:
                mask_path = find_mask_file(timepoint_dir, mask_name)
            except FileNotFoundError:
                continue

            timepoints.append(
                TimepointMask(
                    patient_id=patient_dir.name,
                    timepoint=timepoint_dir.name,
                    mask_path=mask_path,
                )
            )

        if timepoints:
            patients[patient_dir.name] = timepoints

    return patients


def get_connectivity_structure(connectivity: int = 26) -> np.ndarray:
    """Return a 3D connectivity structure for scipy.ndimage.label."""
    if connectivity == 6:
        return ndimage.generate_binary_structure(3, 1)
    if connectivity == 18:
        return ndimage.generate_binary_structure(3, 2)
    if connectivity == 26:
        return np.ones((3, 3, 3), dtype=np.uint8)
    raise ValueError("connectivity must be 6, 18, or 26.")


def extract_connected_components(
    binary_label: np.ndarray,
    connectivity: int = 26,
) -> tuple[np.ndarray, int]:
    """Extract connected components from a binary 3D lesion mask."""
    structure = get_connectivity_structure(connectivity)
    component_map, num_components = ndimage.label(
        binary_label > 0,
        structure=structure,
    )
    return component_map.astype(np.int32), int(num_components)


def save_component_map(
    component_map: np.ndarray,
    reference_img: nib.Nifti1Image,
    output_path: Path,
) -> None:
    """Save an integer connected-component map as a NIfTI file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    header = reference_img.header.copy()
    header.set_data_dtype(np.int32)

    output_img = nib.Nifti1Image(
        component_map.astype(np.int32),
        affine=reference_img.affine,
        header=header,
    )
    nib.save(output_img, str(output_path))


def get_component_ids(component_map: np.ndarray) -> list[int]:
    """Get non-background component IDs from a component map."""
    ids = np.unique(component_map)
    ids = ids[ids != 0]
    return [int(component_id) for component_id in ids]


def get_component_mask(
    component_map: np.ndarray,
    component_id: int,
) -> np.ndarray:
    """Return a binary mask for one connected component."""
    return component_map == int(component_id)


def get_component_properties(
    component_map: np.ndarray,
    spacing: tuple[float, float, float],
) -> pd.DataFrame:
    """Extract lesion-level properties from a connected-component map."""
    rows = []
    component_ids = get_component_ids(component_map)
    spacing_array = np.asarray(spacing, dtype=np.float32)
    voxel_volume = float(np.prod(spacing_array))

    for component_id in component_ids:
        mask = component_map == component_id
        coords = np.argwhere(mask)

        voxel_count = int(mask.sum())
        volume_mm3 = float(voxel_count * voxel_volume)
        centroid_voxel = coords.mean(axis=0)
        centroid_mm = centroid_voxel * spacing_array
        min_coord = coords.min(axis=0)
        max_coord = coords.max(axis=0)

        rows.append(
            {
                "component_id": component_id,
                "voxel_count": voxel_count,
                "volume_mm3": volume_mm3,
                "centroid_z": float(centroid_voxel[0]),
                "centroid_y": float(centroid_voxel[1]),
                "centroid_x": float(centroid_voxel[2]),
                "centroid_z_mm": float(centroid_mm[0]),
                "centroid_y_mm": float(centroid_mm[1]),
                "centroid_x_mm": float(centroid_mm[2]),
                "bbox_z_min": int(min_coord[0]),
                "bbox_y_min": int(min_coord[1]),
                "bbox_x_min": int(min_coord[2]),
                "bbox_z_max": int(max_coord[0]),
                "bbox_y_max": int(max_coord[1]),
                "bbox_x_max": int(max_coord[2]),
            }
        )

    return pd.DataFrame(rows)


def compute_dice(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute Dice score between two binary masks."""
    mask_a = mask_a > 0
    mask_b = mask_b > 0
    intersection = np.logical_and(mask_a, mask_b).sum()
    size_sum = mask_a.sum() + mask_b.sum()

    if size_sum == 0:
        return 1.0

    return float(2.0 * intersection / size_sum)


def compute_overlap_stats(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
) -> dict[str, float | int]:
    """Compute overlap-based statistics between two lesion masks."""
    mask_a = mask_a > 0
    mask_b = mask_b > 0

    volume_a = int(mask_a.sum())
    volume_b = int(mask_b.sum())
    intersection = int(np.logical_and(mask_a, mask_b).sum())
    dice = compute_dice(mask_a, mask_b)
    overlap_ratio_a = intersection / volume_a if volume_a > 0 else 0.0
    overlap_ratio_b = intersection / volume_b if volume_b > 0 else 0.0

    return {
        "intersection_voxels": intersection,
        "dice": dice,
        "overlap_ratio_a": float(overlap_ratio_a),
        "overlap_ratio_b": float(overlap_ratio_b),
    }


def compute_centroid_distance(
    row_a: pd.Series,
    row_b: pd.Series,
) -> float:
    """Compute centroid distance in millimetres."""
    centroid_a = np.asarray(
        [row_a["centroid_z_mm"], row_a["centroid_y_mm"], row_a["centroid_x_mm"]],
        dtype=np.float32,
    )
    centroid_b = np.asarray(
        [row_b["centroid_z_mm"], row_b["centroid_y_mm"], row_b["centroid_x_mm"]],
        dtype=np.float32,
    )
    return float(np.linalg.norm(centroid_a - centroid_b))


def get_surface_mask(mask: np.ndarray) -> np.ndarray:
    """Extract surface voxels from a binary 3D mask."""
    mask = mask > 0
    if mask.sum() == 0:
        return mask
    eroded = ndimage.binary_erosion(mask)
    return np.logical_and(mask, ~eroded)


def compute_min_surface_distance(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    spacing: tuple[float, float, float],
) -> float:
    """Compute minimum surface-to-surface distance in millimetres."""
    mask_a = mask_a > 0
    mask_b = mask_b > 0

    if mask_a.sum() == 0 or mask_b.sum() == 0:
        return float("inf")

    coords_a = np.argwhere(get_surface_mask(mask_a))
    coords_b = np.argwhere(get_surface_mask(mask_b))

    if len(coords_a) == 0 or len(coords_b) == 0:
        return float("inf")

    spacing_array = np.asarray(spacing, dtype=np.float32)
    distances = cdist(coords_a * spacing_array, coords_b * spacing_array)
    return float(distances.min())


def _voxel_counts_and_surfaces(
    component_map: np.ndarray,
    spacing_array: np.ndarray,
) -> tuple[dict[int, int], dict[int, np.ndarray]]:
    """Voxel count and surface-point coordinates (mm) of every component.

    The surface is taken in a box one voxel larger than the component, which
    gives the same voxels as get_surface_mask on the full volume.
    """
    counts, surfaces = {}, {}
    for component_id, box in enumerate(ndimage.find_objects(component_map), start=1):
        if box is None:
            continue
        box = tuple(
            slice(max(sl.start - 1, 0), min(sl.stop + 1, n))
            for sl, n in zip(box, component_map.shape)
        )
        mask = component_map[box] == component_id
        offset = np.array([sl.start for sl in box])
        counts[component_id] = int(mask.sum())
        surfaces[component_id] = (np.argwhere(get_surface_mask(mask)) + offset) * spacing_array
    return counts, surfaces


def build_pairwise_lesion_table(
    component_map_a: np.ndarray,
    component_map_b: np.ndarray,
    spacing: tuple[float, float, float],
) -> pd.DataFrame:
    """Compare every lesion in timepoint A with every lesion in timepoint B."""
    props_a = get_component_properties(component_map_a, spacing)
    props_b = get_component_properties(component_map_b, spacing)
    rows = []

    if props_a.empty or props_b.empty:
        return pd.DataFrame(rows)

    # Per-lesion voxel counts and surface points, computed once per lesion, and
    # the overlap of every lesion pair in one pass. Same values as calling
    # compute_overlap_stats and compute_min_surface_distance on full masks.
    spacing_array = np.asarray(spacing, dtype=np.float32)
    voxels_a, surface_a = _voxel_counts_and_surfaces(component_map_a, spacing_array)
    voxels_b, surface_b = _voxel_counts_and_surfaces(component_map_b, spacing_array)
    both = (component_map_a > 0) & (component_map_b > 0)
    pair_ids, pair_counts = np.unique(
        np.stack([component_map_a[both], component_map_b[both]]), axis=1, return_counts=True
    )
    intersections = {
        (int(a), int(b)): int(n) for (a, b), n in zip(pair_ids.T, pair_counts)
    }

    for _, row_a in props_a.iterrows():
        id_a = int(row_a["component_id"])

        for _, row_b in props_b.iterrows():
            id_b = int(row_b["component_id"])
            intersection = intersections.get((id_a, id_b), 0)
            volume_a_vox, volume_b_vox = voxels_a[id_a], voxels_b[id_b]
            overlap_stats = {
                "intersection_voxels": intersection,
                "dice": float(2.0 * intersection / (volume_a_vox + volume_b_vox)),
                "overlap_ratio_a": float(intersection / volume_a_vox),
                "overlap_ratio_b": float(intersection / volume_b_vox),
            }
            centroid_distance = compute_centroid_distance(row_a, row_b)
            surface_distance = float(cdist(surface_a[id_a], surface_b[id_b]).min())
            volume_a = float(row_a["volume_mm3"])
            volume_b = float(row_b["volume_mm3"])

            if volume_a > 0:
                volume_change_ratio = (volume_b - volume_a) / volume_a
            else:
                volume_change_ratio = np.nan

            rows.append(
                {
                    "component_id_a": id_a,
                    "component_id_b": id_b,
                    "volume_a_mm3": volume_a,
                    "volume_b_mm3": volume_b,
                    "volume_change_ratio": float(volume_change_ratio),
                    "intersection_voxels": overlap_stats["intersection_voxels"],
                    "dice": overlap_stats["dice"],
                    "overlap_ratio_a": overlap_stats["overlap_ratio_a"],
                    "overlap_ratio_b": overlap_stats["overlap_ratio_b"],
                    "centroid_distance_mm": centroid_distance,
                    "surface_distance_mm": surface_distance,
                }
            )

    return pd.DataFrame(rows)


def add_match_candidates(
    pairwise_df: pd.DataFrame,
    config: MatchConfig,
) -> pd.DataFrame:
    """Add candidate-match flags."""
    if pairwise_df.empty:
        return pairwise_df.copy()

    df = pairwise_df.copy()
    df["has_overlap"] = df["intersection_voxels"] > 0
    df["close_centroid"] = (
        df["centroid_distance_mm"] <= config.centroid_threshold_mm
    )
    df["close_surface"] = (
        df["surface_distance_mm"] <= config.surface_threshold_mm
    )
    df["is_candidate_match"] = (
        df["has_overlap"] | df["close_centroid"] | df["close_surface"]
    )
    return df


def match_lesions_one_to_one(
    candidate_df: pd.DataFrame,
    component_map_a: np.ndarray,
    component_map_b: np.ndarray,
) -> tuple[pd.DataFrame, list[int], list[int]]:
    """Create one-to-one lesion matches using Hungarian matching."""
    all_a = get_component_ids(component_map_a)
    all_b = get_component_ids(component_map_b)

    if candidate_df.empty:
        return pd.DataFrame(), all_a, all_b

    candidates = candidate_df[candidate_df["is_candidate_match"]].copy()
    if candidates.empty:
        return pd.DataFrame(), all_a, all_b

    a_ids = sorted(candidates["component_id_a"].unique())
    b_ids = sorted(candidates["component_id_b"].unique())
    a_ids = [int(x) for x in a_ids]
    b_ids = [int(x) for x in b_ids]
    a_to_idx = {component_id: idx for idx, component_id in enumerate(a_ids)}
    b_to_idx = {component_id: idx for idx, component_id in enumerate(b_ids)}

    large_cost = 1e9
    cost_matrix = np.full((len(a_ids), len(b_ids)), large_cost)
    pair_lookup = {}

    for _, row in candidates.iterrows():
        id_a = int(row["component_id_a"])
        id_b = int(row["component_id_b"])
        i = a_to_idx[id_a]
        j = b_to_idx[id_b]

        cost = (
            -1000.0 * float(row["intersection_voxels"])
            -10.0 * float(row["dice"])
            + float(row["centroid_distance_mm"])
            + 0.5 * float(row["surface_distance_mm"])
        )

        cost_matrix[i, j] = cost
        pair_lookup[(id_a, id_b)] = row

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    matched_rows = []

    for i, j in zip(row_ind, col_ind):
        if cost_matrix[i, j] >= large_cost:
            continue
        id_a = a_ids[i]
        id_b = b_ids[j]
        matched_rows.append(pair_lookup[(id_a, id_b)])

    matches_df = pd.DataFrame(matched_rows)
    if matches_df.empty:
        return matches_df, all_a, all_b

    matched_a = set(matches_df["component_id_a"].astype(int))
    matched_b = set(matches_df["component_id_b"].astype(int))
    unmatched_a = [component_id for component_id in all_a if component_id not in matched_a]
    unmatched_b = [component_id for component_id in all_b if component_id not in matched_b]

    return matches_df, unmatched_a, unmatched_b


def flag_suspicious_matches(
    matches_df: pd.DataFrame,
    config: MatchConfig,
) -> pd.DataFrame:
    """Add warning flags for matches that may need visual inspection."""
    if matches_df.empty:
        return matches_df.copy()

    df = matches_df.copy()
    df["flag_large_centroid_distance"] = (
        df["centroid_distance_mm"] > config.centroid_warning_mm
    )
    df["flag_no_overlap_large_surface_distance"] = (
        (df["intersection_voxels"] == 0)
        & (df["surface_distance_mm"] > config.surface_warning_mm)
    )
    df["volume_ratio_b_over_a"] = np.where(
        df["volume_a_mm3"] > 0,
        df["volume_b_mm3"] / df["volume_a_mm3"],
        np.nan,
    )
    df["flag_large_volume_change"] = (
        (df["volume_ratio_b_over_a"] > config.volume_change_warning_ratio)
        | (df["volume_ratio_b_over_a"] < 1.0 / config.volume_change_warning_ratio)
    )
    df["needs_visual_check"] = (
        df["flag_large_centroid_distance"]
        | df["flag_no_overlap_large_surface_distance"]
        | df["flag_large_volume_change"]
    )
    return df


def classify_volume_change(
    matches_df: pd.DataFrame,
    config: MatchConfig,
) -> pd.DataFrame:
    """Classify matched lesions as stable, growing, or shrinking."""
    if matches_df.empty:
        return matches_df.copy()

    df = matches_df.copy()
    df["absolute_change_mm3"] = df["volume_b_mm3"] - df["volume_a_mm3"]

    growing = (
        (df["volume_change_ratio"] > config.relative_change_threshold)
        & (df["absolute_change_mm3"] >= config.absolute_change_threshold_mm3)
    )
    shrinking = (
        (df["volume_change_ratio"] < -config.relative_change_threshold)
        & (df["absolute_change_mm3"] <= -config.absolute_change_threshold_mm3)
    )

    df["change_status"] = "stable"
    df.loc[growing, "change_status"] = "growing"
    df.loc[shrinking, "change_status"] = "shrinking"
    return df


def match_consecutive_timepoints(
    patient_id: str,
    timepoint_a: str,
    timepoint_b: str,
    component_map_a: np.ndarray,
    component_map_b: np.ndarray,
    spacing: tuple[float, float, float],
    config: MatchConfig,
) -> tuple[pd.DataFrame, list[int], list[int]]:
    """Match components between two consecutive timepoints."""
    pairwise = build_pairwise_lesion_table(
        component_map_a,
        component_map_b,
        spacing=spacing,
    )
    candidates = add_match_candidates(pairwise, config)
    matches, disappeared, new = match_lesions_one_to_one(
        candidates,
        component_map_a,
        component_map_b,
    )
    matches = flag_suspicious_matches(matches, config)
    matches = classify_volume_change(matches, config)

    if not matches.empty:
        matches.insert(0, "patient_id", patient_id)
        matches.insert(1, "timepoint_a", timepoint_a)
        matches.insert(2, "timepoint_b", timepoint_b)

    return matches, disappeared, new


def build_tracks_from_matches(
    patient_id: str,
    timepoints: list[str],
    component_maps: dict[str, np.ndarray],
    props_by_timepoint: dict[str, pd.DataFrame],
    matches_by_pair: dict[tuple[str, str], pd.DataFrame],
    config: MatchConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build wide and long lesion trajectory tables for one patient."""
    parent: dict[tuple[str, int], tuple[str, int]] = {}

    def find(node: tuple[str, int]) -> tuple[str, int]:
        parent.setdefault(node, node)
        if parent[node] != node:
            parent[node] = find(parent[node])
        return parent[node]

    def union(a: tuple[str, int], b: tuple[str, int]) -> None:
        root_a = find(a)
        root_b = find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    for timepoint in timepoints:
        for component_id in get_component_ids(component_maps[timepoint]):
            find((timepoint, component_id))

    for (_, _), matches in matches_by_pair.items():
        if matches.empty:
            continue
        for _, row in matches.iterrows():
            union(
                (str(row["timepoint_a"]), int(row["component_id_a"])),
                (str(row["timepoint_b"]), int(row["component_id_b"])),
            )

    groups: dict[tuple[str, int], list[tuple[str, int]]] = {}
    for node in list(parent):
        groups.setdefault(find(node), []).append(node)

    wide_rows = []
    long_rows = []

    for track_index, nodes in enumerate(groups.values(), start=1):
        global_id = f"{patient_id}_L{track_index:04d}"
        by_timepoint = {timepoint: None for timepoint in timepoints}

        for timepoint, component_id in nodes:
            by_timepoint[timepoint] = int(component_id)

        volumes = {}
        for timepoint, component_id in by_timepoint.items():
            if component_id is None:
                volumes[timepoint] = np.nan
                continue

            props = props_by_timepoint[timepoint]
            row = props[props["component_id"] == component_id].iloc[0]
            volumes[timepoint] = float(row["volume_mm3"])

        wide_row = {
            "patient_id": patient_id,
            "global_lesion_id": global_id,
        }
        for timepoint in timepoints:
            wide_row[f"{timepoint}_component_id"] = by_timepoint[timepoint]
            wide_row[f"{timepoint}_volume_mm3"] = volumes[timepoint]
        wide_rows.append(wide_row)

        previous_exists = False
        previous_volume = np.nan

        for timepoint in timepoints:
            component_id = by_timepoint[timepoint]
            current_exists = component_id is not None
            current_volume = volumes[timepoint]

            if current_exists and not previous_exists:
                event = "new"
            elif current_exists and previous_exists:
                diff = current_volume - previous_volume
                rel = diff / previous_volume if previous_volume > 0 else np.nan
                if diff >= config.absolute_change_threshold_mm3 and (
                    rel > config.relative_change_threshold
                ):
                    event = "growing"
                elif diff <= -config.absolute_change_threshold_mm3 and (
                    rel < -config.relative_change_threshold
                ):
                    event = "shrinking"
                else:
                    event = "stable"
            elif not current_exists and previous_exists:
                event = "disappeared"
            else:
                event = "absent"

            long_rows.append(
                {
                    "patient_id": patient_id,
                    "global_lesion_id": global_id,
                    "timepoint": timepoint,
                    "component_id": component_id,
                    "volume_mm3": current_volume,
                    "event": event,
                }
            )

            previous_exists = current_exists
            previous_volume = current_volume

    return pd.DataFrame(wide_rows), pd.DataFrame(long_rows)


def process_patient(
    patient_id: str,
    items: list[TimepointMask],
    output_dir: Path,
    config: MatchConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Process one patient: save CC maps and lesion trajectories."""
    patient_out = output_dir / patient_id
    component_out = patient_out / "connected_components"
    patient_out.mkdir(parents=True, exist_ok=True)

    component_maps = {}
    props_by_timepoint = {}
    spacing_by_timepoint = {}

    for item in items:
        img = nib.load(str(item.mask_path))
        mask = img.get_fdata() > 0
        spacing = tuple(float(x) for x in img.header.get_zooms()[:3])
        component_map, num_components = extract_connected_components(
            mask,
            connectivity=config.connectivity,
        )

        cc_path = component_out / f"{item.timepoint}_cc.nii.gz"
        props_path = patient_out / f"{item.timepoint}_components.csv"

        save_component_map(component_map, img, cc_path)
        props = get_component_properties(component_map, spacing)
        props.insert(0, "patient_id", patient_id)
        props.insert(1, "timepoint", item.timepoint)
        props.to_csv(props_path, index=False)

        component_maps[item.timepoint] = component_map
        props_by_timepoint[item.timepoint] = props
        spacing_by_timepoint[item.timepoint] = spacing

        print(
            f"[{patient_id}] {item.timepoint}: "
            f"saved {num_components} components -> {cc_path}"
        )

    timepoints = [item.timepoint for item in items]
    matches_by_pair = {}

    for timepoint_a, timepoint_b in zip(timepoints[:-1], timepoints[1:]):
        spacing_a = spacing_by_timepoint[timepoint_a]
        spacing_b = spacing_by_timepoint[timepoint_b]
        if not np.allclose(spacing_a, spacing_b):
            raise ValueError(
                f"Spacing mismatch for {patient_id}: "
                f"{timepoint_a}={spacing_a}, {timepoint_b}={spacing_b}"
            )

        matches, disappeared, new = match_consecutive_timepoints(
            patient_id=patient_id,
            timepoint_a=timepoint_a,
            timepoint_b=timepoint_b,
            component_map_a=component_maps[timepoint_a],
            component_map_b=component_maps[timepoint_b],
            spacing=spacing_a,
            config=config,
        )

        matches_by_pair[(timepoint_a, timepoint_b)] = matches
        pair_name = f"{timepoint_a}_to_{timepoint_b}"
        matches.to_csv(patient_out / f"matches_{pair_name}.csv", index=False)

        summary = pd.DataFrame(
            {
                "patient_id": [patient_id],
                "timepoint_a": [timepoint_a],
                "timepoint_b": [timepoint_b],
                "num_matches": [len(matches)],
                "num_disappeared": [len(disappeared)],
                "num_new": [len(new)],
                "disappeared_component_ids": [disappeared],
                "new_component_ids": [new],
            }
        )
        summary.to_csv(patient_out / f"summary_{pair_name}.csv", index=False)

    wide_tracks, long_tracks = build_tracks_from_matches(
        patient_id=patient_id,
        timepoints=timepoints,
        component_maps=component_maps,
        props_by_timepoint=props_by_timepoint,
        matches_by_pair=matches_by_pair,
        config=config,
    )

    wide_tracks.to_csv(patient_out / "lesion_tracks_wide.csv", index=False)
    long_tracks.to_csv(patient_out / "lesion_tracks_long.csv", index=False)

    return wide_tracks, long_tracks


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Extract and track lesion connected components."
    )
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--mask-name", default=None)
    parser.add_argument("--connectivity", default=26, type=int, choices=[6, 18, 26])
    parser.add_argument("--centroid-threshold-mm", default=3.0, type=float)
    parser.add_argument("--surface-threshold-mm", default=2.0, type=float)
    parser.add_argument("--relative-change-threshold", default=0.25, type=float)
    parser.add_argument("--absolute-change-threshold-mm3", default=3.0, type=float)
    return parser.parse_args()


def main() -> None:
    """Run connected-component extraction and lesion tracking."""
    args = parse_args()
    config = MatchConfig(
        connectivity=args.connectivity,
        centroid_threshold_mm=args.centroid_threshold_mm,
        surface_threshold_mm=args.surface_threshold_mm,
        relative_change_threshold=args.relative_change_threshold,
        absolute_change_threshold_mm3=args.absolute_change_threshold_mm3,
    )

    patients = discover_dataset(args.data_root, mask_name=args.mask_name)
    if not patients:
        raise RuntimeError(f"No patient/timepoint masks found in {args.data_root}")

    all_wide = []
    all_long = []

    for patient_id, items in patients.items():
        if len(items) < 2:
            print(f"[{patient_id}] skipped: fewer than 2 timepoints")
            continue
        wide_tracks, long_tracks = process_patient(
            patient_id=patient_id,
            items=items,
            output_dir=args.output_dir,
            config=config,
        )
        all_wide.append(wide_tracks)
        all_long.append(long_tracks)

    if all_wide:
        pd.concat(all_wide, ignore_index=True).to_csv(
            args.output_dir / "all_lesion_tracks_wide.csv",
            index=False,
        )
    if all_long:
        pd.concat(all_long, ignore_index=True).to_csv(
            args.output_dir / "all_lesion_tracks_long.csv",
            index=False,
        )


if __name__ == "__main__":
    main()
