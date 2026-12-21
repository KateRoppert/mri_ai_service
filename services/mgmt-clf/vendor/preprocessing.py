from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn.functional as F

MODALITIES = ("T1", "T1CE", "T2", "FLAIR")
TARGET = (96, 96, 96)
MNI_SHAPE = (182, 218, 182)
MNI_AFFINE = np.array([
    [-1., 0., 0., 90.],
    [0., 1., 0., -126.],
    [0., 0., 1., -72.],
    [0., 0., 0., 1.],
])

def load_nii(path: str | Path):
    img = nib.load(str(path))
    arr = np.asanyarray(img.dataobj).astype(np.float32)
    return (
        arr,
        np.asarray(img.affine, dtype=np.float64),
        tuple(float(x) for x in img.header.get_zooms()[:3]),
    )


def same_grid(a_shape, a_aff, b_shape, b_aff, atol: float = 1e-4) -> bool:
    return tuple(a_shape) == tuple(b_shape) and np.allclose(
        a_aff, b_aff, rtol=0, atol=atol
    )


def preserve_mask(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(arr, dtype=np.float32)
    m = (mask > 0.5) & np.isfinite(arr)
    out[m] = arr[m].astype(np.float32)
    out[~np.isfinite(out)] = 0
    return out


def n4_masked(arr: np.ndarray, mask: np.ndarray, spacing) -> np.ndarray:
    import SimpleITK as sitk

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    x = np.asarray(arr, dtype=np.float32).copy()
    x[~np.isfinite(x)] = 0
    m = (mask > 0.5) & np.isfinite(x)
    if int(m.sum()) < 100:
        raise RuntimeError("N4 HD-BET mask too small")

    img = sitk.GetImageFromArray(x.transpose(2, 1, 0))
    msk = sitk.GetImageFromArray(m.astype(np.uint8).transpose(2, 1, 0))
    img.SetSpacing(tuple(float(s) for s in spacing))
    msk.SetSpacing(tuple(float(s) for s in spacing))

    img_s = sitk.Shrink(img, [2, 2, 2])
    msk_s = sitk.Shrink(msk, [2, 2, 2])
    corr = sitk.N4BiasFieldCorrectionImageFilter()
    corr.SetMaximumNumberOfIterations([50, 50, 50])
    corr.Execute(img_s, msk_s)
    bias = corr.GetLogBiasFieldAsImage(img)
    corrected = img / sitk.Exp(bias)
    out = (
        sitk.GetArrayFromImage(corrected)
        .transpose(2, 1, 0)
        .astype(np.float32)
    )
    return preserve_mask(out, m)


def wi_percentile(arr: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, dict]:
    m = (mask > 0.5) & np.isfinite(arr)
    vals = arr[m].astype(np.float64)
    if vals.size < 100:
        raise RuntimeError("WI5 too few brain voxels")
    p1, p99 = np.percentile(vals, [1, 99])
    if not np.isfinite(p1) or not np.isfinite(p99) or abs(p99 - p1) < 1e-8:
        raise RuntimeError("WI5 invalid percentiles")
    scaled = (np.clip(arr[m].astype(np.float64), p1, p99) - p1) / (p99 - p1)
    out = np.zeros_like(arr, dtype=np.float32)
    out[m] = (scaled * 2.0 - 1.0).astype(np.float32)
    return out, {"status": "OK", "p1": float(p1), "p99": float(p99)}


def resize_float(v: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(v.astype(np.float32))[None, None]
    return (
        F.interpolate(t, size=TARGET, mode="trilinear", align_corners=False)[0, 0]
        .numpy()
        .astype(np.float32)
    )


def roi_bbox(seg: np.ndarray, spacing) -> tuple[slice, slice, slice]:
    tumor = seg > 0
    if not tumor.any():
        raise RuntimeError("Empty tumor segmentation")
    iterations = max(1, int(round(10.0 / max(1e-6, min(spacing)))))
    dil = ndi.binary_dilation(tumor, iterations=iterations)
    nz = np.argwhere(dil)
    lo = nz.min(0)
    hi = nz.max(0) + 1
    return tuple(slice(int(lo[i]), int(hi[i])) for i in range(3))

def check_mni_grid(shape, affine, spacing):
    if not same_grid(shape, affine, MNI_SHAPE, MNI_AFFINE):
        raise ValueError("Expected the frozen FSL MNI152 1 mm LAS grid")
    if not np.allclose(spacing, (1., 1., 1.), rtol=0, atol=1e-6):
        raise ValueError("Expected 1 mm isotropic spacing")


def prepare_roi(input_dir: Path, segmentation: Path) -> np.ndarray:
    """Prepare D0_WI5_NY0 from registered HD-BET images and masks."""
    ref, ref_aff, ref_spacing = load_nii(input_dir / "T1CE_brain.nii.gz")
    check_mni_grid(ref.shape, ref_aff, ref_spacing)
    seg, seg_aff, seg_spacing = load_nii(segmentation)
    check_mni_grid(seg.shape, seg_aff, seg_spacing)
    if not same_grid(seg.shape, seg_aff, ref.shape, ref_aff):
        raise ValueError("Tumor segmentation grid mismatch")
    if not np.isfinite(seg).all() or np.any(seg < 0):
        raise ValueError("Invalid tumor segmentation")
    bb = roi_bbox(seg, ref_spacing)

    channels = []
    for mod in MODALITIES:
        brain, aff, spacing = load_nii(input_dir / f"{mod}_brain.nii.gz")
        mask, mask_aff, mask_spacing = load_nii(input_dir / f"{mod}_mask.nii.gz")
        check_mni_grid(brain.shape, aff, spacing)
        check_mni_grid(mask.shape, mask_aff, mask_spacing)
        if not same_grid(brain.shape, aff, ref.shape, ref_aff):
            raise ValueError(f"{mod}: brain grid mismatch")
        if not same_grid(mask.shape, mask_aff, ref.shape, ref_aff):
            raise ValueError(f"{mod}: mask grid mismatch")
        if not np.isfinite(brain).all() or not np.isin(mask, (0, 1)).all():
            raise ValueError(f"{mod}: invalid image or non-binary brain mask")
        m = (mask > 0.5).astype(np.uint8)
        if int(m.sum()) < 100 or int(m.sum()) == m.size:
            raise ValueError(f"{mod}: invalid HD-BET mask size")
        if np.any(brain[m == 0] != 0):
            raise ValueError(f"{mod}: expected canonical skull-stripped image")
        corrected = n4_masked(brain, m, spacing)
        normalized, _ = wi_percentile(corrected, m)
        channels.append(resize_float(normalized[bb[0], bb[1], bb[2]]))

    x = np.stack(channels, axis=0).astype(np.float32)
    if x.shape != (4, *TARGET) or not np.isfinite(x).all():
        raise RuntimeError("Invalid model input tensor")
    return x
