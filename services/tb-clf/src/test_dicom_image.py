"""NIfTI from dcm2niix is not in DICOM row order.

The classifier was trained on DICOM pixel_array, which is (rows, columns).
dcm2niix stores the same pixels a quarter turn clockwise. Reading the file
without that turn feeds the model a sideways radiograph.
"""

import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dicom_image import nifti_to_pil


def test_nifti_is_turned_back_to_dicom_row_order(tmp_path):
    rows = np.array(
        [[0, 1, 2, 3],
         [4, 5, 6, 7],
         [0, 0, 8, 9]],
        dtype=np.float32,
    )
    stored = np.rot90(rows, -1)
    path = tmp_path / "sub-001_ses-001_cxr.nii.gz"
    nib.save(nib.Nifti1Image(stored, np.eye(4)), path)

    image = np.asarray(nifti_to_pil(path).convert("L"))

    expected = (rows / rows.max() * 255).astype(np.uint8)
    assert image.shape == rows.shape
    assert np.array_equal(image, expected)
