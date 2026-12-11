"""Stage 06 reads nifti when the disease has no preprocessing stage.

The historical mapping always points segmentation at `preprocessed`, which
is the output of stage 05. A chest radiograph never runs stage 05, so that
directory stays empty and the classifier would see no images.
"""
from pathlib import Path

from utils.config_loader import get_stage_input_dir


def _config(tmp_path: Path, lesion_type: str) -> dict:
    return {
        "general": {
            "root_input_dir": tmp_path / "in",
            "root_output_dir": tmp_path / "out",
            "lesion_type": lesion_type,
        },
        "output_structure": {
            "stage_01": "bids",
            "stage_03": "nifti",
            "stage_05_data": "preprocessed",
            "stage_06": "segmentation",
        },
    }


def test_segmentation_reads_nifti_when_there_is_no_preprocessing(tmp_path):
    cfg = _config(tmp_path, lesion_type="tuberculosis")
    assert get_stage_input_dir("stage_06_segmentation", cfg).name == "nifti"


def test_segmentation_reads_preprocessed_for_mri(tmp_path):
    cfg = _config(tmp_path, lesion_type="glioblastoma")
    assert get_stage_input_dir("stage_06_segmentation", cfg).name == "preprocessed"
