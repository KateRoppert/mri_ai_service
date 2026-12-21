"""Per-disease answers that stages and the backend used to hardcode.

Three questions live here, each previously answered in a different place:

* which pipeline stages actually run for a disease (stages were assumed to be
  all seven, and `pipeline_config.yaml` was the only `enabled` switch — but
  that file is per-machine and uncommitted on purpose, so it cannot be the
  deciding one);
* how to name the modality when `SeriesDescription` cannot say (chest
  radiographs carry an empty description, and the MRI text heuristics mis-fire
  on them);
* whether the disease's results go to Kappa at all.

Keeping them together means adding a disease is one config block, not edits in
half a dozen files. Everything is read through
`utils.config_loader.load_lesion_type_config`, so `configs/lesion_types.yaml`
stays the single source and its error handling is not duplicated here.
"""
from pathlib import Path
from typing import Dict, List

import yaml

from utils.config_loader import load_lesion_type_config

#: Stages a disease runs when it does not say otherwise. Stage 02 is absent on
#: purpose: it extracts metadata from DICOM tags that stage 01 has already
#: stripped, so running it on anonymised BIDS is meaningless.
DEFAULT_PIPELINE_STAGES: List[int] = [1, 3, 4, 5, 6, 7, 8]


def known_lesion_types() -> List[str]:
    """Disease ids in configs/lesion_types.yaml, sorted.

    Stage CLIs take their `--lesion-type` choices from here. A hardcoded
    pair of MRI names rejected tuberculosis before the run started.
    """
    path = Path(__file__).resolve().parent.parent / "configs" / "lesion_types.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return sorted(name for name, block in data.items() if isinstance(block, dict))


def pipeline_stages(lesion_type: str) -> List[int]:
    """Script numbers that run for this disease, in execution order.

    Raises KeyError for an unknown disease — `load_lesion_type_config` does
    that, and it is the right answer: silently returning the default would run
    clinical data through a pipeline nobody chose for it.
    """
    config = load_lesion_type_config(lesion_type)
    stages = config.get("pipeline_stages")
    if not stages:
        return list(DEFAULT_PIPELINE_STAGES)
    return [int(stage) for stage in stages]


def dicom_modality_map(lesion_type: str) -> Dict[str, str]:
    """DICOM `Modality` tag -> our modality name; empty when not applicable.

    An empty map means "decide the modality from the series description", which
    is what every MRI type does.
    """
    config = load_lesion_type_config(lesion_type)
    return dict(config.get("dicom_modality_map") or {})


def uploads_to_kappa(lesion_type: str) -> bool:
    """Whether this disease's results can go to Kappa at all.

    Driven by `kappa_labels`: Kappa refuses entity statuses 3 and 5 without
    mask labels (KI-075), so a disease with no mask classes has nothing to
    upload. The consequences reach further than the uploader — such a run must
    also number locally instead of reserving numbers in a Kappa dataset.
    """
    config = load_lesion_type_config(lesion_type)
    return bool(config.get("kappa_labels"))
