"""Optional research-only MGMT analysis of stage 05 images and stage 06 masks."""
import argparse
import logging
import os
import re
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.config_loader import load_lesion_type_config
from utils.mgmt_report import (
    MASK_SUFFIX, REPORT_SUFFIX, MgmtReport, brain_mask_path, input_fingerprint, write_json_atomic,
)

logger = logging.getLogger(__name__)
LESION = "glioblastoma"


def request_prediction(client, url, payload, timeout=1800):
    """Submit once, then poll the ServiceBase async job contract with a deadline."""
    deadline = time.monotonic() + timeout

    def request(method, endpoint, **kwargs):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("MGMT inference timed out")
        response = client.request(method, f"{url}{endpoint}", timeout=min(remaining, 30), **kwargs)
        if response.status_code == 503:
            raise RuntimeError("MGMT service is not ready (see service logs for checkpoint/device errors)")
        response.raise_for_status()
        return response.json()

    job = request("POST", "/predict", json=payload)["job_id"]
    while True:
        status = request("GET", f"/predict/{job}/status")
        match status["status"]:
            case "succeeded":
                return request("GET", f"/predict/{job}/result")
            case "failed":
                raise RuntimeError(status.get("error") or "MGMT inference failed")
            case "queued" | "running":
                time.sleep(min(2, max(0, deadline - time.monotonic())))
            case _:
                raise ValueError(f"Unknown MGMT job status: {status['status']}")


def process_sessions(input_dir, output_dir, lesion_type, predict, *, skip_existing=False,
                     max_subjects=None, checkpoint_sha256=None):
    if lesion_type != LESION:
        return
    config = load_lesion_type_config(LESION)
    reference = config["reference_modality"]
    modalities = config["required_modalities"]
    subjects = sorted(p for p in input_dir.glob("sub-*") if re.fullmatch(r"sub-\d+", p.name))
    for subject in subjects[:max_subjects]:
        for anat in sorted(subject.glob("ses-*/anat")):
            session = anat.parent.name
            if not re.fullmatch(r"ses-\d+", session):
                continue
            case = f"{subject.name}_{session}"
            relative = anat.relative_to(input_dir)
            mask_dir = output_dir / relative
            filename = f"{case}_{reference}{MASK_SUFFIX}"
            mask = mask_dir / LESION / filename
            if not mask.is_file():
                mask = mask_dir / filename  # Legacy layout, before lesion-type subdirectories
            report_path = mask.with_name(mask.name.removesuffix(MASK_SUFFIX) + REPORT_SUFFIX)
            brain_mask = brain_mask_path(input_dir, anat, case)
            try:
                # Check for the masks before looking for reusable results.
                if not mask.is_file():
                    raise ValueError("Missing atlas-space tumour segmentation")
                if not brain_mask.is_file():
                    raise ValueError("Missing atlas-space brain mask")

                fingerprint = input_fingerprint(anat, case, modalities, mask, brain_mask)
                if skip_existing and report_path.is_file():
                    try:
                        existing = MgmtReport.model_validate_json(report_path.read_text(encoding="utf-8"))
                        if (
                            (existing.patient_id, existing.session_id) == (subject.name, session)
                            and existing.input_fingerprint == fingerprint
                            and checkpoint_sha256 in (None, existing.provenance.checkpoint_sha256)
                        ):
                            continue
                    except (OSError, ValueError):
                        pass  # Recompute reports without complete context.
                report_path.unlink(missing_ok=True)
                if not np.any(np.asanyarray(nib.load(mask).dataobj) > 0):
                    raise ValueError("Empty tumor segmentation")

                result = predict({
                    "case_id": case, "lesion_type": LESION,
                    "input_dir": str(anat.resolve()), "output_dir": str(mask.parent.resolve()),
                    "options": {
                        "segmentation_path": str(mask.resolve()), "brain_mask_path": str(brain_mask.resolve()),
                    },
                })
                report = MgmtReport.model_validate({
                    **result, "patient_id": subject.name, "session_id": session,
                    "input_fingerprint": fingerprint,
                })
                if input_fingerprint(anat, case, modalities, mask, brain_mask) != fingerprint:
                    raise ValueError("MGMT inputs changed during inference; retry on stable inputs")
                if checkpoint_sha256 not in (None, report.provenance.checkpoint_sha256):
                    raise ValueError("MGMT result does not match the advertised checkpoint")
                write_json_atomic(report_path, report.model_dump_json(indent=2) + "\n")
                logger.info("%s: saved %s", case, report_path.name)
            except (OSError, EOFError, ValueError, RuntimeError, TypeError, KeyError,
                    nib.filebasedimages.ImageFileError) as exc:
                logger.warning("%s: MGMT skipped: %s", case, exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--lesion-type", default=LESION)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--max-subjects", type=int)
    parser.add_argument("--log_file", type=Path)
    parser.add_argument("--service-url", help="Override the registry URL (e.g. http://localhost:5003)")
    args = parser.parse_args()
    logging.basicConfig(
        filename=args.log_file, level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
    )
    if args.lesion_type != LESION:
        return
    try:
        registry = yaml.safe_load((ROOT / "configs" / "services.yaml").read_text(encoding="utf-8"))
        mgmt = registry["analysis_services"]["mgmt"]
        if not mgmt["enabled"]:
            logger.info("MGMT service is disabled in the registry")
            return
        url = (args.service_url or os.environ.get("MGMT_SERVICE_URL") or mgmt["url"]).rstrip("/")
    except (OSError, KeyError, TypeError, yaml.YAMLError) as exc:
        logger.warning("Cannot load MGMT service configuration: %s", exc)
        return
    with requests.Session() as client:
        checkpoint = None
        try:
            manifest = client.get(f"{url}/manifest", timeout=5)
            manifest.raise_for_status()
            checkpoint = manifest.json()["model"]["checkpoint_sha256"]
        except (ValueError, KeyError, TypeError, requests.RequestException) as exc:
            logger.warning("Cannot verify MGMT service manifest: %s", exc)
        process_sessions(
            args.input_dir, args.output_dir, args.lesion_type,
            lambda payload: request_prediction(client, url, payload),
            skip_existing=args.skip_existing, max_subjects=args.max_subjects,
            checkpoint_sha256=checkpoint,
        )


if __name__ == "__main__":
    main()
