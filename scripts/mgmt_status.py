"""Research-only MGMT analysis of stage 05 images and stage 06 masks.

Not a pipeline stage since 18.12.2026: an invisible stage reads as a frozen
interface, so the analysis now runs on the doctor's request for one session.
Two entry points share one code path — `run_sessions` with `only_case` for the
backend, and the CLI below for batch research over a dataset. They differ only
in `strict`: a batch run must survive one bad session, a single request must
tell the doctor why nothing came back.
"""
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
SERVICE_REGISTRY = ROOT / "configs" / "services.yaml"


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
                     max_subjects=None, checkpoint_sha256=None, only_case=None, strict=False):
    """Analyse sessions under `input_dir`; return the case ids it matched.

    The returned list is how a caller distinguishes "nothing to do" from
    "the session is not here": with `only_case` set, an empty list means the
    requested patient or session does not exist under these directories.
    """
    matched = []
    if lesion_type != LESION:
        return matched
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
            if only_case is not None and case != only_case:
                continue
            matched.append(case)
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
                if strict:
                    raise
                logger.warning("%s: MGMT skipped: %s", case, exc)
    return matched


def resolve_service_url(override=None):
    """URL of the MGMT service, or a reason it cannot be used.

    Raises rather than returning a default: a wrong URL would reach some other
    service and come back with a plausible number.
    """
    registry = yaml.safe_load(SERVICE_REGISTRY.read_text(encoding="utf-8"))
    mgmt = registry["analysis_services"]["mgmt"]
    if not mgmt["enabled"]:
        raise RuntimeError("MGMT service is disabled in configs/services.yaml")
    return (override or os.environ.get("MGMT_SERVICE_URL") or mgmt["url"]).rstrip("/")


def run_sessions(input_dir, output_dir, *, only_case=None, max_subjects=None, service_url=None,
                 skip_existing=True, strict=False):
    """Run MGMT over `input_dir`, or over one session when `only_case` is set.

    `strict` is the whole difference between the two callers: the CLI walks a
    dataset and keeps going past a bad session, while a request for one session
    must surface its reason. Note that the checkpoint hash is only advisory
    here — it guards against a service serving a different fold, not against a
    wrong result, which no check in this process can see.
    """
    url = resolve_service_url(service_url)
    with requests.Session() as client:
        checkpoint = None
        try:
            manifest = client.get(f"{url}/manifest", timeout=5)
            manifest.raise_for_status()
            checkpoint = manifest.json()["model"]["checkpoint_sha256"]
        except (ValueError, KeyError, TypeError, RuntimeError, requests.RequestException) as exc:
            if strict:
                raise
            logger.warning("Cannot verify MGMT service manifest: %s", exc)
        matched = process_sessions(
            input_dir, output_dir, LESION,
            lambda payload: request_prediction(client, url, payload),
            skip_existing=skip_existing, max_subjects=max_subjects,
            checkpoint_sha256=checkpoint, only_case=only_case, strict=strict,
        )
    if only_case is not None and not matched:
        raise ValueError(f"Session {only_case} not found under {input_dir}")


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
        run_sessions(
            args.input_dir, args.output_dir, max_subjects=args.max_subjects,
            service_url=args.service_url, skip_existing=args.skip_existing,
        )
    except (OSError, KeyError, TypeError, RuntimeError, yaml.YAMLError) as exc:
        logger.warning("Cannot run MGMT analysis: %s", exc)


if __name__ == "__main__":
    main()
