#!/usr/bin/env python3
"""
Run every skull stripper over the same subjects and record what each produced.

The cascade run answers "what does production do"; it cannot answer "was that
the right choice", because a cascade only ever shows you its winner. On the
dropbox_33 sample HD-BET won all twelve, so that run contains twelve positive
examples and no negatives at all — nothing to calibrate the gates against from
above, and nothing to compare against.

This runs the tools side by side on identical input, which yields three things
at once:

  * real negatives from real data (`mni_mask` is the known eye-leak case),
    so thresholds can be set from both sides instead of argued;
  * the material for a consensus reference — with no manual ground truth,
    the defensible reference for scoring tool X is the agreement of the
    *other* tools, and that needs every tool's mask;
  * the first rows of the benchmark table itself.

Input is whichever volume the tools are to be judged on, and that changed under
this script's feet. Until 2026-10-14 stage 05 stripped **after** registration,
so the atlas-space volume `atlas_space.py` rebuilds was exactly what a stripper
received. Since then the default is `before_registration`: stripping happens in
native space and the registration that follows is brain-to-brain, so what the
tool sees is the native volume `native_space.py` rebuilds, and no atlas-space
volume exists at that moment at all.

`--space native` (the default) therefore measures production; `--space atlas`
is kept because the twelve-subject matrix of §3.2 lives there and the external
metrics table is in MNI152 too. Every row records which space it came from: the
two are not comparable, and a matrix that does not say which is which invites
them to be averaged.

HD-BET is measured under both configurations by default. Production runs with
test-time augmentation off since KI-102, a decision taken on twelve
glioblastoma subjects in atlas space; `--hdbet-tta both` settles it on both
lesion types. The two appear as separate tools, `hdbet` and `hdbet_notta`,
because the CSV merges on (subject, session, tool) and a shared name would make
one silently replace the other.

Tool parameters come from the live `preprocessing_config.yaml` rather than
being restated here, so the comparison reflects the settings production
actually uses. Each tool reads the shared `tool_params` block and ignores keys
that are not its own — the same contract Stage 05 relies on.

Usage (inside the web container — that is where FSL, FreeSurfer and HD-BET
live; note that `docker exec -u uid:gid` carries only the primary group, so a
cohort under a group-readable directory needs that group as the primary one):
    python run_tool_matrix.py \
        --run-dir /path/to/run \
        --out-dir /path/to/matrix          # --space native, subjects from the run
    python run_tool_matrix.py --space atlas \
        --run-dir /path/to/run \
        --traces-dir /path/to/traces \
        --out-dir /path/to/matrix
"""

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from atlas_space import DEFAULT_ATLAS, alignment_ok, head_paths, to_atlas_space  # noqa: E402
from native_space import native_head  # noqa: E402
from scripts.preprocessing_steps.skull_stripping.dispatcher import STRIPPERS  # noqa: E402
from scripts.preprocessing_steps.skull_stripping.validation import validate_mask  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_TOOLS = ["hdbet", "synthstrip", "bet", "deepbet", "mni_mask"]

# Which spaces a row can be measured in. `native` is what stage 05 hands its
# stripper since 2026-10-14 (strip before registration); `atlas` is the older
# arrangement, kept because the twelve-subject matrix of §3.2 lives there and
# the external metrics table is in MNI152 too.
SPACES = ("native", "atlas")

# HD-BET under both configurations. The name and the flag are spelled here
# once: a name chosen in the runner beside a flag chosen in the row would
# drift, and the merge key is (subject, session, tool) — two configurations
# sharing a name silently replace each other.
HDBET_RUNS = {
    "on": [("hdbet", False)],
    "off": [("hdbet_notta", True)],
    "both": [("hdbet", False), ("hdbet_notta", True)],
}


def hdbet_runs(choice: str):
    """[(tool name, disable_tta)] for `--hdbet-tta`."""
    try:
        return list(HDBET_RUNS[choice])
    except KeyError:
        raise ValueError(
            f"неизвестная конфигурация TTA {choice!r}; есть: "
            f"{', '.join(sorted(HDBET_RUNS))}") from None

# Columns beyond the identifying ones. Fixed order so the CSV stays diffable
# across runs and a new metric cannot silently reshuffle existing columns.
METRIC_COLUMNS = [
    "mask_volume_ml", "lcc_ratio", "n_components", "n_components_kept",
    "hole_volume_ml", "n_holes", "edge_touch_ratio", "bbox_fill_ratio",
    "asymmetry", "leak_fraction", "leak_ml",
]


def load_tool_params(config_path: Path) -> dict:
    """The `tool_params` block Stage 05 passes to whichever tool is active."""
    config = yaml.safe_load(config_path.read_text())
    for step in config.get("steps", []):
        if step.get("name") == "skull_stripping":
            return dict(step.get("params", {}).get("tool_params", {}))
    return {}


def subjects_from_traces(traces_dir: Path):
    for trace_file in sorted(traces_dir.glob("*.json")):
        trace = json.loads(trace_file.read_text())
        yield trace["subject"], trace["session"]


def subjects_for(run_dir: Path, traces_dir, space: str, modality: str = "t1"):
    """(subject, session) pairs to measure, from wherever this space has them.

    A cascade trace is written *after* stripping — which is the thing the
    sweep measures — so a native-space sweep has none to read and takes its
    subjects from the run itself. The atlas path keeps reading traces, so the
    twelve-subject matrix stays re-derivable.
    """
    if space not in SPACES:
        raise ValueError(
            f"неизвестное пространство {space!r}; есть: {', '.join(SPACES)}")
    if space == "native":
        import native_space
        return native_space.subjects_from_run(run_dir, modality)
    if traces_dir is None:
        raise ValueError("для пространства atlas нужен --traces-dir")
    return list(subjects_from_traces(Path(traces_dir)))


def prepare_head(run_dir: Path, subject: str, session: str, modality: str,
                 atlas: Path, heads_dir: Path) -> Path:
    """Atlas-space skull-on volume for one subject, written once and reused by
    every tool. Reused across invocations too — this is the slow part only the
    first time."""
    out = heads_dir / f"{subject}_{session}_{modality}.nii.gz"
    if out.exists():
        return out
    raw, affine, mask = head_paths(run_dir, subject, session, modality)
    missing = [p for p in (raw, affine) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{subject}: missing {[p.name for p in missing]}")
    head = to_atlas_space(raw, affine, atlas, out_path=out)
    # The affine and the mask must come from the same Stage 05 run; if they do
    # not, every metric below is measured against the wrong anatomy. Cheap to
    # check, and silent corruption here would be very hard to notice later.
    if mask.exists():
        stray = alignment_ok(head, nib.load(str(mask)).get_fdata() > 0)
        if stray > 0.01:
            raise RuntimeError(
                f"{subject}: {stray:.1%} of the Stage 05 mask lands on "
                f"background after resampling — affine and mask disagree"
            )
    return out


def run_one(tool: str, head_path: Path, out_dir: Path, tool_params: dict,
            subject: str, session: str, metrics_only: bool = False,
            space: str = "native", stripper_name: Optional[str] = None,
            extra_params: Optional[dict] = None) -> dict:
    """One tool on one subject. Failures are recorded, not raised: a tool that
    cannot run on a subject is itself a benchmark result.

    ``metrics_only`` re-scores a mask already on disk instead of stripping
    again — what you want after changing a metric or a threshold, since a
    re-strip would also re-measure timing on a differently loaded machine.
    """
    # `tool` is the row's identity (hdbet vs hdbet_notta); `stripper_name` is
    # which stripper actually runs. They differ only where one tool is measured
    # under two configurations, and keeping them apart is what stops the two
    # rows from sharing a merge key and overwriting each other.
    stripper_name = stripper_name or tool
    row = {"subject": subject, "session": session, "tool": tool, "space": space}
    stripped = out_dir / tool / f"{subject}_{session}_stripped.nii.gz"
    mask = out_dir / tool / f"{subject}_{session}_mask.nii.gz"

    if metrics_only:
        if not mask.exists():
            row.update(success=False, error="no mask on disk", seconds=0.0)
            return row
        row.update(success=True, error="", seconds=None)
        produced = mask
        check = validate_mask(produced, image_path=head_path)
        row.update({k: check.get(k) for k in METRIC_COLUMNS})
        row["valid"] = check["valid"]
        row["reason"] = check["reason"]
        row["review_flags"] = ";".join(check["review_flags"])
        return row

    stripper = STRIPPERS[stripper_name]()
    if not stripper.is_available():
        row.update(success=False, error="tool not available on this machine",
                   seconds=0.0)
        return row

    mask.parent.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    result = stripper.strip(head_path, stripped, mask,
                            {**tool_params, **(extra_params or {})})
    row["seconds"] = round(time.perf_counter() - start, 2)

    if not result.get("success"):
        row.update(success=False, error=(result.get("error") or "")[:300])
        return row

    row["success"] = True
    row["error"] = ""
    produced = Path(result.get("mask_path") or mask)
    # validate_mask returns a flat dict — metrics are spread into it, not
    # nested. (The cascade trace nests them; that shape is the trace's, not
    # this function's.)
    check = validate_mask(produced, image_path=head_path)
    row.update({k: check.get(k) for k in METRIC_COLUMNS})
    row["valid"] = check["valid"]
    row["reason"] = check["reason"]
    row["review_flags"] = ";".join(check["review_flags"])
    return row


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--traces-dir", type=Path, default=None,
                        help="Only for --space atlas; native takes its "
                             "subjects from the run itself")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--space", default="native", choices=SPACES,
                        help="What the tools are measured on: the native "
                             "volume stage 05 hands its stripper (default), "
                             "or the older atlas-space volume")
    parser.add_argument("--hdbet-tta", default="both",
                        choices=sorted(HDBET_RUNS),
                        help="HD-BET configurations to measure")
    parser.add_argument("--tools", nargs="+", default=DEFAULT_TOOLS)
    parser.add_argument("--modality", default="t1")
    parser.add_argument("--atlas", type=Path, default=DEFAULT_ATLAS)
    parser.add_argument("--metrics-only", action="store_true",
                        help="Re-score masks already on disk instead of stripping again")
    parser.add_argument("--config", type=Path,
                        default=PROJECT_ROOT / "configs" / "preprocessing_config.yaml")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(message)s")

    unknown = [t for t in args.tools if t not in STRIPPERS]
    if unknown:
        raise SystemExit(f"Unknown tools: {unknown}. Known: {sorted(STRIPPERS)}")

    tool_params = load_tool_params(args.config)
    logger.info("Tool params from %s: %s", args.config.name, tool_params)

    heads_dir = args.out_dir / ("heads" if args.space == "atlas"
                                else "heads_native")
    masks_dir = args.out_dir / "masks"
    rows = []

    try:
        subjects = subjects_for(args.run_dir, args.traces_dir, args.space,
                                args.modality)
    except ValueError as exc:
        parser.error(str(exc))
    logger.info("%d subjects in %s space", len(subjects), args.space)

    # One row per configuration, not per stripper: HD-BET is measured twice.
    planned = []
    for tool in args.tools:
        if tool == "hdbet":
            planned.extend((name, "hdbet", {"disable_tta": off})
                           for name, off in hdbet_runs(args.hdbet_tta))
        else:
            planned.append((tool, tool, {}))

    for subject, session in subjects:
        try:
            if args.space == "native":
                head = native_head(args.run_dir, subject, session, heads_dir,
                                   args.config, args.modality)
            else:
                head = prepare_head(args.run_dir, subject, session,
                                    args.modality, args.atlas, heads_dir)
        except (FileNotFoundError, RuntimeError) as exc:
            logger.warning("%s: skipped — %s", subject, exc)
            continue

        for tool, stripper_name, extra in planned:
            row = run_one(tool, head, masks_dir, tool_params, subject, session,
                          args.metrics_only, space=args.space,
                          stripper_name=stripper_name, extra_params=extra)
            rows.append(row)
            if row.get("success"):
                # A hard rejection carries no review flags, so printing only
                # those would show the worst masks as unremarkable.
                verdict = row["review_flags"] or "ok"
                if not row["valid"]:
                    verdict = f"REJECTED: {row['reason']}"
                seconds = ("      " if row["seconds"] is None
                           else f"{row['seconds']:6.1f}")
                logger.info("%s %-10s %6.1f ml  holes %4.2f  leak %.3f %%  %s s  %s",
                            subject, tool, row["mask_volume_ml"] or 0,
                            row["hole_volume_ml"] or 0,
                            (row["leak_fraction"] or 0) * 100, seconds, verdict)
            else:
                logger.warning("%s %-10s FAILED: %s", subject, tool, row["error"])

    write_csv(args.out_dir / "tool_matrix.csv", rows)


def write_csv(csv_path: Path, rows: list):
    """Merge into the existing CSV, keyed by (subject, session, tool).

    Overwriting instead would mean that running one tool silently destroys
    every other tool's results — which is exactly what happened when deepbet
    was added to an existing matrix, and the only reason it was recoverable
    is that the masks themselves were still on disk.
    """
    columns = (["subject", "session", "tool", "space", "success", "error",
                "seconds"]
               + METRIC_COLUMNS + ["valid", "reason", "review_flags"])
    merged = {}
    if csv_path.exists():
        with csv_path.open() as handle:
            for row in csv.DictReader(handle):
                merged[(row["subject"], row["session"], row["tool"])] = row
    incoming = {(r["subject"], r["session"], r["tool"]) for r in rows}
    carried = len(set(merged) - incoming)
    for row in rows:
        merged[(row["subject"], row["session"], row["tool"])] = row

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(merged[key] for key in sorted(merged))
    logger.info("%d rows written (%d new/updated, %d carried over) -> %s",
                len(merged), len(rows), carried, csv_path)


if __name__ == "__main__":
    main()
