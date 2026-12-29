#!/usr/bin/env python3
"""Build one farm of symlinks per arm, so the pipeline can be handed a cohort.

Stage 01 takes an input directory and processes what it finds: there is no
subject filter, only `max_subjects`, which takes the first N. A farm of
symlinks is this project's existing answer to that — `Med_test/test500` is one
— and the sweep needs it for a second reason as well: two of the four arms live
in more than one place.

  * The clinical glioblastoma arm: 85 KA subjects in the shared delivery, and
    KA117-KA152 beside it in `Med_test/KA_117_152`, because `from_dropbox`
    belongs to `root:storage` and the group has no write bit.
  * UPENN-GBM: 630 subjects in a TCIA download directory there is no reason to
    write into.

Every way of coming out short raises here rather than warning. A farm with
fewer links than the cohort has subjects reads as a successful run all the way
to §4 — nothing downstream knows how many subjects it should have seen.

Usage:
    python build_farms.py --datasets-root /mnt/datastorage/datasets \\
        --out /home/e.roppert/ss_experiment/sweep/farms
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from select_sample import Arm, resolve_layout, subject_dirs  # noqa: E402

# What each arm should hold once the farm is built. Checked after building so
# a short farm is caught here rather than in §4: the clinical arm's count moves
# when subjects are transferred, hence the range.
EXPECTED: Dict[str, Tuple[int, int]] = {
    "UPENN-GBM": (630, 630),
    "clinical-GBM": (340, 380),
    "MosMed-MS": (43, 43),
    "clinical-MS": (82, 82),
}


def arm_roots(arm: Arm) -> List[Tuple[str, int]]:
    """Every (relative path, depth) this arm's subjects live under."""
    return [(arm.relative, arm.depth), *arm.extra_roots]


def build_farm(arm: Arm, datasets_root: Path, farm_dir: Path) -> List[Path]:
    """Link every subject of `arm` into `farm_dir`; return the links made.

    A name found under two roots raises: taking either one silently would drop
    the other subject, and the farm would simply be one link short.
    """
    farm_dir.mkdir(parents=True, exist_ok=True)
    seen: Dict[str, Path] = {}

    for relative, depth in arm_roots(arm):
        directory = datasets_root / relative
        if not directory.is_dir():
            raise FileNotFoundError(f"{arm.lesion_type}: нет каталога {directory}")
        for subject in subject_dirs(directory, depth, arm.exclude):
            if subject.name in seen:
                raise ValueError(
                    f"субъект {subject.name} найден дважды: {seen[subject.name]} "
                    f"и {subject}; молча взять один — потерять другого"
                )
            seen[subject.name] = subject

    links = []
    for name, target in sorted(seen.items()):
        link = farm_dir / name
        if link.is_symlink():
            if link.readlink() == target:
                links.append(link)
                continue
            link.unlink()
        elif link.exists():
            raise FileExistsError(f"{link} существует и не является ссылкой")
        link.symlink_to(target)
        links.append(link)
    return links


def check_size(name: str, count: int) -> str:
    """'' when the farm is the size the cohort should be, else what is wrong."""
    bounds = EXPECTED.get(name)
    if bounds is None:
        return ""
    low, high = bounds
    if count < low:
        return f"ожидалось не меньше {low}, недобор {low - count}"
    if count > high:
        return f"ожидалось не больше {high}, перебор {count - high}"
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layout", default="full")
    parser.add_argument("--only", default=None,
                        help="Comma-separated arm names (default: all)")
    args = parser.parse_args()

    only = [n.strip() for n in args.only.split(",")] if args.only else None
    try:
        arms = resolve_layout(args.layout, only)
    except ValueError as exc:
        parser.error(str(exc))

    problems = []
    for name, arm in arms.items():
        links = build_farm(arm, args.datasets_root, args.out / name)
        complaint = check_size(name, len(links))
        roots = ", ".join(r for r, _ in arm_roots(arm))
        print(f"{name}: {len(links)} ссылок из [{roots}]"
              f"{'  !! ' + complaint if complaint else ''}", flush=True)
        if complaint:
            problems.append(f"{name}: {complaint}")

    if problems:
        print("\nФермы не того размера:", file=sys.stderr)
        for p in problems:
            print(f"  {p}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
