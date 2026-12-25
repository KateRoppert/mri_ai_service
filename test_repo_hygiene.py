"""Guard: no database and no clinical data may be tracked by git.

Written after 22.12.2026, when `backend/data/brain_lesion.db.bak-20260716-151710`
was found in the public repository, five months after it was committed. It
carried 13 registry rows of the clinical MS cohort — institutional patient id,
exact study date, StudyInstanceUID — and four Kappa sessions with login and
token. `.gitignore` already forbade the pattern (`*.db.bak-*`), but git applies
ignore rules only to untracked files, so the rule could not see a file that was
already tracked. Nothing else would have noticed either.

The check is split in two: a pure function over a list of paths, so the
reporting logic itself is testable, and one test that feeds it the real
`git ls-files` output.
"""
import fnmatch
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent

# Databases, their backups and journals, model weights, real secrets.
# `.env.example` is deliberately not matched: it carries no values.
FORBIDDEN_GLOBS = (
    "*.db", "*.db.bak-*", "*.db-journal", "*.db-wal", "*.db-shm",
    "*.sqlite", "*.sqlite3", "*.pth", "*.ckpt", ".env",
)

# Clinical and licensed imaging. `data/templates/` is the exception and stays
# tracked: web.Dockerfile copies the atlases from it into the image.
FORBIDDEN_PREFIXES = (
    "data/NSK", "data/NSK34", "data/SibBMS", "data/MosMed", "data/MS_5",
    "data/MS60", "data/clinical_dicom", "data/dropbox_33", "data/UPENN-GBM",
)


def offending_paths(tracked):
    """Paths that must never be tracked, given a list of tracked paths."""
    offenders = []
    for path in tracked:
        name = path.rsplit("/", 1)[-1]
        if any(fnmatch.fnmatch(name, glob) for glob in FORBIDDEN_GLOBS):
            offenders.append(path)
        elif any(path == prefix or path.startswith(prefix + "/")
                 for prefix in FORBIDDEN_PREFIXES):
            offenders.append(path)
    return offenders


def test_a_tracked_database_backup_is_reported():
    assert offending_paths([
        "backend/app.py",
        "backend/data/brain_lesion.db.bak-20260716-151710",
    ]) == ["backend/data/brain_lesion.db.bak-20260716-151710"]


def test_tracked_clinical_imaging_is_reported():
    assert offending_paths(["data/SibBMS/P000010/study/1-01.dcm"]) == [
        "data/SibBMS/P000010/study/1-01.dcm"]


def test_the_atlases_and_the_env_example_are_not_reported():
    """The two paths this check must not break."""
    assert offending_paths([
        "data/templates/MNI152_T1_1mm_brain_mask.nii.gz",
        "data/templates/lobar_atlas/lobar_mapping.json",
        ".env.example",
    ]) == []


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="не git-репозиторий")
@pytest.mark.parametrize("path", [
    ".env.bak-20261211-182411",
    "backend/data/brain_lesion.db.backfill375-20261119-090402.bak",
    "backend/data/brain_lesion.db.pre-ms-tracking-20261214-173614",
    "backend/data/registry-before-375-20261119-090402.json",
])
def test_the_backup_shapes_found_on_barguzin_are_ignored(path):
    """Реальные имена с баргузина, которые проходили мимо `.gitignore`.

    Правило `*.db.bak-*` описывало ровно ту форму имени, которая утекла
    (KI-100), а рабочие бэкапы называются иначе: суффикс после `.db`, просто
    `.bak` в конце, отдельный дамп реестра. Один `git add -A` на баргузине
    отправил бы в публичный репозиторий копию базы и файл с секретами.
    """
    done = subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT)
    assert done.returncode == 0, f"{path} не игнорируется"


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="не git-репозиторий")
def test_the_env_example_stays_visible_to_git():
    """Правила на `.env.*` не должны прятать единственный нужный файл."""
    assert subprocess.run(["git", "check-ignore", "-q", ".env.example"],
                          cwd=ROOT).returncode != 0


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="не git-репозиторий")
def test_the_repository_tracks_no_database_or_clinical_data():
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, check=True,
        capture_output=True, text=True).stdout.splitlines()

    assert tracked, "git ls-files пуст — проверка потеряла смысл"
    assert offending_paths(tracked) == []
