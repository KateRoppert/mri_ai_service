"""Build context: `.dockerignore` must keep letting the Dockerfiles work.

`.dockerignore` is a list of what is allowed through, so a new `COPY` of a
path nobody allowed fails the build — loudly, but only at build time, which
on this project means after a long `docker build` on barguzin. These tests
move that failure to the test suite.

They check path names textually, not Docker's matching semantics: a textual
check catches the realistic regression (a `COPY` added without an allow
line) and costs nothing. The semantic check is the probe image described in
`.dockerignore` — it copies the whole filtered context and asserts both what
must be there and what must not.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Both build from the repository root, so both read the root .dockerignore.
# Services with `context: ./services` are unaffected by it.
ROOT_CONTEXT_DOCKERFILES = [
    "web.Dockerfile",
    "services/sigma-dashboard/Dockerfile",
]


def copy_sources(dockerfile: str):
    """Source paths of every COPY in a Dockerfile, continuations joined."""
    text = (ROOT / dockerfile).read_text(encoding="utf-8")
    text = re.sub(r"\\\n\s*", " ", text)          # join line continuations
    sources = []
    for line in text.splitlines():
        if not line.strip().startswith("COPY"):
            continue
        tokens = line.split()[1:]
        if any(t.startswith("--from") for t in tokens):
            continue                               # comes from a stage, not the context
        tokens = [t for t in tokens if not t.startswith("--")]
        sources.extend(tokens[:-1])                # last token is the destination
    return sources


def allowed_top_level():
    lines = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    rules = [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]
    return {rule[1:].rstrip("/") for rule in rules
            if rule.startswith("!") and "/" not in rule[1:].rstrip("/")}


def test_every_copied_path_is_allowed_through_the_context():
    allowed = allowed_top_level()
    missing = []
    for dockerfile in ROOT_CONTEXT_DOCKERFILES:
        for source in copy_sources(dockerfile):
            top = source.split("/")[0]
            if top not in allowed:
                missing.append(f"{dockerfile}: COPY {source}")
    assert missing == [], (
        "эти пути копируются, но не разрешены в .dockerignore — сборка упадёт: "
        + "; ".join(missing))


def test_clinical_data_and_weights_stay_out_of_the_context():
    """The leak this file was written for.

    `COPY backend/ ./backend/` used to bake the live SQLite database, its
    backups and 162 MB of patient scan cache into the image. A volume hides
    them at run time, so nothing is visibly wrong — but `docker save` or
    handing the image over carries clinical data with it. The directory
    itself stays: `backend/config.py` points the database at an absolute path
    inside it and nothing creates it.
    """
    rules = [ln.strip() for ln in
             (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
             if ln.strip() and not ln.strip().startswith("#")]

    assert "backend/data/*" in rules
    assert "!backend/data/.gitkeep" in rules
    assert rules.index("backend/data/*") < rules.index("!backend/data/.gitkeep")

    # data/ holds 79 GB of clinical DICOM; only the atlases are needed.
    assert "data/*" in rules and "!data/templates" in rules
    assert rules.index("data/*") < rules.index("!data/templates")

    # Nothing re-admits the caches and weights that live under backend/data.
    for path in ("slicer_cache", "hdbet_weights", "brain_lesion.db"):
        assert not any(rule.startswith(f"!backend/data/{path}") for rule in rules)
