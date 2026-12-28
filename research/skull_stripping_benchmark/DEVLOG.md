# Skull Stripping Benchmark — Development Log

Updated at the end of each working session: date · done · blockers · next step.
Tracks actual vs estimated timeline (estimate: 6–8 weeks part-time).

## 2026-12-28, later (the timing run: `seconds` filled, and two findings)

- **Done:** `tool_matrix.csv` has all 60 rows timed. The CSV was rebuilt by an
  actual re-strip of all five tools over the same twelve atlas-space heads, in
  `brain-lesion-web:ss-research`; log `ss_experiment/matrix_timing.log`, the
  pre-run state kept as `tool_matrix_pre_timing.csv` and `masks_pre_timing/`.

  | tool | median | range | spread | device |
  |---|---|---|---|---|
  | mni_mask | 0.5 s | 0.5–0.6 | 1.2× | CPU |
  | deepbet | 2.9 s | 2.3–4.4 | 1.9× | CPU |
  | bet | 4.2 s | **2.4–11.8** | **4.9×** | CPU |
  | synthstrip | 4.6 s | 4.4–6.0 | 1.4× | CPU |
  | hdbet | 41.4 s | 41.1–45.7 | 1.1× | GPU |

- **The production container cannot run deepbet.** `mri_ai_service-web-1` runs
  `brain-lesion-web:demo`, a build predating the deepbet line in
  `web.Dockerfile`; `is_available()` is False there and True in `ss-research`.
  Not a benchmark problem — the matrix runs in the research image — but stage 05
  could not fall back to deepbet on the deployed stack today.
- **HD-BET's 41 s is test-time augmentation, and nothing else.** Phase
  breakdown on one volume: model load 1.0 s, prediction 38.3 s, mask
  application 0.2 s. With TTA off the prediction is 7.2 s — **5.4×** — and the
  mask moves by Dice 0.9972, +2.64 ml of ~1380. `tile_step_size` 0.5 -> 0.75
  changed neither time nor mask (possibly the knob did not take; not worth
  pursuing while TTA dominates).
- **Two explanations of mine died on measurement, in this order.** (a) PTX JIT
  for Blackwell in a newer image: both images carry the same torch
  2.11.0+cu128 with sm_120 in `get_arch_list()` against device capability
  (12, 0), and identical HD-BET 2.0.1 / nnunetv2 2.9.0. (b) The October
  single-worker change (`e8ceffc1`): four preprocessing and eight export
  workers instead of one give **38.7 s against 39.5 s**, i.e. nothing. That
  commit's own claim of "same time" was right and I had contradicted it from a
  correlation with its date. **Check the claim before overturning it** — the
  commit had measured what I was re-measuring.
- **So the September 15 s is unexplained and will not be quoted.** Code,
  flags, library versions and image are identical; within one configuration
  the tool is bit-reproducible (two runs, same SHA-256). §3.2 now cites only
  the 2026-12-28 measurement and says so.
- **BET's run time separates its good masks from its bad ones, with no
  overlap.** Eight runs that passed validation: 2.4–4.8 s. Four rejected or
  flagged: 5.8–11.8 s. The same split, on the same subjects, in September's run
  three months earlier and a different image. The volumes explain it — the two
  slowest produced 2956 and 1946 ml against a normal ~1500, so BET kept skull
  and neck, and a larger grown region costs more time. Cost and error share a
  cause, which makes run time a free screening signal **for this tool**. n=12,
  one cohort: an observation to test on the §3.1 sample, and the reason §4.3
  now names its axes and this hypothesis.
- **Everything except HD-BET is bit-identical across runs**; the only verdict
  that moved (`sub-021` hdbet, 1125.3 ml) moved because the December gate
  recalibration raised `DEFAULT_REVIEW_MIN_ML` from 900 to 1200, not because
  anything about the mask changed.
- **Next:** `performance_scatter.png` for §4.3 — nothing generates it yet;
  `analyze_matrix.py` computes consensus DSC only and never reads `seconds`.
  Then the sweep over the four arms, which rebuilds the heads under the current
  stage 05 registration (these twelve predate `8d68bae`).

## 2026-12-28 (the sample redrawn: the pool grew, the sample reshuffled)

- **Done:** the session-level t1c promotion (KI-101) is now part of the survey,
  and the four-arm sample is redrawn on barguzin — same seed 20261221, 96 rows,
  same path. The pre-KI-101 draw is kept beside it as
  `sample/sample_manifest_pre_ki101.csv`; log in
  `survey_four_arms_ki101.log`.

  | arm | selected | 2D | 3D | unresolved | pool |
  |---|---|---|---|---|---|
  | UPENN-GBM | 24 | 12 | 12 | 0 | 207 |
  | clinical-GBM | 24 | 7 | 17 | **3** (was 22) | 342 |
  | MosMed-MS | 24 | 15 | 9 | 5 | 43 |
  | clinical-MS | 24 | 12 | 12 | 1 | 82 |

- **Why the survey could not see the fix.** `subject_acquisition` asked
  `detect_modality` one series at a time, and since KI-101 part of stage 01's
  classification lives outside the detector: an unmarked post-contrast T1 is
  recognised only by comparing one session's T1 series against each other. The
  survey now classifies every series of a subject, groups them by session date
  the way `SessionGrouper` does, applies the production
  `promote_unmarked_postcontrast` to each group, and only then picks the
  reference modality. The stage 01 module is loaded once and kept: the detector
  and the promotion are two halves of one rule and must not drift apart.
- **Measured against the previous survey, across all 674 subjects: 19 labels
  changed, every one of them `unresolved -> 3D`, every one in clinical-GBM.**
  Nothing else moved — which is what makes the redraw attributable to one cause.
- **The pool grew along one stratum only.** The post-contrast series *is* the
  thin 3D volume; the pre-contrast one is the thick 2D slab. So clinical-GBM
  went 313 -> 332 in 3D and stayed at **7** in 2D. The seven-subject caveat in
  §3.1 survives the fix untouched.
- **A same-seed draw is not a same draw.** The 19 recovered subjects lengthen
  the 3D list, so `random.sample` picks differently: 11 of clinical-GBM's 24
  changed, and only **one** of the 19 recovered subjects was itself drawn. The
  other three arms are identical subject for subject. Reproducibility rests on
  (seed, pool), not on the seed.
- **Second parity gap, found on the way and fixed: the survey built its
  `ModalityDetector` with no `scoring_config`**, so the pipeline's anatomy and
  sequence exclusions (spine, cervical, pituitary, orbit, neck; diffusion,
  perfusion) were empty — a cervical T1 was eligible to become the series an MS
  subject is labelled by. Measured: passing the config changed **no label on
  any arm**, so it is a latent hazard closed rather than a correction, and the
  sample's numbers owe nothing to it.
- **Cost: the survey is now linear in subject size, not in depth to the first
  hit.** A session-level question needs every series, so the early return is
  gone. SibBMS `P030737` — a viewer-CD export with 272 directories and 20 049
  files, bundled JRE included — took about fifteen minutes on its own.
- **Next:** the logged timing run still has an empty `seconds` column in
  `tool_matrix.csv` on all 60 rows, while §3.2 quotes per-volume cost as
  measured and §4.3 cannot be written without it. Then the sweep over the four
  arms.

## 2026-12-25 (the real sample, on the real cohorts — four arms, not five)

- **Done:** the sample §3.1 needs, drawn on barguzin in one run
  (`--layout full`, seed 20261221, 96 rows):
  `/home/e.roppert/ss_experiment/sample/sample_manifest.csv`, outside git.

  | arm | selected | 2D | 3D | unresolved | pool |
  |---|---|---|---|---|---|
  | UPENN-GBM | 24 | 12 | 12 | 0 | 207 |
  | clinical-GBM | 24 | 7 | 17 | 22 | 342 |
  | MosMed-MS | 24 | 15 | 9 | 5 | 43 |
  | clinical-MS | 24 | 12 | 12 | 1 | 82 |

- **The 2026-12-21 draw was misleading about the stratum, not just small.** On
  four local UPENN subjects every one read 3D, which looked like a degenerate
  axis. The full 207 hold 21 2D against 186 3D, and the draw balances 12/12.
  What survives is narrower and real: **the clinical GBM arm has exactly seven
  2D subjects in 342**, and the draw took all seven. §4 must say so.
- **MosMed went from 0 to 38 of 43 classified** — see the stage 01 fix below.
  It is the open MS arm on its own now.
- **Trap: `from_dropbox/dicom` contains a second copy of UPENN**, identical to
  `from_dropbox/UPENN` down to the subject list, 13 GB each. Walking the
  clinical delivery at depth 2 swept it in and drew 24 from 549 instead of 342,
  silently. The arm now carries `exclude={"UPENN"}`.
- **Trap: `Med_test/test500` is 549 symlinks**, not data. `find -type d` and
  `rsync` without `-L` see nothing there.

### Stage 01: the TR/TE fallback was unreachable (fixed, on `main`)

`detect_modality` documents a technical-parameter fallback as level 3 of its
cascade, and it was dead code for the case it was written for: an early return
on an empty description fired first. No MosMed series carries `ProtocolName`
or `SeriesDescription`; all carry `MRAcquisitionType`, `SliceThickness`, TR and
TE. Removing the early return disarms `_is_excluded_anatomy` as well, which is
not hypothetical here — MS patients are imaged head and spine in one study.
Anatomy is now decided by `BodyPartExamined` **when and only when** there is no
text, as an allowlist. Measured: **60 series rejected, 32 `CSPINE` and 28
`VERTEBRALCRANIUM`** — the second value would not have been on a blocklist,
which is the whole argument for the allowlist.

### Three public MS datasets examined and rejected

- **MSLesSeg** (75) and **Shifts MS** (52 + 186) ship **already skull-stripped**
  — Shifts says so in its README, MSLesSeg is on the MNI152 1 mm grid.
- **MS60** (60) ships **no geometry**: `qform_code` and `sform_code` are 0 on
  all 60 volumes, so the affine nibabel reports is its own fallback, 1 mm
  isotropic. As stored each volume is 512 × 512 × 19 mm. Slice thickness is in
  the dataset's supplement; in-plane resolution is nowhere, across 20
  contributing centres. A stratum-from-table implementation was written and
  measured (24 of 60, all 2D) and then **reverted together with the arm**
  (`f41ca930`, `6184bb49`), because registration and brain volume in ml would
  have followed from an assumed field of view.
- Found while preparing the MS60 converter and worth keeping: stage 05 reads
  `sub-<ID>/ses-<N>/anat/sub-<ID>_ses-<N>_<modality>.nii.gz` with the
  pipeline's own modality names (`t1`, `t1c`, `t2`, `t2fl`), **not** BIDS
  suffixes; and a `*-T1.nii` glob matches `<n>-LesionSeg-T1.nii`, which sorts
  first — same grid, same header, so the substitution would be invisible.

- **Blockers:** none. **Next step:** the logged timing run — `tool_matrix.csv`
  still has an empty `seconds` column on all 60 rows while §3.2 quotes
  per-volume costs as measured and §4.3 cannot be written. Then the sweep over
  the four arms. Open: **KI-101**, the unmarked post-contrast T1 that costs the
  clinical GBM arm 22 subjects.

## 2026-12-21 (sample selection — and §3.1 does not fit the data)

- **Done:** `select_sample.py` + 12 tests. Kate chose the stratum: **2D versus 3D
  acquisition**. The kind is read from `MRAcquisitionType` (0018,0023) with a 3 mm
  slice-thickness fallback, for the **reference modality only** (t1c / t1) — the tag is
  per series, and a subject can hold a 2D FLAIR beside a 3D T1. Confirmed on
  UPENN-GBM-00001: its `t2_Flair_axial` is 2D while its t1c is 3D, so classifying by
  "the first DICOM found" would have filed it in the wrong stratum.
  Modality detection reuses stage 01's `ModalityDetector`, not a second classifier.
- **Manifest** (seed 20261221, 31 rows):
  `/home/ubuntu/ss_experiment/sample/sample_manifest.csv`, outside git.

  | dataset | selected | 2D | 3D | unresolved | pool |
  |---|---|---|---|---|---|
  | UPENN-GBM | 4 | 0 | 4 | 0 | 4 |
  | clinical-GBM | 24 | 1 | 23 | 9 | 186 |
  | MosMed-MS | 0 | - | - | 3 | 3 |
  | clinical-MS (SibBMS) | 3 | 1 | 2 | 0 | 3 |

- **§3.1 promises 20-30 subjects per dataset and only one arm can deliver it.**
  Locally UPENN-GBM holds 4 subjects, MosMed 3, SibBMS 3. Only clinical GBM (186) is
  large enough. Either the promise shrinks to what exists, or data arrives.
- **MosMed carries no series text at all** — neither `SeriesDescription` nor
  `ProtocolName` — so `detect_modality` returns None for every series and the dataset
  cannot be sampled. TR/TE are present and plausible (997.5/12.0, 6952/105), so a
  technical-parameter fallback could classify it, but that is a change to stage 01,
  i.e. production code, and it was not made under a research task. Measured on
  `detect_modality`, not on a full stage 01 run.
- **The 2D stratum is nearly empty on glioblastoma**: 1 of 186 clinical GBM subjects has
  a 2D t1c (9 unresolved). That is not a sampling failure — it is what the cohort is.
  The 2D registration problem (KI-062) was seen on MS sessions, and MS is exactly the
  arm with no usable dataset, so the stratum that matters most is the one we can
  currently fill least.
- **Two bugs found by running it, neither visible to the tests as first written.**
  (a) `_detector()` needed BOTH the repository root and `scripts/` on `sys.path`,
  because stage 01 imports `scripts.performance_monitor` while the
  `scripts/metadata_extractor.py` it pulls in imports a bare `performance_monitor`;
  the first fix cured one line of the chain and the run died on the next. The test now
  loads the detector in a subprocess under `python -I`, because `tests/conftest.py`
  puts both paths on `sys.path` and an in-process test therefore cannot see this class
  of failure at all. (b) `split_validation({})` raised `max() iterable argument is
  empty`, so MosMed's unclassifiable subjects discarded the two datasets already
  surveyed; an empty sample is now two empty splits.
- **Answered the same day: `data/NSK` is glioblastoma** (Kate), now written into
  `docs/pmi_test_data.md` so the next person does not have to ask. The clinical MS arm
  therefore cannot be filled from this machine at all.
- **This manifest is a local dry run, not the sample.** The full datasets live on
  barguzin; the draw will be repeated there, with the same script and seed, against
  complete pools. What the local run established is the method and two bugs in it — the
  numbers above describe this machine's partial copies, not the cohorts.
- **Next step on barguzin, in order:** redraw the sample (`select_sample.py`, same
  seed), then the logged timing run, then the four-dataset sweep. Two cautions carried
  over: the stack there must come up only with `docker-compose.barguzin.yml`, and
  barguzin has none of this branch deployed yet.

## 2026-12-21 (tool set closed at five — Kate's decision)

- **Done:** BrainMaGe and SAM excluded; paper §3.2 (EN+RU), the literature review's
  coverage table and contribution statement, and the plan's status table all say so with
  the reason. No wrapper, no stub, no microservice — Phase C is dropped, not deferred.
- **Why BrainMaGe goes, in order of weight.** (1) Methodological: the quantity it is
  specialised for is accuracy against expert reference masks, and this study has none —
  a reimplemented BrainMaGe could only be scored on the same reference-free metrics as
  everything else, so the row could not show what the method is good at. (2) Practical:
  the released stack pins Python 3.6.10 and PyTorch 1.5.1 built against CUDA 9.2, last
  commit 2022-08-02. CUDA 9.2 tops out at compute capability 7.0; `nvidia-smi` here
  reports **12.0** (RTX 5070 Ti Laptop), so the published GPU path cannot run at all, and
  the authors call their CPU path untested. (3) Neither escape hatch works: the repo's
  Dockerfile is `FROM continuumio/miniconda` and rebuilds the same 2020 conda env (and
  needs `git lfs pull` first, while `requirements.yml` carries a hardcoded `prefix:` to a
  developer's home directory), and `openvino/` is a conversion/benchmark study on a
  separate branch — no committed IR, legacy `openvino.inference_engine` API, fixed 128³
  input, no single-volume command, and its own README warns accuracy may fail.
- **Not attempted, and the paper says so.** We did not try to build it, so nothing in the
  text claims a failed run. The exclusion rests on the published pins, which are checkable
  by anyone.
- **SAM** goes for an unrelated reason: per-slice prompting plus 3D reassembly is a
  research contribution, not a wrapper.
- **Where this leaves the paper.** Tool set final: bet, hdbet, synthstrip, deepbet,
  mni_mask (baseline). The saved tool matrix already covers exactly these five over 12
  dropbox_33 subjects, so the matrix is no longer waiting on anything.
- **Two holes found while checking that.** (a) `tool_matrix.csv` has a `seconds` column
  that is **empty on all 60 rows** — not zero, absent — because the CSV was rebuilt with
  `--metrics-only`. Paper §3.2 nonetheless states per-volume costs as "measured", and
  §4.3 (performance vs quality) cannot be written from this data at all. A fresh logged
  run is the only fix. (b) §4 refers to `report.py`, which does not exist; the analysis
  script is `analyze_matrix.py`.
- **The calibration is now reproducible from the repository.**
  `author_metrics.py` recomputes every figure §3.7 cites and prints them next to the
  published values; five unit tests cover the pure functions, including the one
  subtlety that bites — sensitivity counts per (subject, tool), never per image, because
  a tool can fail on one modality of four. Verified: 1488/2440 clean pairs,
  1385-2238 ml, old rule 40/48 at 57.5 % of controls, new rule 48/48 at 0 %. The CSVs
  live at `/home/ubuntu/ss_experiment/author_metrics/` with a `SHA256SUMS`, outside git —
  they carry subject-level identifiers of a private cohort.
- **Next step:** the benchmark run itself. All four datasets of §3.1 are present locally
  (`data/MosMed` 3.1G, `data/MS_5` 4.8G, `data/NSK` 13G, `data/SibBMS` 18G,
  `data/UPENN-GBM` 993M, `data/dropbox_33` 19G, `data/clinical_dicom` 19G), so §4 is
  blocked by neither data nor tooling — only by merging main into v2 first (343 commits;
  stage 05 registration changed on main in `8d68bae`, so `prepare_data.py` output is not
  comparable with the existing matrix until then). **The MS arm has no data at all yet,
  and it is the paper's headline contribution.**

## 2026-12-21 (gate recalibration on 610 subjects — Kate approved the numbers)

- **Done:** review gates re-derived from the MGMT author's cohort and applied.
  `DEFAULT_REVIEW_MIN_ML` 900 → 1200, `DEFAULT_REVIEW_MAX_ML` 2000 → 2400,
  `DEFAULT_REVIEW_MAX_EDGE_TOUCH` 0.05 → 0.005. Three new regression tests pin
  each change, the calibration comment in `validation.py` carries the evidence,
  and paper §3.7 (EN+RU) is written.
- **The data.** Three CSVs received 2026-12-15: 610 subjects (363 private — the
  same clinical cohort we hold locally, 247 UPENN-GBM) × 4 modalities × 4 tools
  (BET, DeepBET, HD-BET, SynthStrip) = 9760 masks in MNI152 1 mm, produced by
  the author's `STAGEA_SKULLSTRIP_v2`. Internally consistent: the `ledger_*`
  columns match the recomputed metrics on all 9760 rows.
- **Measured: the 900–2000 ml band separated almost nothing.** It fired on
  57.5 % of CENTRAL_CONTROL pairs while catching 40 of 48 catastrophes. Cause:
  the 2000 ml ceiling sat mid-distribution — median mask 1.9 l in atlas space,
  32–40 % of masks above the ceiling (SynthStrip 967 of 2440, BET 860,
  DeepBET 770, HD-BET 314). **1200–2400 ml with edge touch 0.005 dominates it
  on every axis: 48/48 catastrophes, 0 % of controls, 10.3 % of the cohort.**
  No trade-off to weigh — it is better on all three counts at once.
- **How catastrophes were labelled without a reference or visual review.** The
  file carries pairwise Dice between one tool's own masks across the four
  modalities of one subject (6 pairs). It took no part in the author's
  selection manifest, so it is the one non-circular label available —
  calibrating against the manifest would have been fitting thresholds to
  thresholds. `min pairwise Dice < 0.5` gives 48 (subject, tool) pairs.
- **What this cohort cannot calibrate, measured not assumed.** 9755 of 9760
  masks have exactly one connected component and a largest-component fraction
  of exactly 1.0 — the author's pipeline keeps the largest component, so the
  speckle and hole gates see a cleaned-up input and nothing here bears on them.
  There are no asymmetry, hole or leakage columns at all. `mask_fraction` is
  the same metric as volume (corr = 1.0000000000 in a fixed grid), so two of
  the manifest's five criteria are one criterion.
- **Worth keeping for §4.** BET is self-consistent on only 6 of 610 subjects
  under the author's settings (zero at a 0.97 cut). HD-BET fails in a way the
  volume and component gates barely see: of its 19 catastrophes the hard gates
  catch 1. Six broken subjects are absent from the 41-subject manifest
  entirely — `KA38`/HD-BET at min Dice 0.070 trips no gate at all, old or new.
- **One test fixture had to move, and it is worth knowing why.**
  `test_cascade_logs_metrics_and_accept_without_retry` is the only cascade test
  that runs on the module defaults; its `_passing_mask()` is 1000 ml, which the
  old band admitted by accident and the 1200 ml floor now flags, so the cascade
  correctly went on to the second tool. Switched to `_clean_mask()` (1331 ml).
  The neighbouring `_flagged_mask` tests were unaffected — they pass their own
  `validation` overrides, already with a 1200 ml floor.
- **Blockers:** the cohort's masks and images are not reachable
  (`/kailash-storage-2tb`), so none of this is confirmed by eye — the numbers
  rest on self-consistency alone. v2 is **343 commits behind main** (not the
  ~147 recorded in October), and `validation.py`, the cascade and the
  synthstrip / mni_mask / deepbet wrappers exist only here: `git grep` for
  validation under main's `skull_stripping/` is empty, so **production still
  strips with HD-BET and never checks the mask**.
- **Next step:** BrainMaGe probe (`--no-deps`, 30 min) — still pending from
  2026-09-15 — then the SAM decision. Kate's order of work (2026-12-21):
  finish the research for the paper first, then merge into main for
  production; no rush on production, but it is the mandatory next step once
  the research closes.

## 2026-09-15 (Phase E part 1 — deepbet)

- **Done:** `deepbet.py` wrapper, `STRIPPERS["deepbet"]`, manifest, 10 unit
  tests, one line in `web.Dockerfile`. Smoke over all 12 calibration subjects
  through the wrapper, not just the CLI.
- **Install is cheap and safe.** `pip install deepbet==1.0.2` adds only
  connected-components-3d, fill_voids, fastremap and customtkinter, and
  **does not touch the pinned torch** — verified explicitly in a throwaway
  container (2.11.0+cu128 before and after). Weights ship inside the wheel,
  so unlike HD-BET there is nothing to download at first run and no volume to
  mount.
- **Results: 12/12 accepted, no flags, leak 0.000–0.001 %, volumes
  1261–1686 ml, 2–3 s per volume on CPU.** That is the fastest tool we have —
  SynthStrip 4 s, BET 5 s, HD-BET 15 s on a GPU. Visual review over the
  skull-on volumes: all twelve clean, orbits excluded, cerebellum and
  brainstem retained. On sub-042 it correctly excludes the bright frontal
  blob that SynthStrip included (the one true-positive leak flag).
- **Two container facts worth keeping.** `python3` inside `web` is FSL's
  python, so pip installs land in `/usr/local/fsl/lib/python3.12` and console
  scripts in `/usr/local/fsl/bin` — on PATH, so `shutil.which` finds them,
  but it means every pip install mixes into FSL's environment. And the image
  has its own ENTRYPOINT: probing it needs
  `docker run --entrypoint bash ... -c`, otherwise the command is swallowed
  and the web app starts instead (cost three timed-out probes to notice).
- **Runner bug found and fixed.** `run_tool_matrix.py` wrote the CSV instead
  of merging it, so running one tool erased the other four — 48 rows lost the
  moment deepbet was appended. Recovered from the masks on disk via a new
  `--metrics-only` mode, which re-scores existing masks without stripping
  again (also what you want after changing a metric). Merge is keyed by
  (subject, session, tool) and covered by two tests.
- **Consensus with a fifth rater is measurably less biased.** HD-BET's
  leave-one-out reference was +225 ml against its own masks at four tools;
  at five it is +148 ml. Ranking: deepbet 0.962, synthstrip 0.949, hdbet
  0.947, bet 0.908, mni_mask 0.856. Pairwise agreement now puts
  deepbet–hdbet at 0.970, the highest pair in the matrix, with the three
  modern DL tools clustered above 0.94 and bet/mni_mask apart. The size bias
  is smaller but not gone — the direction of the fix is confirmed, the
  conclusion from 2026-09-09 stands.
- **Blockers:** none. Rebuild of `web` still pending for production use of
  deepbet; the benchmark runs it via pip in a throwaway container.
- **Next step:** BrainMaGe probe (`--no-deps`, 30 min) to find out whether it
  needs a separate microservice; SAM decision after that.

## 2026-09-09 (volume review band widened — Kate approved)

- **Done:** `DEFAULT_REVIEW_MIN_ML` 1000 → 900, `DEFAULT_REVIEW_MAX_ML`
  1800 → 2000. Config comment, paper 3.6 (EN+RU) and two regression tests
  updated. Asymmetry left at 0.05 — it caught BET on sub-049 (0.063), so it
  is earning its place.
- **Verified on the 48 real masks, not in theory.** Re-validating the whole
  tool matrix with the new defaults reproduces every previous verdict:
  hdbet 12/12 clean, synthstrip 11 clean + 1 true-positive leak, bet 3
  rejected + 1 asymmetry flag, mni_mask 12/12 flagged. The only change is
  that `mni_mask` now reports `MASK_LEAKAGE` alone instead of
  `MASK_VOLUME_TOO_LARGE;MASK_LEAKAGE` — detection is unchanged, one
  uninformative flag is gone.
- **Why it was worth doing:** the old ceiling sat 58 ml below the worst
  known-bad mask, so it separated nothing while standing ready to fire on a
  large head or a tumour with oedema — and since 2026-09-07 a review flag
  discards a correct mask in favour of the next tool.
- **Blockers:** none.
- **Next step:** decide whether the paper needs DSC at all. Consensus (and
  therefore Phase C) exists only to make a DSC ranking possible; failure
  rate, runtime and the reference-free metrics need no reference.

## 2026-09-09 (tool matrix — 12 subjects x 4 tools)

- **Done:** `run_tool_matrix.py` runs every stripper over identical input and
  records metrics + timing; `atlas_space.py` holds the resample shared with
  the contact sheet; `analyze_matrix.py` builds a leave-one-out STAPLE
  consensus and scores each tool on it. `make_contact_sheet.py` gained a
  `--matrix-dir --tool` mode. 27 unit tests.
- **Input** is the atlas-space skull-on volume, i.e. exactly what Stage 05
  hands its stripper. Tool parameters are read from the live
  `preprocessing_config.yaml`, not restated, so the comparison matches
  production. 48 runs, no tool crashed.

| tool | accepted | volume ml | max leak | mean s |
|---|---|---|---|---|
| hdbet | 12/12 | 1125–1677 | 0.007 % | 15.3 |
| synthstrip | 12/12 (1 flag) | 1332–1780 | 0.051 % | 4.0 |
| bet | 9/12 | 1371–2956 | 2.217 % | 5.2 |
| mni_mask | 0/12 clean | 1838 (constant) | 1.039 % | 0.5 |

- **Leakage is the metric that works, and it is now measured from both
  sides.** Correct HD-BET masks top out at 0.007 %; every known-bad
  `mni_mask` starts at 0.058 %. The 0.05 % threshold sits in that gap — it
  was a guess on 2026-09-07 and is now bracketed by real data.
- **The one SynthStrip flag is a true positive.** sub-042, 0.051 %, volume
  1453 ml (unremarkable). The contact sheet shows the mask bulging over a
  bright frontal-left blob. Volume would never have caught it; leakage did.
- **The volume review band is nearly useless in the range that matters.**
  Best good mask 1780 ml (synthstrip sub-039), worst known-bad mask 1838 ml
  (`mni_mask`, all subjects). 58 ml apart, and the 1800 ml gate sits inside
  that gap by luck rather than design. It flags nothing leakage does not
  already flag, while risking a false retry on any large head. Recommend
  widening to ~900–2000 ml and letting leakage carry the load.
- **Visual finding — the gate is a catastrophe detector, not a quality
  ranker, and now there is data.** Eight BET masks passed every gate but are
  visibly looser than HD-BET's, riding on a rim of CSF and dura. Leakage
  cannot see it: dura and CSF are not bright, and the metric counts voxels
  above the head's 99th intensity percentile. The three BET masks it did
  reject are visually catastrophic (whole scalp inside the mask), so the
  gate is doing its actual job.
- **Reference: consensus works mechanically but is not yet trustworthy.**
  Leave-one-out STAPLE gives synthstrip 0.937, hdbet 0.923, bet 0.899,
  mni_mask 0.858. The ranking is an artefact of size: each tool's reference,
  built from the other three, averages +225 ml against HD-BET's own masks
  and +3 ml against SynthStrip's. SynthStrip wins by sitting closest to the
  mean, and the mean is dragged up by the two poor tools. Pairwise agreement
  says the same thing more honestly — hdbet vs synthstrip 0.945 is by far
  the highest, and both agree with mni_mask at 0.84.
- **Consequence for the plan:** a consensus reference needs more good raters
  than we have. Phase C (BrainMaGe) and Phase E stop being optional extras
  and become prerequisites for any DSC number in the paper. Until then the
  defensible outputs are failure rate, runtime, and the reference-free
  metrics — not a DSC ranking.
- **Blockers:** none. **Next step:** Kate's call on widening the volume band,
  then Phase C to get the consensus a fourth credible rater.

## 2026-09-09 (calibration sample — dropbox_33, n=12)

- **Done:** seeded random sample of 12 dropbox_33 patients through stages
  01/03/05 with `validation.trace_dir` set (`run_cascade_sample.py`). One
  JSON trace per subject: cascade order, effective gates, every attempt with
  its metrics and decision. Experiment-only — production still logs one line.
- **Result: HD-BET accepted first try for all 12.** No tool switches, no
  review flags. Volumes 1125–1677 ml, holes 0.00 ml everywhere, LCC 1.000,
  edge-touch 0.000, asymmetry 0.001–0.045, leak 0.000–0.007 %.
- **`/dev/shm` fix confirmed (`1077c70`).** The previous run of this same
  sample had HD-BET fail on all 12 (`hdbet:strip_failed -> synthstrip:OK`);
  after `shm_size: 4g` it succeeds on all 12 under the same Stage 05
  parallelism. 15–18 s per subject on GPU.
- **Contact sheet:** `make_contact_sheet.py` renders every subject as a row
  of slices — 5 axial + mid coronal + mid sagittal — with the mask outline
  over the **skull-on** volume. Leftover skull and cut brain are invisible
  against the stripped output, which is why the background has to be the
  original anatomy. No re-run needed: `transformations/` keeps both the brain
  mask (it survives `cleanup: true`) and the T1→atlas affine, so the raw
  NIfTI resamples into atlas space in 0.4 s. Alignment verified — 0.0000 of
  the mask lands on background. Visual verdict: 12/12 correct, eyes and
  orbital fat excluded, cerebellum and brainstem kept.
- **Calibration finding — two review thresholds are too tight.** Margins from
  the worst correct mask to the gate: holes 100 %, edge-touch 100 %, leak
  86 %, but **volume review band only 6.9 %** (1677 ml observed vs 1800 ml
  gate) and **asymmetry 10.5 %** (0.045 vs 0.05). Since `d842861` review
  flags advance the cascade, a false alarm is no longer free — it throws away
  a good HD-BET mask for a worse one. Recommendation pending Kate: widen the
  review band to ~900–2000 ml and asymmetry to ~0.15 (a removed hemisphere
  scores 0.3–0.5, so the separation stays large).
- **Weakness of this calibration:** 12 positives, no negatives from real
  data. Thresholds are currently anchored on one side by correct masks and on
  the other by the two defective masks from 2026-09-07 (10.71 ml holes,
  0.63 %/0.19 % leak). Proposed fix: run the same 12 registered volumes
  through every tool (`bet`, `synthstrip`, `mni_mask`) — `mni_mask` is the
  known eye-leak case — giving real negatives from the same data. That is
  also most of Phase G/H.
- **Side finding (KI-058):** `scripts/data/templates/MNI152_T1_1mm.nii.gz`
  turned out to be a 39 KB XHTML page. `download_sri24_atlas()` writes any
  HTTP 200 body without checking it is NIfTI, and the filename comes from
  `atlas.name` while the URL is hardcoded to SRI24. Junk deleted, issue filed.
- **Blockers:** none.
- **Next step:** Kate's verdict on the contact sheet + the two thresholds,
  then the per-tool matrix on the same 12 subjects.

## 2026-09-04 (Task D follow-up — holes)
- **Done:** FSL `MNI152_T1_1mm_brain_mask` has ~11 ml enclosed cavities; NN resample onto an ANTs affine can add speckles. LCC of the foreground stays ~1.0, so the old gate accepted swiss-cheese masks. `MniMaskStripper` now `binary_fill_holes` after dilate. `mask_metrics` reports `hole_volume_ml` / `n_holes`; catastrophe if enclosed holes `> 20` ml, review if `> 2` ml. Tests: 53 passed.
- **Blockers:** none.
- **Next step:** Kate re-runs Stage 05 with `method: mni_mask` — brain envelope should be solid; log line includes `holes=… ml`. Then commit Task D + this fix together.

## 2026-09-04 (Task D)
- **Done:** `MniMaskStripper` (`strict` / `loose` ~2 mm), `STRIPPERS["mni_mask"]`, manifest, FSL `MNI152_T1_1mm_brain_mask.nii.gz` in `data/templates/` (not a threshold on the skull-on T1). Production atlas comment: already `MNI152_FSL` (Kate: keep MNI152 in prod). Tests: 48 passed in the plugin suite.
- **Blockers:** none.
- **Next step:** after Kate's check → commit Task D, then C/E (timeboxed BrainMaGe/SAM/DeepBET) or F (`prepare_data.py`).

## 2026-09-09 (Phase F — prepare_data.py)

- **Done:** `research/skull_stripping_benchmark/prepare_data.py` + 13 tests.
  Runs production Stage 05 with skull stripping off, keeps the
  registration-space output as the benchmark input. Config derived from the
  live `preprocessing_config.yaml` (not hand-written, so it cannot drift from
  the pipeline it characterises); skip-existing via `is_complete_nifti`.
- **June draft was stale in three places**, all caught by running it: Stage 05
  takes input/output *positionally* (draft used `--input-dir/--output-dir`);
  modalities come from `--lesion-type` via `lesion_types.yaml`, not the
  config's `modalities` key; there is no `--transform-dir` (derived as
  `output_dir.parent/transformations`).
- **Two more found only by the smoke run:** paths must be absolute and the
  subprocess must run from the project root, as production does — otherwise
  relative paths resolve against `scripts/` and ANTs cannot open the atlas.
- **Production fix (small, tested):** Stage 05 checked for FSL unconditionally,
  before looking at whether anything needed it. FSL serves exactly one step
  (BET); reorient is nibabel, bias correction and registration are ANTs. A run
  with skull stripping disabled was blocked by a dependency it never uses. Now
  conditional — an enabled step still requires FSL, since BET is the cascade's
  universal fallback. `requires_fsl()` + 3 tests.
- **Smoke:** sub-024 from `KA126_4/nifti`, 4 modalities, 147 s. Output
  182x218x182 (atlas geometry) with 6173 ml of non-zero tissue vs ~1400 ml for
  a brain-only mask — skull present. Verified visually as well.
- **Note for Phase G:** these skull-on volumes are exactly what was missing
  when the intensity-based leakage metric was prototyped on 2026-09-07 (every
  file under `preprocessed/` is already masked). If that metric is revisited,
  calibrate it here.
- **Blockers:** none.
- **Next step:** Phase G — metrics. Open question from 2026-09-07 still stands:
  DSC against MNI152 inverts the ranking, so the reference needs deciding
  before the four-dataset run.

## 2026-09-09 (environment)

- **Broke:** host `venv` stopped working — Ubuntu upgraded to 26.04, which ships
  Python 3.14 as the system interpreter and removed 3.12. The venv's packages
  were intact on disk but its interpreter (`/usr/bin/python3.12`) was gone.
- **Fixed:** installed `uv` (userspace, `~/.local/bin`, no sudo), pulled a
  standalone CPython 3.12.14, recreated the venv against it, reinstalled from
  `requirements.txt`. Kept the old tree as `venv_broken_py312` until the new
  one was verified, then removed it.
- **Why 3.12 rather than migrating to 3.14:** `antspyx` (ANTs bindings used by
  Stage 05 registration) is a compiled extension and the one most likely to
  lack wheels for a brand-new interpreter. It installed cleanly on 3.12.14.
  Also keeps the host in step with the containers (3.12.11).
- **Verified:** 254 tests pass (59 skull-stripping, 35 preprocessing, 160
  backend). The single failure, `test_dataset_mapping`, is the pre-existing
  stale-expectation one that also fails on clean `main`.
- **Trap recorded in CLAUDE.md:** recreating the venv with `python3 -m venv`
  now silently builds it on 3.14 and antspyx will not install. Use
  `uv venv --python 3.12`.
- **Next step:** Phase F (`prepare_data.py`) — unblocked.

## 2026-09-07 (Task A follow-up — validation made to steer)

- **Reported:** cascade never switched tools. Two defect classes seen on real
  runs: MNI masks containing the patient's eyes, and one with holes inside the
  brain. Both were accepted.
- **Root causes (three, one unreported):**
  1. Review flags were log-only. Six runs, four flags raised, zero switches —
     validation detected the defects and shipped them.
  2. Hole gate at 20 ml. The defective mask had 10.71 ml across 11 cavities.
  3. **The cascade overwrote its own input.** Stage 05 passes the same
     directory as `subject_dir` and `output_dir`, so a candidate writing to
     `output_path` destroyed the volume the next candidate had to read. Never
     fired only because nothing was ever rejected; fixing (1) would have
     activated it. The existing retry test missed it by using two different
     directories, which production never does.
- **Fixes:** candidates write to a scratch dir, only the accepted one is
  promoted (`75fa7d4`); review flags now advance the cascade while untried
  tools remain, with the flagged mask held in reserve and `retry_on_review`
  as an escape hatch (`d842861`); hole gate 20 → 2 ml, calibrated on this
  project's masks — every correct one measures 0.00 ml (`d842861`).
- **Verified on real runs:** KA123 `mni_mask` 1838 ml (eyes) → `synthstrip`
  1332 ml clean; KA126 `mni_mask` 1827 ml (eyes + 10.71 ml holes) →
  `synthstrip` 1443 ml clean; KA126_4 `hdbet` 1297 ml accepted first try, no
  wasted attempts. Visual check confirms eyes and cavities are gone, i.e. the
  switch improved the mask rather than just the metric.
- **Findings worth carrying into the benchmark:**
  - `mni_mask` leaks onto eyes because registration is **Rigid (6 DOF)** — an
    atlas mask cannot fit a head it was not scaled to. Not a bug in the
    wrapper; a limit of the approach under the production registration.
  - **MNI as pseudo-GT is unreliable here.** Dice against
    `MNI152_T1_1mm_brain_mask`: correct HD-BET masks 0.84–0.87, the defective
    MNI mask 0.997. The spec's DSC-vs-atlas metric would rank the broken mask
    first. Needs rethinking before Phase 5.
  - An intensity-based leakage metric was prototyped and **rejected**: skull
    and scalp are tissue, not air, so "background inside the mask" does not
    separate the classes (defective 0.00 % air vs correct 2.47 %). The volume
    review flag covers the case for now.
- **Not done:** leakage metric (deferred — the volume flag already routes both
  reported cases, and calibration needs volumes that still have skull; every
  `preprocessed` file is already masked).
- **Blockers:** none.
- **Next step:** Task C (BrainMaGe) or F (`prepare_data.py`), per Kate.

## 2026-09-04 (Task B)
- **Done:** SynthStrip plugin: `synthstrip.py`, `STRIPPERS["synthstrip"]`, manifest `services/skull-stripping/synthstrip/manifest.yaml`. CLI: `mri_synthstrip -i -o -m`, optional `-b` from `tool_params.border`. `uses_gpu = False` (does not take the HD-BET pool). Official CLI also has `-g/--gpu` — not wired. Production config unchanged (hdbet → bet). Tests: `test_synthstrip.py` + cascade/GPU still green.
- **Install smoke:** On the **host venv** `pip install surfa` still fails without `sudo python3-dev`. Stage 05 does **not** use that venv: the web image already ships FreeSurfer `mri_synthstrip` (`FREESURFER_HOME=/opt/freesurfer`, weights in `models/synthstrip.1.pt`). `shutil.which` inside the container returns `/opt/freesurfer/bin/mri_synthstrip`. `--help` matches our flags (`-i/-o/-m/-b/-g/--no-csf/--model`). A synthetic 64³ cube crashed inside SynthStrip's CC step (not a brain); real Stage 05 T1 is the smoke. Host venv `is_available()` remains False.
- **Blockers:** none for Stage 05 (FreeSurfer CLI in the web image). Host venv still has no `mri_synthstrip`.
- **Next step:** Task D (MNI baseline, no extra install).

## 2026-09-04 (evening)
- **Done:** Task A — cascade + two-tier mask validation. `validation.py` (`mask_metrics`, catastrophe vs review flags, speckle drop `< 1 ml`). `build_cascade_order` / `try_stripper`; `process_subject_skull_stripping` retries only on hard fail; GPU slot released before CPU BET. Production config: `validation: {}`, cascade omitted (= hdbet → bet). Paper §3.6 EN+RU filled with the gate design (no numbers yet). Tests: 32 passed (`test_validation`, `test_cascade`, GPU pool/dispatch).
- **Not done:** none for Task A.
- **Blockers:** none.
- **Next step:** Task B SynthStrip.

## 2026-09-04
- **Done:** Reconnected onto `origin/main` as `feat/skull-stripping-research-v2` (docs cherry-picked; June BET-only plugin dropped). Executable plan rewritten: [2026-09-04-skull-stripping-research.md](../../docs/superpowers/plans/2026-09-04-skull-stripping-research.md). June plan frozen.
- **On main already:** SkullStripperBase, BET, HD-BET 2.x, dispatcher fallback, GPU pool, production `method: hdbet`.
- **Still to do:** cascade + mask validation, SynthStrip / BrainMaGe / MNI / SAM / DeepBET, benchmark harness, paper fill.
- **Blockers:** none for Task A (cascade). MosMed + clinical sets needed later for the full CSV.
- **Next step:** Task A — cascade + `validation.py` without breaking the GPU pool.

## 2026-06-16
- **Done:** Scaffolding created (research dir, requirements, paper skeleton dirs).
- **Blockers:** none.
- **Next step:** implement plugin architecture (SkullStripperBase + BET refactor).
