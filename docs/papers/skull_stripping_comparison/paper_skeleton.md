# Comparative Evaluation of Skull-Stripping Tools for a Heterogeneous Clinical MRI Pipeline

> Status: skeleton. `<<...>>` markers are placeholders filled from benchmark results.

> Bilingual: keep this EN skeleton and `paper_skeleton_ru.md` (RU) in sync as results arrive.

## Abstract
<<One paragraph: motivation, 8 tools, 4 datasets (GBM + MS), key finding, 2 winners.>>

## 1. Introduction
- Clinical context: automated brain-lesion diagnosis pipeline (GBM + MS), multi-center.
- Problem: skull stripping currently FSL BET, chosen empirically; may not generalize, and
  prior art ranks strippers on glioma (Thakur 2020) but not on MS or a combined clinical cohort,
  and never *selects* among competing tools.
- Contributions:
  (1) a **lesion-type-aware selection component** for skull stripping built as a
      **cascade of validated stripper agents** (fault-tolerant: unavailable/invalid → next agent;
      mask-integrity validation gates each step) — MAS-ready, reusable (the headline
      contribution). Selection here is made on a feature known **before** the run: lesion type,
      two or three values, a lookup table in the manifest. Routing each subject by the
      characteristics of **its own image** is not claimed in this work — its feasibility is
      examined in §4.8 and the router itself is deferred;
  (2) the first **combined GBM + MS** comparison on a **heterogeneous clinical multi-center**
      cohort, including the under-studied MS arm;
  (3) a **cost/quality** analysis (GPU DL tools vs a dilated atlas mask) for production deployment;
  (4) evidence-based selection of production tools, reported with **worst-case** robustness, not
      only mean DSC.

## 2. Related Work
<<Prose from `literature_review.md`. Structure:
  - Individual tools: FSL BET (Smith 2002), HD-BET (Isensee 2019), SynthStrip (Hoopes 2022),
    deepbet (Fisch 2024, T1-only), SAM-based (2023), BrainMaGe (Thakur 2020).
  - Comparison benchmarks: Thakur 2020 (glioma, nearest competitor), pediatric T2 (2025),
    purely-synthetic (2025); context: "is brain extraction still necessary?" (2022).
  - MAS / agentic: NeuroAgent (2026), Training-Free Agentic Neuro-Radiology (2026),
    Virtual Neuroscientist (2026), co-evolving agentic (2025), mAIstro.
  Position vs each: we add MS + combined cohort + per-cohort *selection* + MAS; agentic systems
  invoke a *fixed* stripper, we *select* among competitors with validated fallback.>>

## 3. Methods
### 3.1 Datasets

| Dataset | Type | Access | Pool | Sample (2D/3D) | val/test |
|---|---|---|---|---|---|
| UPENN-GBM | Glioblastoma | Open | 207 | 24 (12/12) | 4/20 |
| Proprietary clinical GBM | Glioblastoma | Closed | 342 | 24 (7/17) | 4/20 |
| MosMed Sclerosis | MS | Open | 43 | 24 (15/9) | 5/19 |
| Proprietary clinical MS (SibBMS) | MS | Closed | 82 | 24 (12/12) | 4/20 |

96 subjects in total. The sample is stratified by the acquisition kind of the
reference modality — 2D against 3D — because that is the axis along which the
tools diverge: a thin 2D slab is poorly conditioned for registration to a 1 mm
atlas. Split 20% validation / 80% test at subject level. The whole sample was
drawn in a single run of `select_sample.py` with seed 20261221 and is
reproducible from the repository. The draw was redone on 2026-12-28, after
post-contrast T1 detection returned 19 subjects to the pool (below): the seed is
the same, but the clinical GBM pool is not, and `random.sample` over a longer
list picks differently. Eleven of that arm's 24 subjects changed; the other
three arms are identical subject for subject. This is a property of any
stratified draw — reproducibility rests on the pair (seed, pool), not on the
seed alone.

**The 2D stratum of the clinical GBM arm is seven subjects, and the draw took
all seven.** The pool of 342 holds no more (332 are 3D). Any claim in §4 about
how the tools behave on 2D glioblastoma data rests on those seven observations;
in the other three arms both strata are populated.

**Unclassified subjects** — 3 of 342, 5 of 43, 1 of 82 — are those for which no
reference modality was found. None was excluded on image quality.

The clinical GBM arm held 22 of them, and the cause turned out to be fixable: a
post-contrast T1 is present but carries neither a marker in its description nor
a `ContrastBolusAgent`, and differs from the pre-contrast series only in
acquisition time. The one signal left is acquisition order, and reading it is a
**session-level** decision, not a per-series one: it needs every T1 of one study
at once. The rule promotes the last T1 to t1c when the session holds no t1c, two
or more T1 series, a known time on each, and at least eight minutes between the
first and the last. Nineteen of the 22 came back. All 19 landed in the 3D
stratum, because the post-contrast series *is* the thin 3D volume while the
pre-contrast one is a thick 2D slab (`T1W_FFE` 5 mm then `sT1W_3D_TFE` 1 mm).
That is why this arm's 2D stratum is still seven subjects: the pool grew along
one stratum only.

The remaining three: two carry no T1 series at all, so there is nothing to
promote; the third is a genuine pair four minutes apart, which the threshold
deliberately does not catch. The two errors do not cost the same. A missed
promotion is loud — the study fails completeness and a person sees it. A false
promotion is silent — a non-contrast T1 becomes glioblastoma's reference
modality and segmentation runs on it without a sign. The rule must fail towards
missing.

**The effect on the sample is smaller than the effect on the pool.** Of the 19
subjects returned, one was drawn. The other ten newcomers are 3D subjects that
were already eligible and were reshuffled in by the longer list. The fix changes
who *can* be measured — 320 classifiable subjects of 342 became 339 — rather
than the contents of this particular sample.

**The open MS arm exists only because of a fix to modality detection.** No
MosMed series carries `ProtocolName` or `SeriesDescription`, while
`MRAcquisitionType`, slice thickness, TR and TE are present throughout. A
TR/TE fallback was already in the pipeline and written for exactly this case,
but was unreachable behind an early return; removing it took the arm from zero
subjects with a reference modality to 38 of 43. That required replacing one
safeguard with another: with no description, the text-based rejection of
non-brain series stops working too, and MS patients are routinely imaged head
and cervical spine in one study. An allowlist on `BodyPartExamined` rejected 60
series — 32 `CSPINE` and 28 `VERTEBRALCRANIUM`; a blocklist would not have
contained the second value.

**Three further public MS datasets were examined and not used**, each for its
own reason. We report this as an observation about the fitness of open data for
the skull-stripping task specifically:

- **MSLesSeg** (75 subjects) and **Shifts MS** (52 labelled, 186 unlabelled)
  are distributed **already skull-stripped**. Shifts states this in the
  README shipped with it; MSLesSeg is additionally on a 182 × 218 × 182 grid,
  i.e. in MNI152 1 mm space. There is nothing left to strip.
- **MS60** (60 subjects) carries a full head but **carries no geometry**:
  `qform_code` and `sform_code` are zero on all 60 volumes, which in the NIfTI
  standard means no spatial information is stated. The dataset's supplement
  gives slice thickness but not in-plane resolution, and the scans come from
  twenty centres, so no single value exists to assume. Atlas registration and
  brain volume in millilitres (§3.3) would then follow from an assumed field of
  view, quadratically so.

- Inputs: NIfTI after MNI152 registration, before skull stripping (see 3.5).

### 3.2 Tools
<<Table: tool, year, type, install, tuned params. From manifests.>>

Implemented as of 2026-09-15: BET (FSL), HD-BET, SynthStrip, deepbet, MNI mask
(strict and loose — a baseline rather than a competitor). deepbet is the only
learned tool whose weights ship inside its wheel; the others download or mount
them.

**Cost per volume** was measured on 2026-12-28 over twelve dropbox_33 subjects
in atlas space, one run per (tool, subject) pair, on an RTX 5070 Ti Laptop:

| Tool | Median | Range | Spread | Device |
|---|---|---|---|---|
| MNI mask | 0.5 s | 0.5–0.6 | 1.2× | CPU |
| deepbet | 2.9 s | 2.3–4.4 | 1.9× | CPU |
| BET | 4.2 s | **2.4–11.8** | **4.9×** | CPU |
| SynthStrip | 4.6 s | 4.4–6.0 | 1.4× | CPU |
| HD-BET | 41.4 s | 41.1–45.7 | 1.1× | GPU |

The measurement includes process start and model load, because stage 05 invokes
each tool as one subprocess per volume: this is the cost the pipeline pays, not
a steady-state cost.

**HD-BET's cost is almost entirely test-time augmentation.** Phase breakdown on
one volume: model load 1.0 s, prediction 38.3 s, mask application 0.2 s. With
TTA off the prediction takes 7.0 s — 5.4× less. Mask disagreement was measured
on all twelve subjects: Dice from 0.99675 to 0.99810, median 0.99733, volume
within −6.15 to +5.69 ml, and no validation verdict moved. The volume delta is
symmetric, i.e. a boundary shift rather than systematic under- or
over-stripping. Which of the two is more nearly correct is not decided by this
data: there are no reference masks (§3.3), and TTA earns its keep on rare hard
cases that twelve clean subjects need not contain. On that evidence TTA is off
on both working machines (KI-102), and the §3.2 costs describe the TTA
configuration. nnU-Net's worker count, against
our first hypothesis, costs nothing: four preprocessing and eight export workers
instead of one gave the same time within noise (38.7 against 39.5 s), so the
October 2026 move to a single-worker runner for memory (5.1 GB down to ~2 GB)
was indeed free of a speed penalty, exactly as it claimed.

A September measurement of the same tool on the same subject gave 15 s, and the
gap to today's 41 s is not explained by the code: HD-BET 2.0.1, nnunetv2 2.9.0
and torch 2.11.0+cu128 are identical across both images, the TTA flag is derived
identically on both call paths, and within one configuration the tool is
bit-reproducible (two runs, same SHA-256). The September value is therefore not
used in the comparison, and cost is quoted from the 2026-12-28 measurement.

**BET is the only tool with a wide spread**, and the spread is not noise: the
eight runs that passed validation fell within 2.4–4.8 s, while the four rejected
or flagged ones took 5.8–11.8 s, with no overlap. The measurement was repeated
three months apart in different images — same split, same subjects. The volumes
explain it: the slowest runs produced masks of 2956 and 1946 ml against a normal
~1500, i.e. BET kept skull and neck, and the larger the region it grows, the
longer it computes. Cost and error share one cause. On twelve subjects of one
cohort this is an observation rather than a result; it is to be tested on the
full §3.1 sample.

Two further candidates were considered and excluded, and the reasons differ.

**BrainMaGe** (Thakur et al. 2020) is the nearest prior art for the GBM arm and was
planned as a candidate. Its released implementation pins Python 3.6.10 and PyTorch 1.5.1
built against CUDA 9.2, unchanged since the repository's last commit in August 2022; a
CUDA 9.2 build supports compute capability up to 7.0 and therefore cannot execute on
Blackwell-class hardware (compute capability 12.0). The authors describe their CPU path
as untested, the repository's Dockerfile rebuilds the same 2020 conda environment rather
than avoiding it, and the `openvino/` directory is a conversion and benchmarking study:
it ships no converted model, documents no single-volume inference command, and carries
its authors' own note that accuracy may fail. We did not attempt a reimplementation, and
the reason is methodological rather than practical: the quantity BrainMaGe is specialised
for is accuracy against expert reference masks, and this study has none (§3.3), so a
reimplemented BrainMaGe could only be scored on the same reference-free metrics as every
other tool — days of work for a row that cannot show what the method is good at. That the
nearest competitor's released code no longer runs on current hardware is itself a
reproducibility observation, and we report it as one.

**SAM-based prompting** was excluded for an unrelated reason: a 2D promptable model needs
per-slice prompting and 3D reassembly, which is a research contribution in its own right
rather than a wrapper around a released tool.

The comparison therefore covers five strippers plus the atlas baseline.

### 3.3 Metrics
- Quality: DSC, HD95, over-stripping rate, leakage rate, brain volume (ml) vs MNI152
  pseudo-GT. Qualitative 1–3 visual scale on 5–10 subjects/dataset.
- Performance: time (s/vol), RAM peak (GB), VRAM peak (GB), reproducibility (DSC of
  two identical runs).

### 3.4 Statistical Analysis
<<Test hierarchy: normality → ANOVA/Kruskal-Wallis → Bonferroni → effect size →
Friedman. Research questions table.>>

### 3.5 Preprocessing and Hardware
- Stages 1–4 via `prepare_data.py`, `skull_stripping: disabled`, bias correction
  registration-only; benchmark input is the registration-space image.
- Atlas: MNI152 for all datasets. Production Stage 05 already uses `atlas.name: MNI152_FSL`
  (not SRI24). The `mni_mask` plugin (strict / ~2 mm loose) is the cheap atlas baseline
  in that same space.
- Hardware: NVIDIA RTX 5070 12GB VRAM.

### 3.6 Runtime cascade and mask-integrity gate (ADD-2)

Implemented 2026-09-04 in Stage 05 (`scripts/preprocessing_steps/skull_stripping/`).
The production chain, when `cascade` is omitted, is **`method` then `fallback_method`**
— currently HD-BET → BET. A second GPU stripper is not on the clinical path: a false
retry already pays for a full HD-BET (TTA) run.

The mask check is **two-tier**, so GBM mass effect and HD-BET speckle do not inflate
runtime. Textbook adult windows are **review signals** rather than catastrophe gates —
but review is not inert: a flagged mask advances the cascade while untried tools remain
(revised 2026-09-07, see below). MNI leakage is a warning in the benchmark (Task D), not
a Stage 05 gate — atlas ≠ GT under mass effect.

| Layer | Checks | Effect |
|---|---|---|
| Catastrophe | volume 300–2500 ml; dominant component ≥ 0.70 after dropping islands `< 1 ml`; enclosed hole volume `> 2` ml; empty/missing file | `valid=False` → try next stripper |
| Review | volume 1200–2400 ml; LCC ≥ 0.95; FOV `edge_touch_ratio` `> 0.005`; enclosed holes `> 0.5` ml; left/right `asymmetry` `> 0.05`; intensity `leak_fraction` `> 0.05 %` | try the next tool if one is untried; otherwise keep the mask and log `review_flags` |
| Atlas (later) | MNI loose / very-loose outside-ratio | benchmark QA, not runtime retry |

**Revision after the first production runs (2026-09-07).** As first written, review flags
were log-only. Over six runs the gate raised four flags and switched tools zero times: it
detected the defects and shipped them anyway — MNI masks containing the patient's eyes
(1838 ml, volume flag) and one with 10.71 ml of holes across 11 cavities (under the
original 20 ml catastrophe threshold). Three changes followed:

1. Review flags now advance the cascade while untried tools remain. The flagged mask is
   held in reserve and used only if nothing cleaner appears — a flagged mask still beats
   no mask. When every candidate is flagged, the earliest wins, since cascade order is
   the operator's stated preference. `validation.retry_on_review: false` restores the
   log-only behaviour.
2. The enclosed-hole catastrophe gate drops 20 ml → 2 ml. Calibration on this project's
   masks: every correct mask measures exactly 0.00 ml of enclosed holes, and cavities
   inside a brain mask are swiss cheese rather than anatomy (ventricles belong to the
   mask as 1s), so no legitimate middle ground needed protecting.
3. Candidates now write to a scratch directory and only the accepted mask is promoted.
   Stage 05 passes one directory as both `subject_dir` and `output_dir`, so a rejected
   candidate had been overwriting the very volume the next candidate must read; a retry
   would have skull-stripped an already-stripped image. Latent until (1) made retries
   possible.

Effect on the same subjects: `mni_mask` 1838 ml (eyes) → `synthstrip` 1332 ml clean;
`mni_mask` 1827 ml (eyes + holes) → `synthstrip` 1443 ml clean; a clean HD-BET mask
(1297 ml) is still accepted on the first attempt, so the gate costs nothing when the
first tool is right.

`validation.fail_closed: false` demotes volume/LCC/hole catastrophe to flags (empty/missing
still fail — the mask cannot be applied). Metrics live in `mask_metrics()` (volume, LCC,
edge-touch, bbox fill, enclosed hole volume, left/right asymmetry about the mid-sagittal
plane in atlas space, and intensity leakage — the share of mask voxels above the head's
99th intensity percentile, which is where skull and scalp fat sit on T1). Tune via `params.validation`; if a plausible tumour mask trips
a gate, loosen the numbers rather than deleting the check.

**Calibration on a random sample (2026-09-09, dropbox_33, n = 12).** Twelve seeded-random
patients were run through the production cascade with a per-subject JSON trace recording
the cascade order, the effective gates, and every attempt with its metrics and decision.
HD-BET was accepted on the first attempt for all twelve: no switches, no flags. Visual
review against the **skull-on** volume (mask outline over the original anatomy — the
stripped output cannot show leftover skull or removed brain) confirmed all twelve are
correct, with orbital contents excluded and cerebellum and brainstem retained.

The value of the sample is the distance between correct masks and the gates:

| Gate | Worst correct mask | Threshold | Margin |
|---|---|---|---|
| enclosed holes | 0.00 ml | 0.5 ml | 100 % |
| FOV edge touch | 0.000 | 0.005 | 100 % |
| intensity leakage | 0.007 % | 0.05 % | 86 % |
| volume, review band | 1677 ml | 1800 ml (as gated then) | **6.9 %** |
| left/right asymmetry | 0.045 | 0.05 | **10.5 %** |

Holes, edge touch and leakage are far from firing on a correct mask, which is what a gate
should look like. The volume band and the asymmetry gate are not: on twelve subjects from
a single site one mask already sits within 7 % of a threshold. Because review flags now
advance the cascade, a false alarm is no longer free — it discards a correct HD-BET mask
in favour of whatever comes next. Both were inherited defaults rather than measured
values. The volume band stopped being one in two steps: widened to 900–2000 ml on
2026-09-09 once the tool matrix supplied the other side of the measurement, then measured
on 610 subjects and reset to 1200–2400 ml (§3.7). The asymmetry gate is still inherited
and still needs widening: a removed hemisphere scores 0.3–0.5, so a gate at 0.15 keeps
the separation while leaving room for genuine pathological asymmetry.

The sample carries one structural weakness worth stating: it contains twelve positives and
no negatives. Thresholds are anchored from below by correct masks and from above only by
the two defective masks of 2026-09-07. Real negatives from the same data — the same twelve
volumes stripped by every tool, `mni_mask` being the known eye-leak case — are needed
before the numbers can be called measured rather than argued.

<<Once the four-dataset run exists: fraction of subjects that retried BET, review-flag
histogram, false-retry notes from KR visual QA.>>

### 3.7 Gate recalibration on a 610-subject cohort

The negatives the twelve-subject sample lacked arrived from outside it. The author of the
MGMT classifier supplied reference-free mask metrics for **610 subjects** (363 from the
private clinical cohort this project also holds, 247 from UPENN-GBM) × 4 modalities ×
4 tools = **9760 masks**, all resampled to MNI152 1 mm. Two limits come with them: the
masks themselves are not available, only the metrics, and the masks are post-processed —
9755 of 9760 have exactly one connected component and a largest-component fraction of
exactly 1.0 — so this cohort can say nothing about the component and hole gates.

What it does carry is a label independent of every gate under test: pairwise Dice between
one tool's *own* masks across the four modalities of one subject. A tool whose T1 and T2
masks of the same head agree at Dice 0.07 is wrong on at least one of them, and that
statement needs neither a reference mask nor visual review. Taking `min pairwise
Dice < 0.5` as a catastrophe yields 48 (subject, tool) pairs. The cohort also arrived with
a 41-subject selection manifest; it was deliberately *not* used for calibration, because it
nominated subjects by threshold and fitting thresholds to it would have been circular.

Scored over all 9760 masks, the 900–2000 ml band fired on 57.5 % of the manifest's
CENTRAL_CONTROL pairs while catching 40 of the 48 catastrophes — it separated almost
nothing, because the 2000 ml ceiling sat mid-distribution: the median mask measures 1.9 l
in atlas space and 32–40 % of masks exceed the ceiling. Read off the self-consistent
subset instead (1488 of 2440 pairs at mean pairwise Dice ≥ 0.95), the band is 1385–2238 ml
between the 0.5th and 99.5th percentiles. The rule adopted — 1200–2400 ml with the
FOV edge-touch ceiling lowered from 0.05 to 0.005 — dominates the previous one on every
axis measured:

| Rule | Catastrophes caught | Control pairs touched | Cohort flagged |
|---|---|---|---|
| 900–2000 ml, edge touch 0.05 | 40/48 | 57.5 % | 52.3 % |
| **1200–2400 ml, edge touch 0.005** | **48/48** | **0 %** | **10.3 %** |

Every figure above is recomputed by
`research/skull_stripping_benchmark/author_metrics.py` from the three CSVs, which are kept
outside the repository because they carry subject-level identifiers of a private cohort.

The widening is not a loosening: catastrophes are extreme (34 ml, 98 ml, 179 ml), so the
band catches them from any plausible width, and every millilitre of narrowing buys only
false alarms. The old edge-touch ceiling of 0.05 fired on 0.1 % of 9760 masks — a gate
that never fires — while real leaks on this cohort live at 0.002–0.005.

Three caveats travel with these numbers. The catastrophe set (n=48) and the control set
(n=40 pairs) are both small. Both cohorts are glioblastoma, so nothing here is validated
for multiple sclerosis. And the tool configurations are the author's rather than this
project's: under them BET is self-consistent on only 6 of 610 subjects, and HD-BET fails
in a way volume and component gates barely see — the catastrophe gates catch 1 of its 19.

## 4. Results
### 4.1 Per-tool quality (table) <<auto from analyze_matrix.py>>
### 4.2 Tool × dataset interaction (heatmap) <<dsc_heatmap_tool_x_dataset.png>>
### 4.3 Performance vs quality trade-off <<performance_scatter.png>>
<<Axes: cost per volume (§3.2) against DSC to the leave-one-out consensus
(`consensus_dsc.csv`). Test §3.2's observation on the full sample: for BET,
run time separates passing from failing masks with no overlap.>>
### 4.4 Leakage / over-stripping <<leakage_comparison.png>>
### 4.5 Qualitative examples <<visual_examples/>>
### 4.6 Statistical tests <<from statistical_analysis.ipynb>>
### 4.7 Agent-selection experiment (ADD-3) <<routed vs fixed; selection_experiment.csv>>
### 4.8 Characteristic → tool analysis (ADD-5) <<which characteristics matter>>

## 5. Discussion
- Limitations: atlas pseudo-GT imperfect under GBM mass effect; runtime validation
  therefore uses morphology/volume catastrophe, not DSC vs MNI.
- **Measured: DSC against the MNI152 brain mask inverts the ranking.** On our runs a
  mask containing the patient's eyes scores 0.997 against
  `MNI152_T1_1mm_brain_mask`, while correct HD-BET masks score 0.84–0.87 — the atlas
  metric would place the broken mask first. This is not mass effect alone: the atlas
  mask *is* the defective mask, since production registration is rigid (6 DOF) and an
  atlas mask cannot fit a head it was never scaled to. Any atlas-referenced DSC in §4
  needs a different reference (consensus mask, visual scoring, or an affine/nonlinear
  arm used for the benchmark only).
- **`mni_mask` is a baseline, not a production candidate.** Its leakage onto orbital
  structures is a property of applying an unscaled atlas mask under rigid registration,
  not a defect of the wrapper — worth stating explicitly so the comparison is read as a
  statement about the approach rather than the implementation.
- An intensity-based leakage metric ("background voxels inside the mask") was prototyped
  and rejected: skull and scalp are tissue, so the measure runs backwards — 0.00% air
  inside the defective mask against 2.47% inside a correct one.
- MAS implications: manifests, cascade of validated agents (unavailable/invalid → next),
  cascade priority, lesion-type preference. Integrity gate ≠ quality ranking.
- Production cascade today is HD-BET → BET only; SynthStrip/SAM join via config after
  their wrappers exist, not as a default GPU retry.
- Recommended 2 production winners + parameters.

## 6. Conclusion
<<Two winners, when to use which.>>

**Next step: runtime selection from image characteristics.** This work routes by lesion
type, a coarse feature but one known in advance. §4.8 asks whether there is signal in the
characteristics of the image itself (the eight stage 04 quality metrics, acquisition kind,
lesion type) — that is, whether the winning tool is predictable per patient. A positive
answer makes a learned router worth building; it is not built on the §3.1 sample, because 96
observations against ten features would overfit, and such a router needs an order of
magnitude more subjects. A separate strand is a hardware-aware policy: each tool's cost is
measured (§3.2), and on weak hardware a choice between tools of comparable quality should
fall to the cheaper one. Neither is claimed here.>>

## References
<<From literature_notes.md.>>
