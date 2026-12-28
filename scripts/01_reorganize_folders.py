#!/usr/bin/env python3
"""
Reorganize UPENN-GBM dataset to BIDS format.

This is an updated version that handles nested folder structures where:
- patient/<date-folder>/<series-folder>/*.dcm
- or deeper nesting where DICOMs may be inside the series folder or its subfolders.

Changes:
- scan_patient_series now finds directories that actually contain DICOM files (using rglob)
  and returns series directories together with the nearest ancestor folder that contains a date.
- detect_modality now first attempts to detect modality from folder names (series folder,
  parent, grandparent) and only then reads a DICOM (using rglob to find DICOM files).
- All places that counted or copied DICOM files use rglob to correctly include files in nested dirs.
- Minimal API changes kept local to caller sites.
"""

import argparse
import json
import logging
import re
import shutil
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pydicom
from scripts.performance_monitor import PerformanceMonitor, BenchmarkLogger, ExperimentMetrics
import multiprocessing as mp
from functools import partial
import time
import yaml
from scripts.metadata_extractor import MetadataExtractor
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.config_loader import load_lesion_type_config, load_series_scoring_config
from utils.lesion_type_registry import dicom_modality_map, known_lesion_types
from utils.dicom_file_ops import is_dicom_file, find_dicom_files, MODALITY_BIDS_SUFFIX, copy_and_anonymize_series
from utils.dicom_validation import validate_dicom_file

# Single source of truth for modalities the pipeline knows how to process.
# Maps internal modality name → BIDS suffix used in output filenames.
# The .keys() of this dict is the input filter: any series whose detected
# modality is not here will be dropped. Adding a new modality (e.g. for
# metastases work) requires only an entry here plus an update to
# configs/lesion_types.yaml.
# (Definitions moved to utils.dicom_file_ops)

@dataclass
class SeriesInfo:
    """Information about a DICOM series."""
    original_path: Path
    patient_id: str
    date: str  # YYYYMMDD format
    modality: Optional[str] = None
    slice_count: int = 0
    series_description: str = ""
    slice_thickness_mm: Optional[float] = None
    ti_ms: Optional[float] = None
    has_contrast: bool = False
    is_derived_reconstruction: bool = False
    # SeriesTime (0008,0031), HHMMSS. The only thing that separates an
    # unmarked post-contrast T1 from its pre-contrast twin — see
    # promote_unmarked_postcontrast and KI-101.
    series_time: Optional[str] = None


@dataclass
class SessionInfo:
    """Information about a session (grouped by date)."""
    date: str  # YYYYMMDD format
    series: Dict[str, SeriesInfo] = field(default_factory=dict)  # modality -> SeriesInfo
    excluded_series: List[SeriesInfo] = field(default_factory=list)  # modality=None (unrecognized) or lost deduplication


# Result of processing one patient. Returned by process_single_patient
# in parallel mode and consumed by run_parallel.
#
# NOTE: this is a plain dict, not a dataclass. A dataclass defined in the
# main script would carry __module__ == '__main__' (or 'main_module'
# depending on how Python loaded the script), which breaks pickling of
# return values from mp.Pool workers — worker processes cannot re-import
# that module by name and pool.imap_unordered silently turns the result
# into a failure. Plain dicts are pickle-safe regardless.
#
# Shape:
#   {
#     "status": "ok" | "skipped" | "failed",
#     "patient_id": str,                 # original_id, always present
#     "new_patient_id": Optional[str],   # set only when status == "ok"
#     "data": Optional[Dict],            # patient_data dict, set only on "ok"
#     "reason": Optional[str],           # human-readable explanation
#   }
PatientResult = Dict[str, object]


class ModalityDetector:
    """Detect modality using DICOM tags: ProtocolName and SeriesDescription.
    
    Enhanced with:
    - Multi-field contrast detection (ContrastBolusAgent + text keywords)
    - Word-boundary-aware 'ce' matching (prevents false positives from 'space', 'sequence', etc.)
    - Technical parameter fallback (TR/TE/TI)
    - INFO-level logging of detection decisions
    """

    # Regex: match 'ce' only as a standalone token, NOT inside words like
    # "space", "sequence", "slice", "balance", "source", "instance"
    _CE_PATTERN = re.compile(r'(?<![a-z])ce(?![a-z])')

    # DICOM PS3.16 defined terms that mean "this is the head". Used only when
    # a series carries no description at all — see detect_modality.
    HEAD_BODY_PARTS = frozenset({"HEAD", "BRAIN", "SKULL"})

    @staticmethod
    def _has_ce_marker(text: str) -> bool:
        """Check if 'ce' appears as a standalone contrast-enhanced marker."""
        return bool(ModalityDetector._CE_PATTERN.search(text))

    # KI-048: German clinical archives mark contrast series with "KM"
    # (Kontrastmittel), e.g. "T1W_FFE 5mm tra KM". Word-boundary regex, same
    # rationale as _CE_PATTERN — a bare substring check on a 2-letter token
    # risks false positives.
    _KM_PATTERN = re.compile(r'(?<![a-z])km(?![a-z])')

    @staticmethod
    def _has_km_marker(text: str) -> bool:
        """Check if 'km' (Kontrastmittel) appears as a standalone marker."""
        return bool(ModalityDetector._KM_PATTERN.search(text))

    # Italian clinical archives mark contrast series with "MDC" (Mezzo Di
    # Contrasto), e.g. "sT1W_3D_MDC", "Ax T1 3D MDC" — same rationale and
    # word-boundary approach as _KM_PATTERN, for a different language.
    _MDC_PATTERN = re.compile(r'(?<![a-z])mdc(?![a-z])')

    @staticmethod
    def _has_mdc_marker(text: str) -> bool:
        """Check if 'mdc' (Mezzo Di Contrasto) appears as a standalone marker."""
        return bool(ModalityDetector._MDC_PATTERN.search(text))

    # data/clinical_dicom/BO marks contrast series with a bare "c"/"C" token
    # instead of a word (e.g. "t1_space_sag_iso c", "t1_mprage_Sag_C",
    # "t1_space_sag_iso+C"). A single letter is a much higher collision risk
    # than 'ce'/'km'/'mdc', so unlike those patterns this boundary also
    # excludes digits (not just letters) on both sides — otherwise "c1"/"c2"
    # style tokens (vertebra levels, coil channel labels) would false-positive.
    _C_PATTERN = re.compile(r'(?<![a-z0-9])c(?![a-z0-9])')

    @staticmethod
    def _has_c_marker(text: str) -> bool:
        """Check if a bare 'c' (BO site's contrast marker) appears as a standalone token."""
        return bool(ModalityDetector._C_PATTERN.search(text))

    @staticmethod
    def _safe_float_tag(dcm: pydicom.Dataset, tag: Tuple[int, int]) -> Optional[float]:
        """Read a DICOM tag as float, returning None if missing or unparsable."""
        val = dcm.get(tag)
        if val is None:
            return None
        try:
            return float(val.value if hasattr(val, 'value') else val)
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _is_derived_reconstruction(dcm: pydicom.Dataset) -> bool:
        """
        True if ImageType (0008,0008) marks this series as a derived
        reconstruction (e.g. a multi-planar reformat) rather than a primary
        acquisition.

        Only value[0] == DERIVED is treated as a reconstruction marker. The
        textbook DICOM convention also assigns value[1] = SECONDARY to
        reconstructions, and an earlier version of this check excluded any
        series with SECONDARY anywhere in ImageType — but real data
        (data/clinical_dicom/BO) disproved that: that site's scanner tags
        ORIGINAL/SECONDARY on essentially every series it produces,
        including plain primary T1/T2/FLAIR acquisitions, so the
        SECONDARY-anywhere check was silently excluding real primary
        diagnostic series across the whole dataset. A missing or empty
        ImageType is treated as "not a reconstruction" (fail open) so an
        anonymized or absent tag never causes a real primary acquisition to
        be dropped.
        """
        elem = dcm.get((0x0008, 0x0008))
        if elem is None or not elem.value:
            return False
        values = [str(v).strip().upper() for v in elem.value]
        return values[0] == 'DERIVED'

    # Patterns for each modality (order matters!)
    MODALITY_PATTERNS = {
        't2fl': {  # FLAIR (check first - most specific)
            'keywords': ['flair', 'dark fluid', 'dark-fluid', 't2-flair', 't2 flair'],
            # 'mpr' removed: derived reconstructions are now excluded via
            # ImageType (_is_derived_reconstruction), not by text match,
            # since 'mpr' is also a substring of primary "mprage" series.
            'exclude': []
        },
        't1c': {  # T1 with contrast (post)
            'keywords': ['t1'],
            'contrast_keywords': ['post', 'gad', 'contrast', 'c+', 'enhanced', '+c',
                                  'gadolinium', 'postcontrast', 'gd'],
            # Note: 'ce' and 'km' (Kontrastmittel, KI-048) are checked separately
            # via _has_ce_marker()/_has_km_marker() to avoid false positives
            # from words like "space", "sequence", "slice"
            # 'mpr' removed: it matched inside primary "mprage"/"t1_mpr_*"
            # acquisitions. Derived reconstructions are now excluded via
            # ImageType (_is_derived_reconstruction).
            'exclude': ['dyn', 'pit', 'spir']
        },
        't2': {  # T2
            'keywords': ['t2', 'tse', 'fse', 't2w'],
            # 't1' prevents T1-TSE from matching. Derived reconstructions
            # are excluded via ImageType (_is_derived_reconstruction), not
            # by the 'mpr' text token (removed: matched inside "mprage").
            'exclude': ['flair', 'dark fluid', 'dark-fluid', 't1']
        },
        't1': {  # Plain T1 (non-contrast)
            'keywords': ['t1', 'mprage', 'spgr', 'tfe', 't1w'],
            'exclude': ['post', 'gad', 'contrast', 'c+', 'enhanced', '+c',
                        'gadolinium', 'gd', 'thr', 'pit']
            # Note: 'ce' and 'km' (KI-048) are checked separately via
            # _has_ce_marker()/_has_km_marker()
        }
    }

    def __init__(self, logger: logging.Logger, scoring_config: Optional[Dict] = None,
                 lesion_type: Optional[str] = None):
        self.logger = logger
        self._lesion_type = lesion_type
        self._cache: Dict[Path, Tuple[Optional[str], str, Dict]] = {}  # series_path -> (modality, description, tech_meta)
        self._anatomy_exclude_keywords: List[str] = (
            (scoring_config or {}).get('anatomy_exclude', {}).get('keywords', [])
        )
        # Non-anatomical sequences (diffusion, perfusion). Separate list
        # from anatomy so the log line and the config key each say what they
        # mean, but the same hard filter — see _is_excluded_sequence.
        self._sequence_exclude_keywords: List[str] = (
            (scoring_config or {}).get('sequence_exclude', {}).get('keywords', [])
        )

    def _mapped_dicom_modalities(self) -> Dict[str, str]:
        """Uppercased DICOM `Modality` tag -> our name. Empty keeps the MRI path."""
        if not self._lesion_type:
            return {}
        raw = dicom_modality_map(self._lesion_type)
        return {str(key).strip().upper(): value for key, value in raw.items()}

    def _detect_from_modality_tag(
        self, series_path: Path, mapping: Dict[str, str],
    ) -> Tuple[Optional[str], str, Dict]:
        """Name the modality from the DICOM tag alone.

        A tag the map does not contain stays unrecognized. Guessing `cxr`
        for it would hide a CT series inside a tuberculosis run.
        """
        dicom_files = find_dicom_files(series_path)
        if not dicom_files:
            self.logger.warning(f"No DICOM files found in {series_path}")
            return None, "", {}
        try:
            dcm = pydicom.dcmread(
                str(dicom_files[0]), stop_before_pixels=True, force=True)
        except Exception as e:
            self.logger.warning(f"Failed to read {dicom_files[0]}: {e}")
            return None, "", {}

        tag = str(dcm.get("Modality", "")).strip().upper()
        modality = mapping.get(tag)
        protocol = str(dcm.get("ProtocolName", "") or "").strip()
        series_desc = str(dcm.get("SeriesDescription", "") or "").strip()
        readable_desc = f"{protocol or 'N/A'} | {series_desc or 'N/A'}"
        if modality:
            self.logger.info(
                f"    {series_path.name}: {modality} "
                f"[dicom_modality_map: {tag}] ({readable_desc})")
        else:
            self.logger.info(
                f"    {series_path.name}: NO MATCH "
                f"[Modality={tag or 'absent'} is not in dicom_modality_map] "
                f"({readable_desc})")
        return modality, readable_desc, {}

    def detect_modality(self, series_path: Path) -> Tuple[Optional[str], str, Dict]:
        """
        Detect modality from DICOM tags: ProtocolName and SeriesDescription.

        Enhanced detection cascade:
          0. Folder name (flair, t1ce, t1w, t2w)
          1. Pattern matching on ProtocolName + SeriesDescription
          2. Multi-field contrast detection (ContrastBolusAgent, text keywords)
          3. Technical parameter fallback (TR/TE/TI)

        Args:
            series_path: Path to series directory

        Returns:
            (modality, combined_description, tech_meta) where:
                - modality: 't1', 't1c', 't2', 't2fl', or None
                - combined_description: "ProtocolName | SeriesDescription"
                - tech_meta: dict with slice_thickness_mm, ti_ms, has_contrast
                  (empty dict {} when modality detection short-circuited
                  before reading these, e.g. no DICOM files found)
        """
        # Check cache
        if series_path in self._cache:
            return self._cache[series_path]

        # A disease that names its DICOM Modality tags (chest radiographs)
        # must not fall through to the MRI description / TR-TE cascade:
        # those descriptions are empty, and the heuristics mis-label them.
        mapped = self._mapped_dicom_modalities()
        if mapped:
            result = self._detect_from_modality_tag(series_path, mapped)
            self._cache[series_path] = result
            return result

        # ------------------------------------------------------------------
        # Level 0: Detect modality from folder name
        # ------------------------------------------------------------------
        folder_name = series_path.name.lower().strip()

        folder_mapping = {
            "flair": "t2fl",
            "t1ce": "t1c",
            "t1w": "t1",
            "t2w": "t2",
        }

        modality = folder_mapping.get(folder_name)
        if modality:
            readable_desc = f"FolderName: {series_path.name}"
            tech_meta = {}

            self._cache[series_path] = (modality, readable_desc, tech_meta)

            self.logger.info(
                f"    {series_path.name}: {modality} "
                f"[folder_name]"
            )

            return modality, readable_desc, tech_meta

        # ------------------------------------------------------------------
        # Fallback to DICOM-based detection
        # 

        # Find first DICOM file (search nested directories)
        dicom_files = find_dicom_files(series_path)
        if not dicom_files:
            self.logger.warning(f"No DICOM files found in {series_path}")
            self._cache[series_path] = (None, "", {})
            return None, "", {}

        try:
            # Read DICOM tags (stop before pixels for speed)
            dcm = pydicom.dcmread(str(dicom_files[0]), stop_before_pixels=True, force=True)
            
            # Get both ProtocolName and SeriesDescription
            protocol_name = str(dcm.get('ProtocolName', '')).lower().strip()
            series_desc = str(dcm.get('SeriesDescription', '')).lower().strip()
            
            # Create combined text for matching
            combined_text = f"{protocol_name} {series_desc}".strip()
            
            # Store readable description for logging
            readable_desc = f"{dcm.get('ProtocolName', 'N/A')} | {dcm.get('SeriesDescription', 'N/A')}"

            # A series with no description at all now reaches the TR/TE
            # fallback below, and `_is_excluded_anatomy` has no text to refuse
            # it with. `BodyPartExamined` is then the only anatomy evidence
            # there is, and it has to decide. Measured on MosMed Sclerosis
            # (400 series): HEAD on 269, absent on 127, CSPINE on 4 — so the
            # tag does catch spine, and requiring it would drop a third of the
            # cohort. An unrecognised value is refused rather than admitted:
            # that leaves such a series exactly where it is today, dropped,
            # while admitting it would put an unlisted body part into a brain
            # modality slot. Described series are untouched by this and keep
            # going through `_is_excluded_anatomy`, because the text path is
            # what every cohort in production relies on and this tag is known
            # to be wrong on some scanners.
            if not combined_text:
                body_part = str(dcm.get('BodyPartExamined', '') or '').strip().upper()
                if body_part and body_part not in self.HEAD_BODY_PARTS:
                    self._cache[series_path] = (None, readable_desc, {})
                    self.logger.info(
                        f"    {series_path.name}: EXCLUDED [no description, "
                        f"BodyPartExamined='{body_part}']")
                    return None, readable_desc, {}

            # Hard anatomy exclusion (KI-027) — non-brain series (e.g. spine)
            # must never be treated as a brain modality candidate, even if
            # no other candidate exists for that modality in the session.
            excluded_keyword = self._is_excluded_anatomy(combined_text)
            if excluded_keyword:
                self._cache[series_path] = (None, readable_desc, {})
                self.logger.info(
                    f"    {series_path.name}: EXCLUDED "
                    f"[non-brain anatomy: '{excluded_keyword}'] ({readable_desc})")
                return None, readable_desc, {}

            # Hard sequence exclusion — diffusion/DTI/perfusion are brain
            # series but not anatomical acquisitions. Must come before
            # _detect_by_technical_params below, which would otherwise call
            # them t2 on TR/TE alone (UPENN-GBM: TR 4200-5800, TE 83-91).
            excluded_sequence = self._is_excluded_sequence(combined_text)
            if excluded_sequence:
                self._cache[series_path] = (None, readable_desc, {})
                self.logger.info(
                    f"    {series_path.name}: EXCLUDED "
                    f"[non-anatomical sequence: '{excluded_sequence}'] "
                    f"({readable_desc})")
                return None, readable_desc, {}

            # Derived reconstructions (e.g. multi-planar reformats) should
            # lose to a primary acquisition when one exists for the same
            # modality slot, but are still real, usable data — worth keeping
            # as a last resort when nothing else is available (rather than
            # leaving that modality missing entirely). Classified normally
            # below; SeriesDeduplicator._select_best_series penalizes them
            # via this flag so a primary candidate always wins when both
            # exist. 'mpr' used to be excluded by text match, which also
            # (wrongly) excluded primary "mprage"/"t1_mpr_*" acquisitions —
            # ImageType is the correct, unambiguous signal.
            is_derived_reconstruction = self._is_derived_reconstruction(dcm)

            # Detect contrast from multiple DICOM fields
            has_contrast = self._detect_contrast(dcm, combined_text)
            
            # Level 1: Pattern matching on combined text
            modality = self._match_modality(combined_text, has_contrast)
            detection_method = "pattern"
            
            # Level 2: Technical parameter fallback (TR/TE/TI)
            if modality is None:
                modality = self._detect_by_technical_params(dcm, has_contrast)
                if modality:
                    # Named apart from the described case on purpose: such a
                    # series carries no text to recognise it by later, so this
                    # line is the only record that the modality was inferred
                    # from TR/TE rather than read off a description.
                    detection_method = ("technical_params_no_description"
                                        if not combined_text else "technical_params")

            # Technical metadata for downstream series scoring (KI-027) —
            # read once here so SeriesDeduplicator never re-reads the DICOM.
            tech_meta = {
                'slice_thickness_mm': self._safe_float_tag(dcm, (0x0018, 0x0050)),
                'ti_ms': self._safe_float_tag(dcm, (0x0018, 0x0082)),
                'has_contrast': has_contrast,
                'is_derived_reconstruction': is_derived_reconstruction,
                # By keyword, not by tuple: dcm.get((0x0008, 0x0031)) returns the
                # DataElement, whose str() is its repr — "(0008,0031) Series Time
                # TM: '093110'" — and that still sorts almost right, so it would
                # not have shown up as a fault.
                'series_time': str(dcm.get('SeriesTime', '') or '').strip() or None,
            }

            # Cache result
            self._cache[series_path] = (modality, readable_desc, tech_meta)

            # Log at INFO level so detection decisions are always visible
            series_name = series_path.name
            if modality and is_derived_reconstruction:
                self.logger.info(
                    f"    {series_name}: {modality} "
                    f"[{detection_method}, DERIVED RECONSTRUCTION (ImageType) — "
                    f"heavily deprioritized vs. a primary candidate, kept as "
                    f"last-resort fallback] ({readable_desc})")
            elif modality == 't2fl' and has_contrast:
                # KI-001: post-contrast FLAIR is a normal clinical case,
                # not a detection ambiguity — phrase the log accordingly.
                self.logger.info(
                    f"    {series_name}: {modality} "
                    f"[{detection_method}, contrast marker present "
                    f"(informational — common for post-contrast FLAIR, "
                    f"does not affect classification)] "
                    f"({readable_desc})")
            elif modality:
                self.logger.info(
                    f"    {series_name}: {modality} "
                    f"[{detection_method}, contrast={has_contrast}] "
                    f"({readable_desc})")
            else:
                self.logger.info(
                    f"    {series_name}: NO MATCH "
                    f"[contrast={has_contrast}] "
                    f"({readable_desc})")

            return modality, readable_desc, tech_meta

        except Exception as e:
            self.logger.warning(f"Failed to read {dicom_files[0]}: {e}")
            self._cache[series_path] = (None, "", {})
            return None, "", {}

    def _detect_contrast(self, dcm: pydicom.Dataset, combined_text: str) -> bool:
        """Detect contrast agent from multiple DICOM fields + text keywords."""
        # Field: ContrastBolusAgent (0018,0010)
        elem = dcm.get((0x0018, 0x0010))
        agent = str(elem.value).strip().lower() if elem is not None else ''
        if agent and agent not in ('', 'none', 'no', 'n/a'):
            return True

        # Field: ContrastBolusStartTime (0018,1078)
        elem = dcm.get((0x0018, 0x1078))
        bolus = str(elem.value).strip().lower() if elem is not None else ''
        if bolus and bolus not in ('', 'none', 'no'):
            return True
        
        # Text keywords (excluding bare 'ce' — handled by _has_ce_marker)
        contrast_kws = [
            'contrast', 'gad', 'gadolinium', 'post',
            '+c', 'c+', 'enhanced', 'postcontrast',
        ]
        if any(kw in combined_text for kw in contrast_kws):
            return True

        # 'ce' / 'km' (Kontrastmittel) / 'mdc' (Mezzo Di Contrasto) / bare 'c'
        # (BO site) with word-boundary check
        return (
            self._has_ce_marker(combined_text)
            or self._has_km_marker(combined_text)
            or self._has_mdc_marker(combined_text)
            or self._has_c_marker(combined_text)
        )

    def _detect_by_technical_params(self, dcm: pydicom.Dataset, has_contrast: bool) -> Optional[str]:
        """Fallback modality detection using TR/TE/TI values."""
        def _float(tag):
            val = dcm.get(tag)
            if val is None:
                return None
            try:
                return float(val.value if hasattr(val, 'value') else val)
            except (ValueError, TypeError):
                return None
        
        tr = _float((0x0018, 0x0080))  # RepetitionTime
        te = _float((0x0018, 0x0081))  # EchoTime
        ti = _float((0x0018, 0x0082))  # InversionTime
        
        # FLAIR: very long TI
        if ti is not None and ti > 1500:
            return 't2fl'
        
        # T1C: contrast + short TR/TE
        if has_contrast and tr is not None and te is not None:
            if tr < 1200 and te < 30:
                return 't1c'
        
        # T1: short TR/TE, no contrast
        if not has_contrast and tr is not None and te is not None:
            if tr < 1000 and te < 30:
                return 't1'
        
        # T2: long TR, long TE, not FLAIR
        if tr is not None and te is not None:
            if tr > 2000 and te > 70:
                if ti is None or ti < 1500:
                    return 't2'
        
        return None

    def _is_excluded_anatomy(self, combined_text: str) -> Optional[str]:
        """
        Check whether combined_text indicates non-brain anatomy this
        pipeline must never treat as a brain modality (e.g. cervical
        spine, pituitary). Returns the matched keyword, or None.

        When multiple configured keywords match (e.g. both 'spine' and
        'c-spine' are substrings of the same text), the longest (most
        specific) match is returned, checked in configured order among
        ties, so a more specific keyword like 'c-spine' takes precedence
        over a more generic one like 'spine'.
        """
        matches = [kw for kw in self._anatomy_exclude_keywords if kw in combined_text]
        if not matches:
            return None
        return max(matches, key=len)

    def _is_excluded_sequence(self, combined_text: str) -> Optional[str]:
        """
        Check whether combined_text indicates a non-anatomical sequence this
        pipeline must never treat as t1/t1c/t2/t2fl (diffusion, DTI,
        perfusion). Returns the matched keyword, or None.

        Kept apart from _is_excluded_anatomy because the two answer different
        questions — wrong body part versus wrong kind of image — and the
        operator reading the log needs to know which. Longest match wins, as
        there too, so a more specific keyword is reported over a generic one.
        """
        matches = [kw for kw in self._sequence_exclude_keywords if kw in combined_text]
        if not matches:
            return None
        return max(matches, key=len)

    def _match_modality(self, combined_text: str, has_contrast: bool = False) -> Optional[str]:
        """
        Match combined text (ProtocolName + SeriesDescription) against patterns.

        Order matters: check from most specific to most generic.
        
        Args:
            combined_text: Lowercase combined text from DICOM tags
            has_contrast: Whether contrast agent was detected from DICOM fields
            
        Returns:
            Modality name or None
        """
        # 1) Check FLAIR first (most specific)
        pattern = self.MODALITY_PATTERNS['t2fl']
        has_keyword = any(kw in combined_text for kw in pattern['keywords'])
        has_exclusion = any(ex in combined_text for ex in pattern['exclude'])
        
        if has_keyword and not has_exclusion:
            return 't2fl'

        # 2) Check T1 with contrast
        #    'ce' is checked via regex to avoid false positives from "space", "sequence", etc.
        pattern = self.MODALITY_PATTERNS['t1c']
        has_t1 = any(kw in combined_text for kw in pattern['keywords'])
        has_contrast_kw = (
            any(kw in combined_text for kw in pattern['contrast_keywords'])
            or self._has_ce_marker(combined_text)
            or self._has_km_marker(combined_text)
            or self._has_mdc_marker(combined_text)
            or self._has_c_marker(combined_text)
        )
        has_excl = any(ex in combined_text for ex in pattern['exclude'])
        
        if has_t1 and (has_contrast_kw or has_contrast) and not has_excl:
            return 't1c'

        # 3) Check T2
        pattern = self.MODALITY_PATTERNS['t2']
        has_keyword = any(kw in combined_text for kw in pattern['keywords'])
        has_exclusion = any(ex in combined_text for ex in pattern['exclude'])
        
        if has_keyword and not has_exclusion:
            return 't2'

        # 4) Check T1 (non-contrast) — also reject if standalone 'ce' marker found
        pattern = self.MODALITY_PATTERNS['t1']
        has_keyword = any(kw in combined_text for kw in pattern['keywords'])
        has_exclusion = (
            any(ex in combined_text for ex in pattern['exclude'])
            or self._has_ce_marker(combined_text)
            or self._has_km_marker(combined_text)
            or self._has_mdc_marker(combined_text)
            or self._has_c_marker(combined_text)
        )

        if has_keyword and not has_exclusion:
            return 't1'

        return None


class IDMapper:
    """Maps original patient IDs to stable BIDS subject IDs.

    ``scope`` is the numbering space: a Kappa dataset ("ds:337"), or a value
    built with utils.bids_allocator.local_scope()/pending_scope(). When given,
    allocation is delegated to the persistent, concurrency-safe SQLite
    allocator (utils.bids_allocator), so the same patient keeps the same
    sub-NNN across runs and new patients continue the numbering within that
    scope. Numbering used to be scoped by lesion_type alone, on the assumption
    that lesion_type maps 1:1 to a Kappa dataset — the per-user Kappa change
    ended that (see docs/superpowers/specs/2026-09-21-bids-numbering-per-dataset-design.md).

    ``lesion_type`` without ``scope`` is the CLI path (no Kappa session to
    resolve a dataset from): it is turned into utils.bids_allocator.local_scope()
    so it keeps its own numbering space, separate from any dataset's.

    Neither given falls back to a legacy in-memory counter — no persistence,
    no cross-run stability — used only where no DB is available (e.g. isolated
    unit tests).
    """

    def __init__(self, lesion_type: Optional[str] = None, db_path=None,
                 scope: Optional[str] = None):
        self._patient_counter = 0
        self._patient_map = {}  # original_id -> new_id (per-run cache)
        self._lesion_type = lesion_type
        self._db_path = db_path
        self._scope = scope

    def get_patient_id(self, original_id: str) -> str:
        """
        Get or create the stable BIDS id for a patient.

        Args:
            original_id: Original patient ID (e.g., 'UPENN-GBM-00454')

        Returns:
            New patient ID (e.g., 'sub-001')
        """
        if original_id in self._patient_map:
            return self._patient_map[original_id]

        scope = self._scope
        if scope is None and self._lesion_type:
            from utils.bids_allocator import local_scope
            scope = local_scope(self._lesion_type)

        if scope:
            # Authoritative, cross-run, collision-proof allocation.
            from utils.bids_allocator import get_or_allocate
            new_id = get_or_allocate(scope, original_id, self._db_path)
        else:
            # Legacy in-memory fallback (no persistence, no cross-run stability).
            self._patient_counter += 1
            new_id = f"sub-{self._patient_counter:03d}"

        self._patient_map[original_id] = new_id
        return new_id

    def get_mapping(self) -> Dict[str, str]:
        """Get complete patient ID mapping."""
        return self._patient_map.copy()


class DatasetScanner:
    """Scan dataset structure (UPENN-GBM, MS archives, etc.)."""

    def __init__(self, logger: logging.Logger):
        self.logger = logger

    def scan_dataset(self, input_dir: Path) -> List[Path]:
        """
        Scan for patient directories.

        Args:
            input_dir: Root directory of the source dataset

        Returns:
            List of patient directory paths
        """
        patient_dirs = []

        for patient_dir in sorted(input_dir.iterdir()):
            # Accept any non-hidden subdirectory as a patient. Different
            # source datasets use different naming (UPENN-GBM-XXX, P000XXX,
            # sub-XXX); the pipeline now supports multiple lesion types.
            if patient_dir.is_dir() and not patient_dir.name.startswith('.'):
                patient_dirs.append(patient_dir)

        # If input_dir was pointed directly at one patient's own folder, its
        # subdirectories (session-date folders, or modality folders like the
        # dropbox_33/117-152 batch's KA117/{t1ce,t2w,t1w,flair}) are fragments
        # of that ONE patient, not separate patients — verify with the DICOM
        # patient identity tag before trusting folder depth.
        if self._looks_like_single_patient(input_dir, patient_dirs):
            self.logger.info(
                f"All {len(patient_dirs)} subdirectories of '{input_dir.name}' share the same "
                f"DICOM patient identity — treating '{input_dir.name}' itself as one patient, "
                f"not {len(patient_dirs)} separate patients"
            )
            return [input_dir]

        self.logger.info(f"Found {len(patient_dirs)} patients")
        return patient_dirs

    def _looks_like_single_patient(
        self, input_dir: Path, candidate_dirs: List[Path]
    ) -> bool:
        """
        True if candidate_dirs are better explained as fragments (sessions or
        modality folders) of ONE real patient than as separate patients —
        i.e. every one of them contains DICOM files reporting the same
        patient identity (PatientID, falling back to PatientName).

        With 2+ candidates a shared identity settles it. With exactly ONE
        candidate the structure alone is ambiguous — input_dir could be a
        patient folder holding its single study/session folder, or a cohort
        folder holding its single patient — so the identity decides: it names
        the patient, so whichever folder name it matches is the patient's own
        folder. Real case this covers: <patient>/<study-description>/<series>,
        where the study folder is named from StudyDescription and is
        therefore IDENTICAL across patients ("Nr Gruppe Mrnc3"), which made
        every such patient collapse onto one original_id.

        Fails open (returns False, "these are separate patients", the
        pre-existing behavior) whenever identity can't be read, or when it
        matches neither folder name — never guesses.
        """
        if not candidate_dirs:
            return False

        identities = set()
        for d in candidate_dirs:
            identity = self._read_patient_identity(d)
            if identity is None:
                return False
            identities.add(identity)

        if len(identities) > 1:
            return False

        if len(candidate_dirs) >= 2:
            return True

        identity = identities.pop()
        if self._names_match(identity, input_dir.name):
            return True          # input_dir is the patient; the child is its study
        return False             # child is the patient, or naming tells us nothing

    @staticmethod
    def _names_match(identity: str, folder_name: str) -> bool:
        """Case- and whitespace-insensitive comparison of a DICOM identity to
        a folder name. Real data differs in case (DICOM "KA01" vs folder
        "ka01") and in padding."""
        return identity.strip().casefold() == folder_name.strip().casefold()

    @staticmethod
    def _read_patient_identity(directory: Path) -> Optional[str]:
        """
        Read a stable per-patient identity signal from the first DICOM file
        found under `directory` (searched recursively): PatientID, falling
        back to PatientName if PatientID is blank. Returns None if no DICOM
        file is found or neither tag is populated.
        """
        files = find_dicom_files(directory)
        if not files:
            return None
        try:
            ds = pydicom.dcmread(str(files[0]), stop_before_pixels=True, force=True)
        except Exception:
            return None
        patient_id = str(ds.get('PatientID', '')).strip()
        if patient_id:
            return patient_id
        patient_name = str(ds.get('PatientName', '')).strip()
        return patient_name or None

    def scan_patient_series(self, patient_dir: Path) -> List[Tuple[Path, Optional[str]]]:
        """
        Scan for series directories in patient folder, handling nested directories.

        Returns:
            List of tuples: (series_dir, date_folder_name_or_None)
            - series_dir: directory that directly contains DICOM files (closest ancestor of those files)
            - date_folder_name_or_None: the ancestor folder name that matches date regex (if any)
        """
        # Find all directories that contain at least one DICOM file (search nested)
        series_dirs_set: Set[Path] = set()
        for dcm in find_dicom_files(patient_dir):
            series_dirs_set.add(dcm.parent)

        # Convert to sorted list for stable processing
        series_dirs = sorted(series_dirs_set)

        results: List[Tuple[Path, Optional[str]]] = []
        for sdir in series_dirs:
            # Search ancestors up to patient_dir for a folder name with a date
            date_name = None
            current = sdir
            while current != patient_dir and current != current.parent:
                if self.parse_date_from_series_name(current.name):
                    date_name = current.name
                    break
                current = current.parent
            # If not found, also check immediate child of patient_dir (some datasets)
            if not date_name:
                for child in patient_dir.iterdir():
                    if child.is_dir() and child in sdir.parents:
                        if self.parse_date_from_series_name(child.name):
                            date_name = child.name
                            break
            results.append((sdir, date_name))

        return results

    @staticmethod
    def parse_date_from_series_name(series_name: str) -> Optional[str]:
        """
        Extract date from series/session folder name.

        Supports two formats:
          - US-style MM-DD-YYYY (UPENN-GBM):
              '03-08-2012-NA-BrainTumor-13096' -> '20120308'
          - ISO-style YYYY-MM-DD (clinical archives):
              '2023-03-25' -> '20230325'

        Args:
            series_name: Series or session folder name

        Returns:
            Date in YYYYMMDD format or None
        """
        # ISO format YYYY-MM-DD (check first — more specific year prefix)
        m = re.match(r'(\d{4})-(\d{2})-(\d{2})', series_name)
        if m:
            year, month, day = m.groups()
            # Basic sanity: year 1900-2099, valid month/day
            if 1900 <= int(year) <= 2099 and 1 <= int(month) <= 12 and 1 <= int(day) <= 31:
                return f"{year}{month}{day}"

        # US format MM-DD-YYYY (UPENN-GBM)
        m = re.match(r'(\d{2})-(\d{2})-(\d{4})', series_name)
        if m:
            month, day, year = m.groups()
            if 1900 <= int(year) <= 2099 and 1 <= int(month) <= 12 and 1 <= int(day) <= 31:
                return f"{year}{month}{day}"

        return None

    @staticmethod
    def parse_date_from_dicom(series_dir: Path) -> Optional[str]:
        """
        Fallback: read the acquisition date directly from a representative
        DICOM file's tags, for datasets that name folders by protocol/series
        description instead of date (e.g. some clinical archives — patient/
        study/series folders carry no date anywhere in the hierarchy, but the
        DICOM headers always do). Only used when folder-name parsing
        (parse_date_from_series_name) fails at every ancestor level — cheap
        folder-name parsing stays the fast path for datasets that already
        embed dates in folder names (UPENN-GBM, SibBMS, MosMed, etc.).

        Args:
            series_dir: Directory that directly contains DICOM files.

        Returns:
            Date in YYYYMMDD format, or None if unreadable/absent.
        """
        dicom_files = find_dicom_files(series_dir)
        if not dicom_files:
            return None
        try:
            dcm = pydicom.dcmread(str(dicom_files[0]), stop_before_pixels=True, force=True)
        except Exception:
            return None
        for tag in ('StudyDate', 'SeriesDate', 'AcquisitionDate', 'ContentDate'):
            value = str(dcm.get(tag, '')).strip()
            if re.match(r'^\d{8}$', value):
                return value
        return None


# Shortest gap between a pre- and post-contrast T1 in the clinical delivery is
# ten minutes and the longest forty; a sequence repeated for motion follows
# immediately, within one sequence duration. Eight minutes sits between the
# two with margin on both sides.
MIN_CONTRAST_GAP_SECONDS = 8 * 60


def _series_time_seconds(value: Optional[str]) -> Optional[int]:
    """DICOM TM (HHMMSS[.FFFFFF]) as seconds since midnight, or None."""
    text = (value or "").strip()
    if len(text) < 6 or not text[:6].isdigit():
        return None
    return int(text[0:2]) * 3600 + int(text[2:4]) * 60 + int(text[4:6])


def promote_unmarked_postcontrast(series_list: List[SeriesInfo],
                                  logger: Optional[logging.Logger] = None,
                                  ) -> List[SeriesInfo]:
    """Call the last of several matched T1 series t1c when nothing else can (KI-101).

    Some studies carry a post-contrast T1 that says so nowhere: no contrast
    marker in the description, no `ContrastBolusAgent`, identical parameters to
    the pre-contrast series. Measured on the clinical delivery, 22 of 342
    subjects resolved no t1c for this reason while the scan was present — and
    t1c is glioblastoma's reference modality, so those studies either fail
    completeness or register the wrong series.

    The only remaining signal is order: contrast is given once, and the scan
    after it comes last. Required: no t1c anywhere in the session, at least two
    T1 series, a known time on each, and a gap between the first and the last
    of at least MIN_CONTRAST_GAP_SECONDS.

    Geometry is deliberately *not* required to match. Measured across all 20
    affected subjects of the delivery, the pair is a thick 2D T1 before and a
    thin 3D volume after — `T1W_FFE` 5 mm then `sT1W_3D_TFE` 1 mm,
    `t1_fl2d_sag_4mm` then `t1_mprage_fs_sag_1mm_iso` — which is the standard
    glioblastoma protocol, not an exception. Requiring one slice thickness
    recognised 5 of 22 subjects; the time gap recognises 19 of them, the
    twentieth being ME3 below.

    What it still cannot separate is two studies of the same patient on one
    date, which `group_by_date` merges into one session.
    """
    t1_series = [s for s in series_list if s.modality == 't1']
    if (any(s.modality == 't1c' for s in series_list)
            or len(t1_series) < 2
            or any(s.series_time is None for s in t1_series)):
        return series_list

    moments = [_series_time_seconds(s.series_time) for s in t1_series]
    if any(moment is None for moment in moments):
        return series_list
    if max(moments) - min(moments) < MIN_CONTRAST_GAP_SECONDS:
        return series_list

    latest = t1_series[moments.index(max(moments))]
    latest.modality = 't1c'
    if logger:
        others = ", ".join(sorted(s.series_time for s in t1_series if s is not latest))
        logger.info(
            f"    {latest.original_path.name}: t1 -> t1c "
            f"[unmarked post-contrast, KI-101: last of {len(t1_series)} matched T1 "
            f"series at {latest.series_time}, others at {others}; "
            f"no contrast marker and no ContrastBolusAgent] "
            f"({latest.series_description})")
    return series_list


class SessionGrouper:
    """Group series by date into sessions."""

    def __init__(self, logger: logging.Logger):
        self.logger = logger

    def group_by_date(self, series_list: List[SeriesInfo]) -> List[SessionInfo]:
        """
        Group series by date.

        Args:
            series_list: List of series information

        Returns:
            List of sessions (one per unique date)
        """
        # Group by date
        date_groups: Dict[str, List[SeriesInfo]] = {}

        for series in series_list:
            if series.date not in date_groups:
                date_groups[series.date] = []
            date_groups[series.date].append(series)

        # Create session objects
        sessions = []
        for date in sorted(date_groups.keys()):
            session = SessionInfo(date=date)

            # Before the modality slots are filled: a study may hold a
            # post-contrast T1 that nothing identifies as one (KI-101). Done
            # here because the decision needs the whole session, and
            # detect_modality only ever sees one series.
            promote_unmarked_postcontrast(date_groups[date], self.logger)

            # Group series by modality within session
            for series in date_groups[date]:
                if series.modality:
                    if series.modality not in session.series:
                        session.series[series.modality] = []

                    if not isinstance(session.series[series.modality], list):
                        session.series[series.modality] = [session.series[series.modality]]

                    session.series[series.modality].append(series)
                else:
                    session.excluded_series.append(series)

            sessions.append(session)

        return sessions


def score_series(
    series_info: 'SeriesInfo',
    modality: str,
    scoring_config: Dict,
    logger: logging.Logger,
) -> float:
    """
    Compute a selection score for one candidate series within a modality
    group (KI-027). Combines text keyword weights, a failure-marker
    penalty, a derived-reconstruction penalty, a slice-thickness resolution
    factor, and (FLAIR only) a long-TI bonus. Higher is better.

    Returns 1.0 when no signal in scoring_config applies to this series —
    callers must fall back to another tie-break (e.g. slice_count) in
    that case, since 1.0 carries no preference information.
    """
    combined_text = series_info.series_description.lower()
    score = 1.0

    text_weights = scoring_config.get('text_weights', {}).get(modality, {})
    for keyword, weight in text_weights.items():
        if keyword in combined_text:
            score *= weight
            logger.debug(
                f"      [{series_info.original_path.name}] "
                f"weight {weight} for '{keyword}'")

    # ImageType-based, not text-based (a text 'mpr' keyword here had the same
    # substring flaw MODALITY_PATTERNS['exclude'] used to have — it matched
    # inside primary "mprage" too). A primary candidate always outscores a
    # derived reconstruction when both exist; the reconstruction still wins
    # when it's the only candidate, rather than leaving that modality empty.
    if series_info.is_derived_reconstruction:
        penalty = scoring_config.get('derived_reconstruction_penalty', 0.1)
        score *= penalty
        logger.debug(
            f"      [{series_info.original_path.name}] "
            f"derived reconstruction penalty {penalty}")

    failure_cfg = scoring_config.get('failure_markers', {})
    failure_keywords = failure_cfg.get('keywords', [])
    if any(kw in combined_text for kw in failure_keywords):
        penalty = failure_cfg.get('penalty', 1.0)
        score *= penalty
        logger.debug(
            f"      [{series_info.original_path.name}] "
            f"failure marker penalty {penalty}")

    res_cfg = scoring_config.get('resolution_scoring', {})
    reference_mm = res_cfg.get('reference_slice_thickness_mm')
    if reference_mm and series_info.slice_thickness_mm:
        min_factor = res_cfg.get('min_factor', 0.5)
        max_factor = res_cfg.get('max_factor', 2.0)
        factor = reference_mm / series_info.slice_thickness_mm
        factor = max(min_factor, min(max_factor, factor))
        score *= factor
        logger.debug(
            f"      [{series_info.original_path.name}] "
            f"resolution factor {factor:.2f}")

    if modality == 't2fl':
        ti_cfg = scoring_config.get('flair_ti_bonus', {})
        threshold = ti_cfg.get('threshold_ms')
        if threshold and series_info.ti_ms and series_info.ti_ms > threshold:
            bonus = ti_cfg.get('bonus', 1.0)
            score *= bonus
            logger.debug(
                f"      [{series_info.original_path.name}] "
                f"long-TI bonus {bonus}")

    logger.debug(
        f"      [{series_info.original_path.name}] final score: {score:.4f}")
    return score


class SeriesDeduplicator:
    """Select best series when multiple exist for same modality."""

    def __init__(self, logger: logging.Logger, scoring_config: Optional[Dict] = None):
        self.logger = logger
        self.duplicates_removed = 0
        self.scoring_config = scoring_config or {}

    def deduplicate_session(self, session: SessionInfo) -> SessionInfo:
        """
        Keep only one series per modality (one with most slices/best score).
        Every other candidate for that modality is retained in
        excluded_series (detected_modality = its own .modality field, reason
        computed later at JSON-serialization time in _process_one_patient_core)
        rather than discarded — a doctor may want to pick the loser instead.

        Args:
            session: Session with potentially duplicate modalities

        Returns:
            Session with single series per modality; excluded_series carries
            forward session.excluded_series plus any new dedup losers.
        """
        deduplicated = SessionInfo(date=session.date)
        deduplicated.excluded_series = list(session.excluded_series)

        for modality, series_list in session.series.items():
            if isinstance(series_list, list):
                if len(series_list) > 1:
                    # Multiple series for same modality — _select_best_series logs the INFO line
                    best_series = self._select_best_series(series_list, modality)
                    deduplicated.series[modality] = best_series

                    losers = [s for s in series_list if s is not best_series]
                    deduplicated.excluded_series.extend(losers)

                    removed_count = len(series_list) - 1
                    self.duplicates_removed += removed_count
                else:
                    deduplicated.series[modality] = series_list[0]
            else:
                deduplicated.series[modality] = series_list

        return deduplicated

    def _select_best_series(self, series_list: List[SeriesInfo], modality: str) -> SeriesInfo:
        """
        Select the best series using protocol-aware scoring (KI-027),
        falling back to slice count when scoring does not differentiate
        candidates (e.g. no scoring_config, or no signal matched).
        """
        # Count slices for each series (use rglob to include nested files) —
        # kept as the tie-break fallback signal.
        for series in series_list:
            series.slice_count = len(find_dicom_files(series.original_path))

        scored = [
            (series, score_series(series, modality, self.scoring_config, self.logger))
            for series in series_list
        ]
        max_score = max(score for _, score in scored)
        top_candidates = [series for series, score in scored if score == max_score]

        if len(top_candidates) == 1:
            winner = top_candidates[0]
            self.logger.info(
                f"Modality {modality}: {len(series_list)} series, "
                f"selected {winner.original_path.name} "
                f"(score={max_score:.2f}, {winner.slice_count} slices) — won by score")
            return winner

        # Tie (including the common case where no scoring signal applies
        # and every candidate scored 1.0) — fall back to slice count.
        winner = max(top_candidates, key=lambda s: s.slice_count)
        self.logger.info(
            f"Modality {modality}: {len(series_list)} series, "
            f"{len(top_candidates)} tied at score={max_score:.2f} — "
            f"selected {winner.original_path.name} by slice-count tiebreak "
            f"({winner.slice_count} slices)")
        return winner


class CompletenessChecker:
    """Check if patients/sessions have all required modalities for the lesion type."""

    DEFAULT_REQUIRED_MODALITIES = {'t1', 't1c', 't2', 't2fl'}  # fallback for unknown types

    def __init__(self, logger: logging.Logger, lesion_type: str = 'glioblastoma'):
        self.logger = logger
        try:
            cfg = load_lesion_type_config(lesion_type)
            self.required_modalities = set(cfg['required_modalities'])
        except KeyError:
            self.logger.warning(
                f"Unknown lesion_type '{lesion_type}', using default modalities"
            )
            self.required_modalities = self.DEFAULT_REQUIRED_MODALITIES
        self.logger.info(
            f"CompletenessChecker initialized for lesion_type={lesion_type}; "
            f"required modalities: {sorted(self.required_modalities)}"
        )

    def check_session(self, session: SessionInfo) -> Tuple[bool, Set[str]]:
        """
        Check if session has all required modalities.

        Returns:
            (is_complete, missing_modalities)
        """
        available = set(session.series.keys())
        missing = self.required_modalities - available
        is_complete = len(missing) == 0

        return is_complete, missing

    def generate_completeness_report(self, mapping_data: Dict) -> Dict:
        """Generate report of incomplete patients/sessions."""
        incomplete_patients = []
        complete_patient_count = 0
        complete_session_count = 0
        total_session_count = 0

        for patient_id, patient_data in mapping_data['patients'].items():
            patient_incomplete_sessions = []

            for session_id, session_data in patient_data['sessions'].items():
                total_session_count += 1
                available = set(session_data['series'].keys())
                missing = self.required_modalities - available

                if missing:
                    patient_incomplete_sessions.append({
                        'session_id': session_id,
                        'date': session_data['original_date'],
                        'missing': sorted(list(missing)),
                        'available': sorted(list(available))
                    })
                else:
                    complete_session_count += 1

            if patient_incomplete_sessions:
                incomplete_patients.append({
                    'patient_id': patient_id,
                    'original_id': patient_data['original_id'],
                    'incomplete_sessions': patient_incomplete_sessions
                })
            else:
                complete_patient_count += 1

        return {
            'incomplete_patients': incomplete_patients,
            'statistics': {
                'total_patients': len(mapping_data['patients']),
                'complete_patients': complete_patient_count,
                'incomplete_patients': len(incomplete_patients),
                'total_sessions': total_session_count,
                'complete_sessions': complete_session_count,
                'incomplete_sessions': total_session_count - complete_session_count
            }
        }


def _acceptable_dicom_modalities(lesion_type: str) -> Optional[Set[str]]:
    """DICOM tags this disease accepts, or None to keep the MR-only check.

    Driven by `dicom_modality_map`: MRI types have none, so they stay on MR.
    Tuberculosis names CR and DX; without this every radiograph is refused
    as the wrong modality and the run copies nothing.
    """
    mapping = dicom_modality_map(lesion_type)
    if not mapping:
        return None
    return {str(key).strip().upper() for key in mapping}


class FileOrganizer:
    """Create BIDS structure and copy files."""

    def __init__(self, output_dir: Path, logger: logging.Logger, dry_run: bool = False,
             metadata_extractor: Optional['MetadataExtractor'] = None,
             metadata_dir: Optional[Path] = None,
             allowed_dicom_modalities: Optional[Set[str]] = None):
        self.output_dir = output_dir
        self.logger = logger
        self.dry_run = dry_run
        # None keeps the historical check (MR only). A disease with a DICOM
        # modality map passes that map's tags, or every radiograph is refused.
        self.allowed_dicom_modalities = allowed_dicom_modalities
        self.files_copied = 0
        self.files_would_copy = 0
        self.validation_failed = []
        # Files refused by validate_dicom_file, with the operator-facing
        # reason. Separate from validation_failed, which is the slice-count
        # check on a series that WAS copied.
        self.rejected_files: List[Dict[str, str]] = []
        # Per source directory, how many files were deliberately refused —
        # validate_copy subtracts these, or every patient with one broken
        # file would be reported as a slice-count mismatch.
        self._rejected_by_dir: Dict[str, int] = {}
        self.metadata_extractor = metadata_extractor
        self.metadata_dir = metadata_dir
        self.metadata_saved = 0

    def create_bids_structure(
        self,
        patient_id: str,
        session_id: str,
        modality: str,
        incomplete: bool = False
    ) -> Path:
        """
        Create BIDS directory structure.

        Structure: output/sub-XXX/ses-XXX/anat/MODALITY/
        Structure (incomplete session): output/_incomplete/sub-XXX/ses-XXX/anat/MODALITY/

        Returns:
            Path to modality directory
        """
        root = (self.output_dir / '_incomplete') if incomplete else self.output_dir
        modality_dir = (
            root /
            patient_id /
            session_id /
            'anat' /
            modality
        )

        if not self.dry_run:
            modality_dir.mkdir(parents=True, exist_ok=True)
        return modality_dir

    def copy_series(
        self,
        source_dir: Path,
        target_dir: Path,
        patient_id: str,
        session_id: str,
        modality: str
    ) -> int:
        """
        Copy DICOM series to target directory with BIDS naming.
        If metadata_extractor is provided, extracts metadata from the first
        file and anonymizes all files by removing configured tags before saving.

        Returns:
            Number of files copied
        """
        source_files = find_dicom_files(source_dir)

        if not source_files:
            self.logger.warning(f"No DICOM files in {source_dir}")
            return 0

        # Acceptance protocol, table 19: a corrupted file gets an explicit
        # error and is not processed further, while the valid files of the
        # same series are processed as usual. is_dicom_file trusts the .dcm
        # extension (KI-029), so a broken file reaches this point unexamined.
        source_files = self._refuse_broken_files(
            source_files, source_dir, patient_id, session_id, modality)
        if not source_files:
            self.logger.error(
                f"    {patient_id}/{session_id}/{modality}: все файлы серии "
                f"отклонены как некорректные, серия не скопирована")
            return 0

        if self.dry_run:
            count = len(source_files)
            self.files_would_copy += count
            self.logger.debug(f"    [DRY RUN] Would copy {count} files for {modality}")
            return count

        # Extract and save metadata from first file before anonymization
        if self.metadata_extractor and self.metadata_dir:
            self._extract_and_save_metadata(
                source_files[0], patient_id, session_id, modality
            )

        copied = copy_and_anonymize_series(
            source_files, target_dir, patient_id, session_id, modality,
            metadata_extractor=self.metadata_extractor, logger=self.logger,
        )
        self.files_copied += copied
        return copied

    def _extract_and_save_metadata(
        self,
        dicom_path: Path,
        patient_id: str,
        session_id: str,
        modality: str
    ) -> bool:
        """Extract metadata from first DICOM file and save as JSON."""
        metadata = self.metadata_extractor.extract_metadata(dicom_path)
        if metadata is None:
            self.logger.warning(f"Failed to extract metadata from {dicom_path}")
            return False

        # Reuse save_metadata from MetadataExtractor
        # It expects patient_id without "sub-" prefix and session without "ses-" prefix
        pid = patient_id.replace("sub-", "")
        sid = session_id.replace("ses-", "")
        success = self.metadata_extractor.save_metadata(
            metadata, self.metadata_dir, pid, sid, modality
        )

        if success:
            self.metadata_saved += 1
            self.logger.debug(f"    Metadata saved for {patient_id}/{session_id}/{modality}")
        return success

    def _refuse_broken_files(
        self,
        source_files: List[Path],
        source_dir: Path,
        patient_id: str,
        session_id: str,
        modality: str,
    ) -> List[Path]:
        """Keep the usable files; record each refusal with its reason."""
        accepted: List[Path] = []
        for source_file in source_files:
            reason = validate_dicom_file(
                source_file, allowed_modalities=self.allowed_dicom_modalities)
            if reason is None:
                accepted.append(source_file)
                continue
            self.logger.error(
                f"    {patient_id}/{session_id}/{modality}: "
                f"{source_file.name} отклонён — {reason}")
            self.rejected_files.append({
                "patient_id": patient_id,
                "session_id": session_id,
                "modality": modality,
                "file": source_file.name,
                "path": str(source_file),
                "reason": reason,
            })

        refused = len(source_files) - len(accepted)
        if refused:
            self._rejected_by_dir[str(source_dir)] = (
                self._rejected_by_dir.get(str(source_dir), 0) + refused)
        return accepted

    def validate_copy(
        self,
        source_dir: Path,
        target_dir: Path,
        patient_id: str,
        session_id: str,
        modality: str
    ) -> bool:
        """
        Validate that slice count matches between source and target.

        Returns:
            True if validation passed
        """

        if self.dry_run:
            # Skip validation in dry run
            return True
        
        # Files refused as corrupted were never meant to be copied, so they
        # are not a mismatch. Anything else missing still is.
        source_count = (len(find_dicom_files(source_dir))
                        - self._rejected_by_dir.get(str(source_dir), 0))
        # Target is always written by copy_series() with a .dcm extension —
        # only the source side can have non-.dcm/extensionless DICOM (KI-029).
        target_count = len(list(target_dir.glob("*.dcm")))

        if source_count != target_count:
            error_msg = (
                f"{patient_id}/{session_id}/{modality}: "
                f"slice count mismatch (source: {source_count}, target: {target_count})"
            )
            self.logger.error(error_msg)
            self.validation_failed.append(error_msg)
            return False

        return True


def setup_logging(log_file: Optional[Path] = None) -> logging.Logger:
    """Stage logger "reorganize_folders"; handlers live on the root logger so worker and
    helper-module logs reach the stage log file too (KI-032)."""
    from utils.stage_logging import configure_stage_logging
    return configure_stage_logging(log_file, name="reorganize_folders")


def save_mapping_file(mapping_data: Dict, output_dir: Path):
    """Save dataset mapping to JSON file."""
    mapping_file = output_dir / 'dataset_mapping.json'
    with open(mapping_file, 'w') as f:
        json.dump(mapping_data, f, indent=2)


def save_validation_errors_report(rejected_files: List[Dict], output_dir: Path) -> Path:
    """Write the list of refused input files beside the other stage-01 reports.

    Written even when nothing was refused: an empty report states that the
    check ran and found nothing, which is not the same as no check at all.
    """
    report = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'stage': '01_reorganize_folders',
        'total_rejected': len(rejected_files),
        'rejected_files': rejected_files,
    }
    report_path = output_dir / '01_validation_errors.json'
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report_path


def save_deidentification_report(output_dir: Path, logger=None) -> Path:
    """Independent check that the formed study carries no personal data.

    Acceptance protocol, table 3, step 3. Sampled (one file per directory):
    every file of a series goes through the same de-identification call, and
    re-reading all ~440k files of a 500-patient run would cost minutes for
    no extra certainty. The on-demand check behind
    GET /api/deidentification/{run_id} scans everything.

    The watch list is the scanner's own (DICOM PS3.15), not the anonymiser's
    config — otherwise a tag forgotten in the config would be invisible to
    both, and the check would confirm itself.
    """
    from utils.deidentification import scan_tree, summarize

    report = scan_tree(output_dir, limit_per_dir=1)
    report = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'stage': '01_reorganize_folders',
        **report,
    }
    report_path = output_dir / '01_deidentification_report.json'
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    if logger:
        line = summarize(report)
        (logger.error if report['violations_total'] else logger.info)(line)
    return report_path


def save_completeness_report(completeness_data: Dict, output_dir: Path) -> Path:
    """Save completeness report as JSON in incomplete_data/ subfolder."""
    incomplete_dir = output_dir / 'incomplete_data'
    incomplete_dir.mkdir(parents=True, exist_ok=True)

    stats = completeness_data['statistics']
    total_sessions = stats['total_sessions'] or 1
    success_rate = stats['complete_sessions'] / total_sessions * 100

    report = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'stage': '01_reorganize_folders',
        'statistics': {**stats, 'success_rate_percent': round(success_rate, 1)},
        'incomplete_data': completeness_data['incomplete_patients'],
    }

    report_path = incomplete_dir / '01_reorganize_folders_incomplete_data.json'
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return report_path


def print_summary(
    mapping_data: Dict,
    completeness_data: Dict,
    deduplicator: SeriesDeduplicator,
    file_organizer: FileOrganizer,
    total_time: float,
    performance_metrics: Optional[Dict] = None,
    dry_run: bool = False,
    lesion_type: str = 'glioblastoma',
):
    """Print final summary report."""
    stats = completeness_data['statistics']

    # Modalities relevant for the active lesion type (same source of truth
    # as CompletenessChecker uses). Fallback to default if lesion_type unknown.
    try:
        _mods = set(load_lesion_type_config(lesion_type)['required_modalities'])
    except KeyError:
        _mods = CompletenessChecker.DEFAULT_REQUIRED_MODALITIES
    relevant_modalities = sorted(_mods)

    print("\n" + "=" * 60)
    print("=== Reorganization Summary ===")
    print("=" * 60)

    print("\n📊 Processing Statistics:")
    print(f"  • Patients processed: {stats['total_patients']}")
    print(f"  • Sessions created: {stats['total_sessions']}")

    # Count series by modality (initialize only modalities relevant for
    # this lesion_type, but accept any others encountered via setdefault).
    modality_counts: Dict[str, int] = {m: 0 for m in relevant_modalities}
    modality_slices: Dict[str, int] = {m: 0 for m in relevant_modalities}

    for patient_data in mapping_data['patients'].values():
        for session_data in patient_data['sessions'].values():
            for modality, series_data in session_data['series'].items():
                modality_counts.setdefault(modality, 0)
                modality_slices.setdefault(modality, 0)
                modality_counts[modality] += 1
                modality_slices[modality] += series_data.get('slice_count', 0)

    print(f"  • Series processed by modality:")
    for modality in relevant_modalities:
        print(f"    - {modality:4s}: {modality_counts.get(modality,0):3d} series "
              f"({modality_slices.get(modality,0):,} slices)")

    print(f"  • Duplicate series removed: {deduplicator.duplicates_removed}")

    if dry_run:
        total_files = getattr(file_organizer, 'files_would_copy', 0)
        print(f"  • Total files that would be copied: {total_files:,}")
    else:
        print(f"  • Total files copied: {file_organizer.files_copied:,}")
        metadata_saved = getattr(file_organizer, 'metadata_saved', 0)
        if metadata_saved:
            print(f"  • Metadata JSON files saved: {metadata_saved:,}")

    print("\n✅ Completeness Analysis:")
    if stats['total_patients']:
        complete_pct = stats['complete_patients'] / stats['total_patients'] * 100
    else:
        complete_pct = 0.0
    print(f"  • Complete patients: {stats['complete_patients']}/{stats['total_patients']} "
          f"({complete_pct:.1f}%)")

    if stats['total_sessions']:
        complete_sess_pct = stats['complete_sessions'] / stats['total_sessions'] * 100
    else:
        complete_sess_pct = 0.0
    print(f"  • Complete sessions: {stats['complete_sessions']}/{stats['total_sessions']} "
          f"({complete_sess_pct:.1f}%)")

    if completeness_data['incomplete_patients']:
        print(f"\n⚠️  Incomplete Data Found:")
        print(f"  • {stats['incomplete_patients']} patients with missing modalities:")

        for patient in completeness_data['incomplete_patients'][:5]:  # Show first 5
            print(f"    - {patient['patient_id']} (original: {patient['original_id']})")
            for session in patient['incomplete_sessions']:
                missing = ', '.join(session['missing'])
                print(f"      └─ {session['session_id']}: missing {missing}")

        if len(completeness_data['incomplete_patients']) > 5:
            remaining = len(completeness_data['incomplete_patients']) - 5
            print(f"    ... and {remaining} more")

        print(f"\n  📄 Detailed report: incomplete_data/01_reorganize_folders_incomplete_data.json")

    print("\n🔍 Validation:")
    if not file_organizer.validation_failed:
        print("  ✓ All copied series passed slice count validation")
    else:
        print(f"  ✗ {len(file_organizer.validation_failed)} series failed validation")
        print("    See log file for details")

    rejected = getattr(file_organizer, 'rejected_files', [])
    if not rejected:
        print("  ✓ Все входные файлы прошли проверку корректности DICOM")
    else:
        print(f"  ✗ Отклонено файлов как некорректные: {len(rejected)}")
        print("    Подробности: 01_validation_errors.json")

    print("\n⚡ Performance:")
    print(f"  • Total time: {total_time:.1f}s")
    
    patients_per_sec = stats['total_patients'] / total_time
    sessions_per_sec = stats['total_sessions'] / total_time
    print(f"  • Throughput: {patients_per_sec:.2f} patients/sec, "
          f"{sessions_per_sec:.2f} sessions/sec")
    
    if performance_metrics:
        if performance_metrics.get('cpu_avg'):
            print(f"  • CPU usage: avg {performance_metrics['cpu_avg']:.1f}%, "
                  f"peak {performance_metrics['cpu_max']:.1f}%")
        if performance_metrics.get('memory_avg_mb'):
            print(f"  • Memory usage: avg {performance_metrics['memory_avg_mb']:.1f}MB, "
                  f"peak {performance_metrics['memory_peak_mb']:.1f}MB")

    print("\n📁 Output:")
    print(f"  • BIDS directory: {mapping_data.get('output_dir', 'N/A')}")
    print(f"  • Mapping file: dataset_mapping.json")
    print(f"  • Incomplete data report: incomplete_data/01_reorganize_folders_incomplete_data.json")

    print("\n" + "=" * 60)

def _process_one_patient_core(
    patient_dir: Path,
    new_patient_id: str,
    modality_detector: 'ModalityDetector',
    scanner: 'DatasetScanner',
    grouper: 'SessionGrouper',
    deduplicator: 'SeriesDeduplicator',
    file_organizer: 'FileOrganizer',
    logger: logging.Logger,
    completeness_checker: 'CompletenessChecker',
    lesion_type: str = 'glioblastoma',
    include_incomplete: bool = False,
) -> Optional[Dict]:
    """
    Process one patient end-to-end: scan series → detect modalities →
    filter → group into sessions → dedupe → copy files into BIDS layout →
    validate.

    Returns:
        Per-patient dict in the unified format:
            {
                'original_id': str,
                'sessions': {ses-XXX: {...}},
                'duplicates_removed': int,
                'files_copied': int,
                'validation_failed': List[str],
                'metadata_saved': int,
            }
        Returns None if no valid series found (patient should be skipped).

    Caller is responsible for:
        - resolving new_patient_id via IDMapper.get_patient_id();
        - calling check_patient_exists() before this function (to honor
          --force semantics and counting skipped patients).
    """
    original_patient_id = patient_dir.name

    # Determine which modalities to copy for this lesion type
    try:
        required_modalities = set(load_lesion_type_config(lesion_type)['required_modalities'])
    except (KeyError, Exception):
        required_modalities = set(MODALITY_BIDS_SUFFIX.keys())

    # Scan series (now returns tuples: (series_dir, date_folder_name_or_None))
    series_entries = scanner.scan_patient_series(patient_dir)
    logger.debug(f"  Found {len(series_entries)} series entries (nested-aware)")

    # Process series
    series_list: List[SeriesInfo] = []
    for series_dir, date_folder_name in series_entries:
        # Priority: date from ancestor folder, else try parse from series_dir.name,
        # else fall back to the DICOM tags themselves (datasets that name folders
        # by protocol/series description instead of date — no folder in the
        # hierarchy carries a date, but the DICOM headers always do).
        date = scanner.parse_date_from_series_name(date_folder_name) if date_folder_name else None
        if not date:
            date = scanner.parse_date_from_series_name(series_dir.name)
        if not date:
            date = scanner.parse_date_from_dicom(series_dir)
            if date:
                logger.debug(f"  Date for {series_dir} resolved from DICOM tags: {date}")

        if not date:
            logger.warning(f"  Could not parse date from {series_dir}, its parent folders, or DICOM tags, skipping")
            continue

        # Detect modality
        modality, series_description, tech_meta = modality_detector.detect_modality(series_dir)

        # Filter: only copy modalities required for this lesion type
        if modality in MODALITY_BIDS_SUFFIX and modality in required_modalities:
            series_info = SeriesInfo(
                original_path=series_dir,
                patient_id=original_patient_id,
                date=date,
                modality=modality,
                series_description=series_description,
                slice_thickness_mm=tech_meta.get('slice_thickness_mm'),
                ti_ms=tech_meta.get('ti_ms'),
                has_contrast=tech_meta.get('has_contrast', False),
                is_derived_reconstruction=tech_meta.get('is_derived_reconstruction', False),
                series_time=tech_meta.get('series_time'),
            )
            series_info.slice_count = len(find_dicom_files(series_dir))
            series_list.append(series_info)
            logger.debug(f"  Series {series_dir}: {modality} ({series_info.slice_count} slices)")
        elif modality:
            logger.debug(f"  Series {series_dir}: {modality} (filtered out)")
        else:
            unrecognized_info = SeriesInfo(
                original_path=series_dir,
                patient_id=original_patient_id,
                date=date,
                modality=None,
                series_description=series_description,
            )
            unrecognized_info.slice_count = len(find_dicom_files(series_dir))
            series_list.append(unrecognized_info)
            logger.debug(f"  Series {series_dir}: unknown modality (retained as unrecognized)")

    if not series_list:
        logger.warning(f"  No valid series found for {original_patient_id}")
        return None

    # Snapshot duplicates_removed BEFORE this patient's deduplication, so
    # we can attribute per-patient delta correctly when the deduplicator
    # is shared across patients (sequential mode).
    dup_before = deduplicator.duplicates_removed
    files_before = file_organizer.files_copied
    metadata_before = file_organizer.metadata_saved
    val_failed_before = len(file_organizer.validation_failed)
    rejected_before = len(file_organizer.rejected_files)

    # Group by date into sessions
    sessions = grouper.group_by_date(series_list)
    logger.debug(f"  Grouped into {len(sessions)} sessions")

    # Deduplicate: keep best series per modality
    sessions = [deduplicator.deduplicate_session(s) for s in sessions]

    patient_data: Dict = {
        'original_id': original_patient_id,
        'sessions': {},
    }

    for session_idx, session in enumerate(sessions, 1):
        new_session_id = f"ses-{session_idx:03d}"
        logger.debug(f"  Session {new_session_id} (date: {session.date})")

        is_complete, missing_modalities = completeness_checker.check_session(session)
        route_to_incomplete = (not is_complete) and (not include_incomplete)

        session_data: Dict = {
            'original_date': session.date,
            'status': 'complete' if is_complete else 'incomplete',
            'series': {},
            'excluded_series': [
                {
                    'original_path': str(u.original_path),
                    'series_description': u.series_description,
                    'slice_count': u.slice_count,
                    'detected_modality': u.modality,
                    'reason': 'unrecognized' if u.modality is None else 'lost_deduplication',
                }
                for u in session.excluded_series
            ],
        }

        for modality, series in session.series.items():
            target_dir = file_organizer.create_bids_structure(
                new_patient_id, new_session_id, modality, incomplete=route_to_incomplete
            )

            copied = file_organizer.copy_series(
                series.original_path,
                target_dir,
                new_patient_id,
                new_session_id,
                modality,
            )

            file_organizer.validate_copy(
                series.original_path,
                target_dir,
                new_patient_id,
                new_session_id,
                modality,
            )

            session_data['series'][modality] = {
                'original_path': str(series.original_path),
                'slice_count': copied,
                'series_description': series.series_description,
            }

            logger.debug(f"    {modality}: {copied} files copied")

        patient_data['sessions'][new_session_id] = session_data

    # Per-patient deltas (compatible with both shared and per-patient components).
    patient_data['duplicates_removed'] = deduplicator.duplicates_removed - dup_before
    patient_data['files_copied'] = file_organizer.files_copied - files_before
    patient_data['metadata_saved'] = file_organizer.metadata_saved - metadata_before
    patient_data['validation_failed'] = list(file_organizer.validation_failed[val_failed_before:])
    patient_data['rejected_files'] = list(file_organizer.rejected_files[rejected_before:])

    return patient_data


def process_single_patient(
    patient_dir: Path,
    input_dir: Path,
    output_dir: Path,
    patient_mapping: Dict[str, str],  # original_id -> new_id
    log_level: int = logging.INFO,
    force: bool = False,
    dry_run: bool = False,
    tags_config: Optional[Dict] = None,
    metadata_dir: Optional[Path] = None,
    lesion_type: str = 'glioblastoma',
    include_incomplete: bool = False,
) -> PatientResult:
    """
    Process a single patient (designed to run in parallel).

    Thin wrapper around _process_one_patient_core: creates per-process
    components, resolves the new patient ID, checks existence, then
    delegates the actual work.

    Returns:
        PatientResult with one of three statuses:
            - "ok":      patient processed; data contains patient_data dict.
            - "skipped": already processed and --force not set.
            - "failed":  no valid series, or an exception occurred.
    """
    original_patient_id = patient_dir.name

    # A child of the stage logger with no handler of its own: its lines reach
    # the stage log file. It used to have its own StreamHandler and wrote to
    # stderr only, so per-patient detail never reached the log (KI-032).
    logger = logging.getLogger(f'reorganize_folders.patient_{original_patient_id}')
    logger.setLevel(log_level)

    try:
        new_patient_id = patient_mapping[original_patient_id]

        # Check if patient already processed
        if check_patient_exists(output_dir, new_patient_id, force, dry_run, logger):
            return {
                "status": "skipped",
                "patient_id": original_patient_id,
                "new_patient_id": None,
                "data": None,
                "reason": "already_exists",
            }

        # Initialize fresh components for this process
        scoring_config = load_series_scoring_config()
        modality_detector = ModalityDetector(
            logger, scoring_config=scoring_config, lesion_type=lesion_type)
        scanner = DatasetScanner(logger)
        grouper = SessionGrouper(logger)
        deduplicator = SeriesDeduplicator(logger, scoring_config=scoring_config)
        completeness_checker = CompletenessChecker(logger, lesion_type=lesion_type)
        _metadata_extractor = None
        if tags_config:
            _metadata_extractor = MetadataExtractor(tags_config, logger)

        file_organizer = FileOrganizer(
            output_dir, logger, dry_run=dry_run,
            metadata_extractor=_metadata_extractor, metadata_dir=metadata_dir,
            allowed_dicom_modalities=_acceptable_dicom_modalities(lesion_type),
        )

        logger.info(f"Processing {original_patient_id} -> {new_patient_id}")

        patient_data = _process_one_patient_core(
            patient_dir=patient_dir,
            new_patient_id=new_patient_id,
            modality_detector=modality_detector,
            scanner=scanner,
            grouper=grouper,
            deduplicator=deduplicator,
            file_organizer=file_organizer,
            logger=logger,
            completeness_checker=completeness_checker,
            lesion_type=lesion_type,
            include_incomplete=include_incomplete,
        )

        if patient_data is None:
            return {
                "status": "failed",
                "patient_id": original_patient_id,
                "new_patient_id": None,
                "data": None,
                "reason": "no_valid_series",
            }

        logger.info(f"Completed {original_patient_id}")
        return {
            "status": "ok",
            "patient_id": original_patient_id,
            "new_patient_id": new_patient_id,
            "data": patient_data,
            "reason": None,
        }

    except Exception as e:
        logger.error(f"Failed to process {original_patient_id}: {e}", exc_info=True)
        return {
            "status": "failed",
            "patient_id": original_patient_id,
            "new_patient_id": None,
            "data": None,
            "reason": f"exception: {e}",
        }

def check_patient_exists(output_dir: Path, patient_id: str, force: bool, dry_run: bool, logger: logging.Logger) -> bool:
    """
    Check if patient already processed and handle force flag.
    
    Args:
        output_dir: Output BIDS directory
        patient_id: New patient ID (e.g., 'sub-001')
        force: Force reprocessing flag
        dry_run: Dry run mode flag
        logger: Logger instance
        
    Returns:
        True if should skip processing, False if should process
    """
    if dry_run:
        # In dry run, always process to simulate
        return False

    # A patient may live either in the main tree (fully processed) or under
    # _incomplete/ (still incomplete after e.g. a manual relabel). Either
    # location counts as "already processed" for skip/force purposes —
    # otherwise requeue would silently re-scan raw DICOM from scratch and
    # discard any manual relabel work already written into _incomplete/.
    complete_dir = output_dir / patient_id
    incomplete_dir = output_dir / '_incomplete' / patient_id
    existing_dir = complete_dir if complete_dir.exists() else (incomplete_dir if incomplete_dir.exists() else None)

    if existing_dir is None:
        # Patient not processed yet
        return False

    if force:
        # Force flag set - delete existing and reprocess
        logger.info(f"  Force flag set: deleting existing {patient_id} ({existing_dir})")
        try:
            shutil.rmtree(existing_dir)
            return False  # Process after deletion
        except Exception as e:
            logger.error(f"  Failed to delete {existing_dir}: {e}")
            return True  # Skip if can't delete
    else:
        # Patient exists and no force flag - skip
        logger.info(f"  Skipping {patient_id}: already processed (use --force to reprocess)")
        return True
    
def load_existing_mapping(output_dir: Path, logger: logging.Logger) -> Dict:
    """
    Load existing mapping file if it exists.
    
    Args:
        output_dir: Output directory
        logger: Logger instance
        
    Returns:
        Existing mapping data or empty structure
    """
    mapping_file = output_dir / 'dataset_mapping.json'
    
    if not mapping_file.exists():
        logger.info("No existing mapping file found, starting fresh")
        return {
            'patients': {},
            'output_dir': str(output_dir),
            'created_at': datetime.now().isoformat()
        }
    
    try:
        with open(mapping_file, 'r') as f:
            existing_mapping = json.load(f)
        
        logger.info(f"Loaded existing mapping with {len(existing_mapping.get('patients', {}))} patients")
        
        # Update timestamp
        existing_mapping['updated_at'] = datetime.now().isoformat()
        
        return existing_mapping
        
    except Exception as e:
        logger.warning(f"Failed to load existing mapping: {e}, starting fresh")
        return {
            'patients': {},
            'output_dir': str(output_dir),
            'created_at': datetime.now().isoformat()
        }
    
def restore_id_mapper(mapping_data: Dict, logger: logging.Logger) -> IDMapper:
    """
    Restore IDMapper from existing mapping data.
    Continues numbering from last patient ID.
    
    Args:
        mapping_data: Existing mapping data with patients
        logger: Logger instance
        
    Returns:
        IDMapper with restored state
    """
    id_mapper = IDMapper()
    
    if not mapping_data.get('patients'):
        logger.info("No existing patients, starting from sub-001")
        return id_mapper
    
    # Extract all existing patient mappings
    for new_patient_id, patient_data in mapping_data['patients'].items():
        original_id = patient_data['original_id']
        
        # Add to mapper's internal dict
        id_mapper._patient_map[original_id] = new_patient_id
        
        # Extract counter from new_patient_id (e.g., 'sub-042' → 42)
        patient_num = int(new_patient_id.replace('sub-', ''))
        
        # Update counter to max seen
        if patient_num > id_mapper._patient_counter:
            id_mapper._patient_counter = patient_num
    
    logger.info(f"Restored IDMapper: {len(id_mapper._patient_map)} existing patients, "
               f"next will be sub-{id_mapper._patient_counter + 1:03d}")
    
    return id_mapper

def run_sequential(
    input_dir: Path,
    output_dir: Path,
    logger: logging.Logger,
    patient_dirs: Optional[List[Path]] = None,
    max_subjects: Optional[int] = None,
    benchmark: bool = False,
    results_dir: Optional[Path] = None,
    mode: str = 'sequential',
    workers: int = 1,
    force: bool = False,
    dry_run: bool = False,
    id_mapper: Optional[IDMapper] = None,
    tags_config: Optional[Dict] = None,
    metadata_dir: Optional[Path] = None,
    lesion_type: str = 'glioblastoma',
    include_incomplete: bool = False,
) -> Tuple[Dict, Dict, SeriesDeduplicator, 'FileOrganizer', Optional[Dict], Dict[str, int]]:
    """
    Run sequential processing (baseline).

    Returns:
        (mapping_data, completeness_data, deduplicator, file_organizer,
         performance_metrics, run_counters)
        where run_counters = {"successful": N, "skipped": N, "failed": N,
                              "failed_patients": [(orig_id, reason), ...]}.
    """
    # Initialize components
    scoring_config = load_series_scoring_config()
    modality_detector = ModalityDetector(
        logger, scoring_config=scoring_config, lesion_type=lesion_type)
    # Use provided id_mapper or create new one
    if id_mapper is None:
        id_mapper = IDMapper()
    scanner = DatasetScanner(logger)
    grouper = SessionGrouper(logger)
    deduplicator = SeriesDeduplicator(logger, scoring_config=scoring_config)
    completeness_checker = CompletenessChecker(logger, lesion_type=lesion_type)
    # Create metadata extractor if config provided
    _metadata_extractor = None
    if tags_config:
        _metadata_extractor = MetadataExtractor(tags_config, logger)
    
    file_organizer = FileOrganizer(
        output_dir, logger, dry_run=dry_run,
        metadata_extractor=_metadata_extractor, metadata_dir=metadata_dir,
        allowed_dicom_modalities=_acceptable_dicom_modalities(lesion_type),
    )

    # Initialize mapping data - load existing or create new
    mapping_data = load_existing_mapping(output_dir, logger)
    
    # Track statistics for this run
    patients_processed_this_run = 0
    patients_skipped_this_run = 0
    patients_failed_this_run = 0
    failed_patients: List[Tuple[str, str]] = []  # (original_id, reason)

    # Start performance monitoring
    monitor = None
    if benchmark:
        monitor = PerformanceMonitor(enabled=True)
        monitor.start()
        logger.info("Performance monitoring started")

    # Scan dataset
    logger.info("Scanning input directory...")
    
    if patient_dirs is None:
        # Scan all patients if not provided
        patient_dirs = scanner.scan_dataset(input_dir)
        
        if max_subjects and len(patient_dirs) > max_subjects:
            patient_dirs = patient_dirs[:max_subjects]
            logger.info(f"Limited to {max_subjects} patients")
    
    logger.info(f"Processing {len(patient_dirs)} patients")

    # Process each patient
    for patient_idx, patient_dir in enumerate(patient_dirs, 1):
        original_patient_id = patient_dir.name
        new_patient_id = id_mapper.get_patient_id(original_patient_id)

        logger.info(f"Processing patient {patient_idx}/{len(patient_dirs)}: "
                    f"{original_patient_id} -> {new_patient_id}")

        # Check if patient already processed
        if check_patient_exists(output_dir, new_patient_id, force, dry_run, logger):
            patients_skipped_this_run += 1
            continue

        patient_data = _process_one_patient_core(
            patient_dir=patient_dir,
            new_patient_id=new_patient_id,
            modality_detector=modality_detector,
            scanner=scanner,
            grouper=grouper,
            deduplicator=deduplicator,
            file_organizer=file_organizer,
            logger=logger,
            completeness_checker=completeness_checker,
            lesion_type=lesion_type,
            include_incomplete=include_incomplete,
        )

        if patient_data is None:
            # No valid series for this patient — already logged inside.
            patients_failed_this_run += 1
            failed_patients.append((original_patient_id, "no_valid_series"))
            continue

        # Drop per-patient stats fields before persisting: aggregate stats
        # live on the shared file_organizer / deduplicator components and
        # are reported separately. This keeps mapping_data['patients'][*]
        # format identical between sequential and parallel modes.
        patient_data.pop('duplicates_removed', None)
        patient_data.pop('files_copied', None)
        patient_data.pop('metadata_saved', None)
        patient_data.pop('validation_failed', None)
        patient_data.pop('rejected_files', None)

        mapping_data['patients'][new_patient_id] = patient_data
        patients_processed_this_run += 1

    # Check completeness
    logger.info("Checking data completeness...")
    completeness_data = completeness_checker.generate_completeness_report(mapping_data)

    # Stop monitoring and collect metrics
    performance_metrics = None
    if monitor:
        monitor.stop()
        performance_metrics = monitor.get_metrics()
        logger.info("Performance monitoring stopped")

    # Log statistics for this run
    total_patients_in_mapping = len(mapping_data['patients'])
    logger.info("="*60)
    logger.info("Run statistics:")
    logger.info(f"  Patients in this run: {len(patient_dirs)}")
    logger.info(f"  New patients processed: {patients_processed_this_run}")
    logger.info(f"  Existing patients skipped: {patients_skipped_this_run}")
    logger.info(f"  Patients failed: {patients_failed_this_run}")
    logger.info(f"  Total patients in mapping: {total_patients_in_mapping}")
    logger.info("="*60)

    run_counters = {
        "successful": patients_processed_this_run,
        "skipped": patients_skipped_this_run,
        "failed": patients_failed_this_run,
        "failed_patients": failed_patients,
    }

    return (
        mapping_data,
        completeness_data,
        deduplicator,
        file_organizer,
        performance_metrics,
        run_counters,
    )

def run_parallel(
    input_dir: Path,
    output_dir: Path,
    logger: logging.Logger,
    workers: int = 4,
    patient_dirs: Optional[List[Path]] = None,
    max_subjects: Optional[int] = None,
    benchmark: bool = False,
    results_dir: Optional[Path] = None,
    mode: str = 'parallel',
    force: bool = False,
    dry_run: bool = False,
    id_mapper: Optional[IDMapper] = None,
    tags_config: Optional[Dict] = None,
    metadata_dir: Optional[Path] = None,
    lesion_type: str = 'glioblastoma',
    include_incomplete: bool = False,
) -> Tuple[Dict, Dict, int, 'FileOrganizer', Optional[Dict], Dict[str, int]]:
    """
    Run parallel processing using multiprocessing.

    Returns:
        (mapping_data, completeness_data, total_duplicates_removed,
         file_organizer_stats, performance_metrics, run_counters)
        where run_counters = {"successful": N, "skipped": N, "failed": N,
                              "failed_patients": [(orig_id, reason), ...]}.
    """
    # Start performance monitoring
    monitor = None
    if benchmark:
        monitor = PerformanceMonitor(enabled=True)
        monitor.start()
        logger.info("Performance monitoring started")
    
    # Initialize components
    scanner = DatasetScanner(logger)
    # Use provided id_mapper or create new one
    if id_mapper is None:
        id_mapper = IDMapper()
    completeness_checker = CompletenessChecker(logger, lesion_type=lesion_type)
    
    # Scan dataset
    logger.info("Scanning input directory...")
    
    if patient_dirs is None:
        # Scan all patients if not provided
        patient_dirs = scanner.scan_dataset(input_dir)
        
        if max_subjects and len(patient_dirs) > max_subjects:
            patient_dirs = patient_dirs[:max_subjects]
            logger.info(f"Limited to {max_subjects} patients")
    
    logger.info(f"Processing {len(patient_dirs)} patients")
    
    # Pre-create patient ID mapping (must be done before parallel processing)
    logger.info("Creating patient ID mapping...")
    patient_mapping = {}
    for patient_dir in patient_dirs:
        original_id = patient_dir.name
        new_id = id_mapper.get_patient_id(original_id)
        patient_mapping[original_id] = new_id
    
    logger.info(f"Processing {len(patient_dirs)} patients with {workers} workers...")
    
    # Create partial function with fixed arguments
    process_func = partial(
        process_single_patient,
        input_dir=input_dir,
        output_dir=output_dir,
        patient_mapping=patient_mapping,
        # INFO: one 'Processing'/'Completed' pair per patient in the stage log,
        # tagged with the worker's process name (KI-032).
        log_level=logging.INFO,
        force=force,
        dry_run=dry_run,
        tags_config=tags_config,
        metadata_dir=metadata_dir,
        lesion_type=lesion_type,
        include_incomplete=include_incomplete,
    )

    # Map worker status strings to counter keys. "ok" → "successful".
    STATUS_TO_COUNTER = {"ok": "successful", "skipped": "skipped", "failed": "failed"}

    # Process patients in parallel
    results: List[PatientResult] = []
    counters = {"successful": 0, "skipped": 0, "failed": 0}
    failed_patients: List[Tuple[str, str]] = []  # (original_id, reason)

    from utils.stage_logging import worker_initargs, worker_initializer
    with mp.Pool(processes=workers, initializer=worker_initializer,
                 initargs=worker_initargs()) as pool:
        for pr in pool.imap_unordered(process_func, patient_dirs):
            results.append(pr)
            status = pr.get("status", "failed")
            patient_id = pr.get("patient_id", "?")
            reason = pr.get("reason")
            counters[STATUS_TO_COUNTER.get(status, "failed")] += 1
            if status == "failed":
                failed_patients.append((patient_id, reason or "unknown"))
                logger.warning(f"Patient {patient_id} failed: {reason}")
            elif status == "skipped":
                logger.info(f"Patient {patient_id} skipped: {reason}")
            done = len(results)
            logger.info(f"Progress: {done}/{len(patient_dirs)} patients processed")

    logger.info(
        f"Parallel run done: ok={counters['successful']}, "
        f"skipped={counters['skipped']}, failed={counters['failed']}"
    )

    # Aggregate results
    logger.info("Aggregating results...")
    mapping_data = load_existing_mapping(output_dir, logger)

    total_duplicates_removed = 0
    total_files_copied = 0
    total_metadata_saved = 0
    all_validation_failed: List[str] = []
    all_rejected_files: List[Dict] = []

    for pr in results:
        if pr.get("status") != "ok":
            continue
        patient_data = pr.get("data")
        new_patient_id = pr.get("new_patient_id")
        if patient_data is None or new_patient_id is None:
            continue
        # Extract and remove processing stats
        duplicates = patient_data.pop('duplicates_removed', 0)
        files_copied = patient_data.pop('files_copied', 0)
        metadata_saved = patient_data.pop('metadata_saved', 0)
        validation_failed = patient_data.pop('validation_failed', [])
        rejected_files = patient_data.pop('rejected_files', [])

        total_duplicates_removed += duplicates
        total_files_copied += files_copied
        total_metadata_saved += metadata_saved
        all_validation_failed.extend(validation_failed)
        all_rejected_files.extend(rejected_files)

        mapping_data['patients'][new_patient_id] = patient_data

    # Create a mock FileOrganizer for stats (parallel doesn't use single organizer)
    class FileOrganizerStats:
        def __init__(self, files_copied, validation_failed, metadata_saved,
                     rejected_files):
            self.files_copied = files_copied
            self.validation_failed = validation_failed
            self.metadata_saved = metadata_saved
            self.rejected_files = rejected_files

    file_organizer = FileOrganizerStats(
        total_files_copied, all_validation_failed, total_metadata_saved,
        all_rejected_files
    )

    run_counters = {**counters, "failed_patients": failed_patients}
    
    # Check completeness
    logger.info("Checking data completeness...")
    completeness_data = completeness_checker.generate_completeness_report(mapping_data)
    
    # Stop monitoring and collect metrics
    performance_metrics = None
    if monitor:
        monitor.stop()
        performance_metrics = monitor.get_metrics()
        logger.info("Performance monitoring stopped")

    return (
        mapping_data,
        completeness_data,
        total_duplicates_removed,
        file_organizer,
        performance_metrics,
        run_counters,
    )


def main():
    parser = argparse.ArgumentParser(
        description='Reorganize source dataset (UPENN-GBM, MS-clinical, etc.) to BIDS format'
    )
    parser.add_argument(
        'input_dir',
        type=Path,
        help='Input UPENN-GBM directory'
    )
    parser.add_argument(
        'output_dir',
        type=Path,
        help='Output BIDS directory'
    )
    parser.add_argument(
        '--mode',
        choices=['sequential', 'parallel'],
        default='sequential',
        help='Processing mode (default: sequential)'
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=1,
        help='Number of parallel workers (default: 1)'
    )
    parser.add_argument(
        '--log_file',
        type=Path,
        default=None,
        help='Path to log file'
    )
    parser.add_argument(
        '--dry_run',
        action='store_true',
        help='Simulate without copying files'
    )
    parser.add_argument(
        "--max-subjects",
        type=int,
        default=None,
        help="Maximum number of subjects to process (for testing)"
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Force reprocessing: delete existing patient directories and reprocess'
    )
    parser.add_argument(
        '--include-incomplete',
        action='store_true',
        help='Disable the completeness gate: write incomplete sessions to the '
             'main tree instead of _incomplete/ (old behavior, process everything)'
    )
    parser.add_argument(
        '--benchmark',
        action='store_true',
        help='Enable performance benchmarking'
    )
    parser.add_argument(
        '--results_dir',
        type=Path,
        default=Path('results'),
        help='Directory for benchmark results (default: results)'
    )
    parser.add_argument(
        '--config',
        type=Path,
        default=None,
        help='Path to DICOM tags YAML config for metadata extraction and anonymization'
    )
    parser.add_argument(
        '--metadata-dir',
        type=Path,
        default=None,
        help='Output directory for extracted metadata JSON files'
    )
    parser.add_argument(
        '--lesion-type',
        type=str,
        default='glioblastoma',
        choices=known_lesion_types(),
        help='Lesion type from configs/lesion_types.yaml. It decides which '
             'modalities are required and which stages run.'
    )
    parser.add_argument(
        '--numbering-scope',
        type=str,
        default=None,
        help='BIDS numbering space (utils.bids_allocator): "ds:<id>" for a '
             'Kappa dataset, "local:<lesion_type>"/"pending:<run_id>" '
             'otherwise. Set by the web backend (backend/numbering.py) at '
             'run start. Omitted for a bare CLI run, which falls back to '
             'lesion_type-scoped numbering.'
    )

    args = parser.parse_args()

    # Validate inputs
    if not args.input_dir.exists():
        print(f"Error: Input directory does not exist: {args.input_dir}")
        sys.exit(1)

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Setup logging
    if args.log_file is None:
        args.log_file = args.output_dir / 'reorganize.log'

    logger = setup_logging(args.log_file)

    logger.info("=" * 60)
    logger.info("Starting dataset reorganization")
    logger.info("=" * 60)
    logger.info(f"Input directory: {args.input_dir}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info(f"Mode: {args.mode}")
    logger.info(f"Workers: {args.workers}")
    logger.info(f"Log file: {args.log_file}")

    # Load tags config for anonymization
    tags_config = None
    metadata_dir = None
    if args.config:
        if not args.config.exists():
            logger.error(f"Tags config not found: {args.config}")
            sys.exit(1)
        with open(args.config, 'r') as f:
            tags_config = yaml.safe_load(f)
        logger.info(f"Tags config loaded: {args.config}")

        metadata_dir = args.metadata_dir if args.metadata_dir else (args.output_dir.parent / 'metadata')
        metadata_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Metadata output: {metadata_dir}")
        logger.info("Anonymization ENABLED")
    else:
        logger.info("Anonymization DISABLED (no --config provided)")

    if args.dry_run:
        logger.warning("DRY RUN MODE - No files will be copied")
        print("\n⚠️  DRY RUN MODE - Simulation only, no files will be copied\n")
        # Don't return - continue with dry run processing

    # Start processing
    start_time = datetime.now()

    # Scan dataset to get all patient directories
    logger.info("Scanning dataset for patients...")
    scanner = DatasetScanner(logger)
    all_patient_dirs = scanner.scan_dataset(args.input_dir)

    if args.max_subjects:
        all_patient_dirs = all_patient_dirs[:args.max_subjects]
        logger.info(f"Limited to {args.max_subjects} patients")

    logger.info(f"Total patients to process: {len(all_patient_dirs)}")
    logger.info("=" * 60)

    # Initialize IDMapper. With a lesion_type (always set here) the persistent
    # SQLite allocator is the source of truth: it keeps sub-NNN stable per patient
    # across runs and continues numbering for new patients (scoped per lesion_type
    # = per Kappa dataset). The legacy per-run json restore is bypassed in this
    # mode — restoring it would re-seed the in-memory cache and shadow the DB.
    if args.lesion_type:
        id_mapper = IDMapper(lesion_type=args.lesion_type, scope=args.numbering_scope)
        from utils.bids_allocator import get_allocations, local_scope
        scope = args.numbering_scope or local_scope(args.lesion_type)
        already = get_allocations(scope)
        logger.info(
            f"BIDS allocator (scope={scope}): "
            f"{len(already)} patient(s) already allocated; new patients continue "
            f"from the next free number")
    else:
        existing_mapping = load_existing_mapping(args.output_dir, logger)
        id_mapper = restore_id_mapper(existing_mapping, logger)

    if args.mode == 'sequential':
        (
            mapping_data,
            completeness_data,
            deduplicator,
            file_organizer,
            performance_metrics,
            run_counters,
        ) = run_sequential(
            args.input_dir,
            args.output_dir,
            logger,
            patient_dirs=all_patient_dirs,
            max_subjects=None,
            benchmark=args.benchmark,
            results_dir=args.results_dir,
            mode=args.mode,
            workers=args.workers,
            force=args.force,
            dry_run=args.dry_run,
            id_mapper=id_mapper,
            tags_config=tags_config,
            metadata_dir=metadata_dir,
            lesion_type=args.lesion_type,
            include_incomplete=args.include_incomplete,
        )
        dedup_stats = deduplicator
        file_organizer_stats = file_organizer

    else:
        (
            mapping_data,
            completeness_data,
            total_duplicates_removed,
            file_organizer,
            performance_metrics,
            run_counters,
        ) = run_parallel(
            args.input_dir,
            args.output_dir,
            logger,
            workers=args.workers,
            patient_dirs=all_patient_dirs,
            max_subjects=None,
            benchmark=args.benchmark,
            results_dir=args.results_dir,
            mode=args.mode,
            force=args.force,
            dry_run=args.dry_run,
            id_mapper=id_mapper,
            tags_config=tags_config,
            metadata_dir=metadata_dir,
            lesion_type=args.lesion_type,
            include_incomplete=args.include_incomplete,
        )

        class _DeduplicatorStats:
            def __init__(self, n):
                self.duplicates_removed = n

        dedup_stats = _DeduplicatorStats(total_duplicates_removed)
        file_organizer_stats = file_organizer

    end_time = datetime.now()
    total_time = (end_time - start_time).total_seconds()

    logger.info("\n" + "=" * 60)
    logger.info("PROCESSING COMPLETED")
    logger.info("=" * 60)

    # Save outputs
    if args.dry_run:
        logger.info("[DRY RUN] Would save mapping file...")
        logger.info("[DRY RUN] Would save completeness report...")
        print("\n📄 [DRY RUN] Reports not saved (use without --dry_run to save)")
    else:
        logger.info("Saving mapping file...")
        save_mapping_file(mapping_data, args.output_dir)

        logger.info("Saving completeness report...")
        save_completeness_report(completeness_data, args.output_dir)

        # Refused input files (acceptance protocol, table 19). Written even
        # when empty: that states the check ran and found nothing.
        logger.info("Saving input validation report...")
        save_validation_errors_report(
            list(getattr(file_organizer, 'rejected_files', [])), args.output_dir)

        logger.info("Checking de-identification of the formed study...")
        save_deidentification_report(args.output_dir, logger)

    # Save benchmark metrics
    if args.benchmark and performance_metrics:
        logger.info("Saving benchmark metrics...")

        args.results_dir.mkdir(parents=True, exist_ok=True)

        stats = completeness_data['statistics']
        total_patients = stats['total_patients']
        total_sessions = stats['total_sessions']

        total_series = sum(
            len(patient_data['sessions'][session_id]['series'])
            for patient_data in mapping_data['patients'].values()
            for session_id in patient_data['sessions']
        )

        time_per_patient = total_time / total_patients if total_patients > 0 else 0
        throughput_patients = total_patients / total_time if total_time > 0 else 0

        benchmark_logger = BenchmarkLogger(args.results_dir)
        baseline_time = benchmark_logger.get_baseline_time()

        speedup = None
        efficiency = None
        if args.mode == 'sequential' and args.workers == 1:
            speedup = 1.0
            efficiency = 1.0
        elif baseline_time:
            speedup = baseline_time / time_per_patient
            efficiency = speedup / args.workers if args.workers > 0 else None

        experiment_id = f"{args.mode}_w{args.workers}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        attempted = run_counters["successful"] + run_counters["failed"]
        metrics = ExperimentMetrics(
            experiment_id=experiment_id,
            timestamp=datetime.now().isoformat(),
            mode=args.mode if not args.dry_run else f"{args.mode}_dryrun",
            workers=args.workers,
            total_series=attempted,
            successful=run_counters["successful"],
            failed=run_counters["failed"],
            skipped=run_counters["skipped"],
            total_time=total_time,
            time_per_series=time_per_patient,
            throughput=throughput_patients,
            cpu_avg=performance_metrics.get('cpu_avg'),
            cpu_max=performance_metrics.get('cpu_max'),
            memory_avg_mb=performance_metrics.get('memory_avg_mb'),
            memory_peak_mb=performance_metrics.get('memory_peak_mb'),
            speedup=speedup,
            efficiency=efficiency,
        )

        benchmark_logger.log_metrics(metrics)

        logger.info(f"Benchmark metrics saved to {args.results_dir / 'metrics.csv'}")
        logger.info(f"  Total time: {total_time:.2f}s")
        logger.info(f"  Patients: {total_patients} ({time_per_patient:.2f}s each)")
        logger.info(f"  Sessions: {total_sessions}")
        logger.info(f"  Series: {total_series}")
        logger.info(f"  Throughput: {throughput_patients:.2f} patients/sec")
        if performance_metrics.get('cpu_avg'):
            logger.info(f"  CPU: avg {performance_metrics['cpu_avg']:.1f}%, "
                        f"peak {performance_metrics['cpu_max']:.1f}%")
        if performance_metrics.get('memory_avg_mb'):
            logger.info(f"  Memory: avg {performance_metrics['memory_avg_mb']:.1f}MB, "
                        f"peak {performance_metrics['memory_peak_mb']:.1f}MB")
        if speedup:
            logger.info(f"  Speedup: {speedup:.2f}x")
        if efficiency:
            logger.info(f"  Efficiency: {efficiency:.1f}%")

    # Print summary
    print_summary(
        mapping_data,
        completeness_data,
        dedup_stats,
        file_organizer_stats,
        total_time,
        performance_metrics,
        dry_run=args.dry_run,
        lesion_type=args.lesion_type,
    )

    # Per-status run summary
    logger.info(
        "Run counters: ok=%d, skipped=%d, failed=%d",
        run_counters["successful"],
        run_counters["skipped"],
        run_counters["failed"],
    )
    if run_counters["failed_patients"]:
        logger.warning("Failed patients (%d):", len(run_counters["failed_patients"]))
        for orig_id, reason in run_counters["failed_patients"]:
            logger.warning("  - %s: %s", orig_id, reason)

    logger.info("=" * 60)
    logger.info("Dataset reorganization completed")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()