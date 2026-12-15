"""
Lobar localization analysis module.

Computes overlap between segmentation mask and lobar atlas to determine
anatomical localization of brain lesions by lobe.
"""

import json
import logging
import numpy as np
import nibabel as nib
from pathlib import Path
from typing import Dict, Optional

from atlas_resample import resample_to_grid
from anatomical_analyzer_base import AnatomicalAnalyzerBase

logger = logging.getLogger(__name__)


def native_volume_mm3(mask_path: Path) -> Optional[float]:
    """Объём поражения по НАТИВНОЙ маске этапа 07, мм³, или None.

    Зачем: анализ локализации обязан идти в пространстве атласа — атлас живёт
    там. Но объём, измеренный в этом же пространстве, верен только пока
    преобразование сохраняет объём. Жёсткая регистрация его сохраняет
    (поворот и сдвиг), аффинная — нет: на нашем пациенте переход Rigid →
    Affine растянул мозг до 103% объёма шаблона, и опухоль в отчёте выросла
    со 100.5 до 142.3 см³ при неизменных 95-98 см³ в нативном пространстве.

    Опорная модальность зашита в имя маски (`..._t1c_segmask.nii.gz`), и
    соседний файл `..._t1c_segmask_native_t1c.nii.gz` — она же в исходной
    геометрии пациента. Берём именно его: нативные маски других модальностей
    лежат на своих сетках и дали бы другой объём.
    """
    name = mask_path.name
    if not name.endswith("_segmask.nii.gz"):
        return None
    stem = name[: -len("_segmask.nii.gz")]
    modality = stem.rsplit("_", 1)[-1]
    native = mask_path.parent / f"{stem}_segmask_native_{modality}.nii.gz"
    if not native.is_file():
        logger.info(f"  Нативной маски {native.name} нет — объём останется атласным")
        return None
    try:
        img = nib.load(str(native))
        voxels = int((np.asarray(img.dataobj) > 0).sum())
        voxel_volume = float(np.prod(img.header.get_zooms()[:3]))
    except Exception as exc:  # noqa: BLE001 — отчёт важнее точной причины
        logger.warning(f"  Не удалось прочитать {native.name}: {exc}")
        return None
    return voxels * voxel_volume


class LobarAnalyzer(AnatomicalAnalyzerBase):
    """Analyzes anatomical localization of lesions using a lobar atlas."""

    def __init__(self, atlas_path: Path, mapping_path: Path, 
                 seg_classes: Optional[Dict] = None):
        """
        Args:
            atlas_path: Path to lobar atlas NIfTI (in same space as segmentation)
            mapping_path: Path to lobar_mapping.json
            seg_classes: Dict of {label_int: {name_en, name_ru}} for segmentation classes
        """
        self.atlas_path = atlas_path
        self.mapping = self._load_mapping(mapping_path)
        self.seg_classes = seg_classes or {
            1: {"name_en": "NCR", "name_ru": "Некротическое ядро"},
            2: {"name_en": "ED",  "name_ru": "Перитуморальный отёк"},
            3: {"name_en": "NET", "name_ru": "Неусиливающаяся опухоль"},
            4: {"name_en": "ET",  "name_ru": "Усиливающаяся опухоль"},
        }

        # Load atlas once
        logger.info(f"Loading lobar atlas: {atlas_path}")
        atlas_nii = nib.load(str(atlas_path))
        self.atlas_data = np.asarray(atlas_nii.dataobj).astype(int)
        self.atlas_voxel_volume = float(np.prod(atlas_nii.header.get_zooms()[:3]))
        logger.info(f"Atlas shape: {self.atlas_data.shape}, "
                     f"voxel volume: {self.atlas_voxel_volume:.4f} mm³")

        # Build lobe label sets from mapping
        self.lobe_labels = self._build_lobe_labels()

    @staticmethod
    def _load_mapping(mapping_path: Path) -> Dict:
        with open(mapping_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _build_lobe_labels(self) -> Dict[str, set]:
        """Build {lobe_name: set(atlas_labels)} from mapping."""
        lobe_labels = {}
        for label_str, region_info in self.mapping["regions"].items():
            lobe = region_info["lobe"]
            if lobe not in lobe_labels:
                lobe_labels[lobe] = set()
            lobe_labels[lobe].add(int(label_str))
        return lobe_labels

    def _resample_atlas_to_mask(self, mask_nii) -> Optional[np.ndarray]:
        """Resample atlas to match mask grid using nearest-neighbor."""
        resampled = resample_to_grid(
            self.atlas_path,
            target_affine=mask_nii.affine,
            target_shape=mask_nii.shape[:3],
        )
        if resampled is not None:
            logger.info(f"  Resampled atlas: {resampled.shape}, "
                        f"non-zero: {(resampled > 0).sum()}")
        return resampled

    def analyze_mask(self, mask_path: Path) -> Optional[Dict]:
        """
        Analyze a single segmentation mask against the lobar atlas.
        
        Args:
            mask_path: Path to segmentation mask NIfTI
            
        Returns:
            Dict with localization report or None on failure
        """
        try:
            mask_nii = nib.load(str(mask_path))
            mask_data = np.asarray(mask_nii.dataobj).astype(int)
            mask_voxel_volume = float(np.prod(mask_nii.header.get_zooms()[:3]))

            # Resample atlas to mask grid if shapes differ
            atlas_data = self.atlas_data
            if mask_data.shape != atlas_data.shape:
                logger.info(
                    f"  Resampling atlas {atlas_data.shape} -> {mask_data.shape}")
                atlas_data = self._resample_atlas_to_mask(mask_nii)
                if atlas_data is None:
                    return None

            # Tumor Core mask (TC = all non-zero labels EXCEPT edema label 2).
            # Using TC here means total_lesion and percent_of_lesion are consistent
            # with the RANO "tumor volume" definition — edema is tracked per-class
            # in the breakdown but does NOT inflate the totals/percentages.
            # For non-glio masks (e.g. MS binary label 1) this makes no difference.
            ED_LABEL = 2
            core_mask = (mask_data > 0) & (mask_data != ED_LABEL)
            total_lesion_voxels = int(core_mask.sum())

            if total_lesion_voxels == 0:
                logger.warning(f"No lesion voxels in {mask_path.name}")
                return self._empty_report(mask_path, mask_voxel_volume)

            # Абсолютные объёмы пересчитываются к нативной маске, доли — нет.
            #
            # Доли верны в любом пространстве: это отношение счётчиков вокселей
            # внутри одного пространства, масштаб сокращается. А вот кубические
            # сантиметры в растянутом аффинной регистрацией мозге — уже не объём
            # опухоли пациента, и именно их читает врач.
            #
            # Пустая нативная маска (масштаб 0) — признак сбоя этапа 07, а не
            # нулевой опухоли: такой множитель стёр бы объём из отчёта.
            # Множитель считается по ПОЛНОЙ маске в обоих пространствах: это
            # свойство преобразования, а не набора классов. Поделив ядро
            # (без отёка) на полный нативный объём, мы получили бы отношение
            # «всё к ядру» — на живом пациенте это дало 3.06 вместо 0.97.
            native_mm3 = native_volume_mm3(mask_path)
            atlas_all_mm3 = float((mask_data > 0).sum()) * mask_voxel_volume
            atlas_total_mm3 = total_lesion_voxels * mask_voxel_volume
            if native_mm3 and atlas_all_mm3 > 0:
                volume_scale = native_mm3 / atlas_all_mm3
                volume_space = "native"
            else:
                volume_scale = 1.0
                volume_space = "atlas"

            def _mm3(voxels: int) -> float:
                return voxels * mask_voxel_volume * volume_scale

            # Per-lobe, per-class analysis
            lobe_results = {}
            for lobe_name, atlas_labels in self.lobe_labels.items():
                lobe_info = self.mapping["lobes"][lobe_name]

                # Create binary mask for this lobe
                lobe_mask = np.isin(atlas_data, list(atlas_labels))

                # Overlap with Tumor Core (TC) for totals and percentages
                lobe_core_voxels = int((core_mask & lobe_mask).sum())

                # Per-class breakdown includes ALL classes (even ED for reference)
                class_breakdown = {}
                for cls_label, cls_info in self.seg_classes.items():
                    cls_mask = (mask_data == cls_label) & lobe_mask
                    cls_voxels = int(cls_mask.sum())
                    if cls_voxels > 0:
                        class_breakdown[str(cls_label)] = {
                            "name_en": cls_info["name_en"],
                            "name_ru": cls_info["name_ru"],
                            "voxel_count": cls_voxels,
                            "volume_mm3": round(_mm3(cls_voxels), 2),
                            "volume_cm3": round(_mm3(cls_voxels) / 1000, 4),
                        }

                if lobe_core_voxels == 0 and not class_breakdown:
                    continue

                lobe_results[lobe_name] = {
                    "name_en": lobe_info["name_en"],
                    "name_ru": lobe_info["name_ru"],
                    "color": lobe_info["color"],
                    "total_voxels": lobe_core_voxels,
                    "total_volume_mm3": round(_mm3(lobe_core_voxels), 2),
                    "total_volume_cm3": round(_mm3(lobe_core_voxels) / 1000, 4),
                    "percent_of_lesion": round(lobe_core_voxels / total_lesion_voxels * 100, 2),
                    "classes": class_breakdown,
                }

            # Sort by volume descending
            lobe_results = dict(
                sorted(lobe_results.items(),
                       key=lambda x: x[1]["total_voxels"], reverse=True)
            )

            report = {
                "mask_file": mask_path.name,
                "atlas_name": self.mapping["atlas_name"],
                "voxel_volume_mm3": round(mask_voxel_volume, 4),
                "total_lesion_voxels": total_lesion_voxels,
                "total_lesion_volume_mm3": round(_mm3(total_lesion_voxels), 2),
                "total_lesion_volume_cm3": round(_mm3(total_lesion_voxels) / 1000, 4),
                # Откуда взят объём и во сколько раз он отличается от атласного.
                # Молча подменять единицу измерения нельзя: отчёт читает врач.
                "volume_space": volume_space,
                "volume_scale_factor": round(volume_scale, 4),
                "atlas_space_volume_mm3": round(atlas_total_mm3, 2),
                "lobes": lobe_results,
            }

            affected_lobes = [v["name_ru"] for v in lobe_results.values()]
            logger.info(f"  {mask_path.name}: lesion in {', '.join(affected_lobes)}")

            return report

        except Exception as e:
            logger.error(f"Failed to analyze {mask_path.name}: {e}")
            return None

    def _empty_report(self, mask_path: Path, voxel_volume: float) -> Dict:
        return {
            "mask_file": mask_path.name,
            "atlas_name": self.mapping["atlas_name"],
            "voxel_volume_mm3": round(voxel_volume, 4),
            "total_lesion_voxels": 0,
            "total_lesion_volume_mm3": 0.0,
            "total_lesion_volume_cm3": 0.0,
            "lobes": {},
        }

    def save_report(self, report: Dict, output_path: Path) -> bool:
        """Save report as JSON."""
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            logger.debug(f"  Report saved: {output_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to save report to {output_path}: {e}")
            return False