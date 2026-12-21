"""Тип регистрации к шаблону и между модальностями — разные настройки.

Этап 05 делает две принципиально разные регистрации одним и тем же кодом:

1. **Опорная модальность → шаблон.** Разные люди, разные головы. Мозг
   пациента на 67–89% объёма шаблона MNI152, а `Rigid` масштаб не правит
   вовсе — отсюда промах ленты коры на 3–10 мм при её толщине 2–4 мм.
   Здесь нужен масштаб, то есть как минимум `Affine`.
2. **Остальные модальности → опорная.** Один человек, одна сессия, одна и та
   же голова: между сериями только движение. Разрешать здесь масштаб и сдвиг
   значит позволить растянуть одну модальность относительно другой — а
   сегментация принимает их стопкой и на их взаимном соответствии и стоит.

До разделения обе брали один ключ `registration_type`, и переключение
атласной регистрации на `Affine` молча делало аффинной и межмодальную.
"""
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from registration import atlas_registration_type, modality_registration_type


def test_both_default_to_rigid_when_nothing_is_set():
    """Умолчание прежнее: ничего не меняется, пока не попросили."""
    assert atlas_registration_type({}) == "Rigid"
    assert modality_registration_type({}) == "Rigid"


def test_the_legacy_key_still_drives_both():
    """Старые конфиги не должны поменять поведение при обновлении кода."""
    params = {"registration_type": "Rigid"}

    assert atlas_registration_type(params) == "Rigid"
    assert modality_registration_type(params) == "Rigid"


def test_the_atlas_key_changes_only_the_atlas_registration():
    """Главное: включить Affine к шаблону, не трогая межмодальную."""
    params = {"registration_type": "Rigid", "atlas_registration_type": "Affine"}

    assert atlas_registration_type(params) == "Affine"
    assert modality_registration_type(params) == "Rigid"


def test_the_modality_key_changes_only_the_modality_registration():
    params = {"registration_type": "Rigid", "modality_registration_type": "Affine"}

    assert atlas_registration_type(params) == "Rigid"
    assert modality_registration_type(params) == "Affine"


def test_the_shipped_config_keeps_the_two_apart():
    """Конфиг в репозитории не должен задавать одно значение на обе."""
    import yaml

    config = yaml.safe_load(
        (Path(__file__).resolve().parents[2] / "configs"
         / "preprocessing_config.yaml").read_text(encoding="utf-8"))
    params = next(s for s in config["steps"]
                  if s["name"] == "registration")["params"]

    # Межмодальная обязана остаться жёсткой при любом значении атласной.
    assert modality_registration_type(params) == "Rigid"
