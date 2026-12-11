"""Прогон готового TB-классификатора по нашим снимкам.

Это проверка пригодности, а не измерение качества. В наборе IMPZ
шестнадцать из двадцати снимков с туберкулёзом сняты на KONICA MINOLTA в
режиме CR, и ни одной нормы с этого аппарата нет — то есть класс
предсказуем по аппарату, без единого взгляда на лёгкие. Поэтому вывод
разложен и по классам, и по аппаратам: если модель права только там, где
её мог бы заменить тег Modality, это надо видеть сразу.

Запуск:
    venv/bin/python src/run_baseline.py
"""
import sys
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForImageClassification, ViTImageProcessor

sys.path.insert(0, str(Path(__file__).parent))
from dicom_image import describe, dicom_to_pil  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "impz"
MODEL_ID = "runaksh/chest_xray_tuberculosis_detection"

# Нужна бинарная задача TB/норма. Baze — третья группа с отдельного
# аппарата и без известной метки, поэтому в счёт не идёт, но прогоняется:
# по ней видно, что модель отвечает не только на размеченные классы.
CLASSES = ["TB", "Norm", "Baze"]


def main():
    # ДОПУЩЕНИЕ. В репозитории модели нет preprocessor_config.json, то есть
    # как именно нормализовали вход при обучении — не задокументировано.
    # Берём стандартные значения ViT (224, rescale 1/255, mean=std=0.5):
    # для дообучения ViT это умолчание, но это догадка, и если модель
    # обучали иначе, числа ниже занижены по причине, не связанной с
    # качеством модели.
    processor = ViTImageProcessor(
        size={"height": 224, "width": 224},
        do_rescale=True, rescale_factor=1 / 255,
        do_normalize=True, image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5],
    )
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
    model.eval()
    labels = model.config.id2label
    tb_index = next(i for i, name in labels.items()
                    if "TUBERC" in str(name).upper())
    tb_index = int(tb_index)

    print(f"модель: {MODEL_ID}")
    print(f"классы: {labels}\n")

    by_class = defaultdict(list)
    by_scanner = defaultdict(list)

    for folder in CLASSES:
        for path in sorted((DATA / folder).rglob("*")):
            if not path.is_file():
                continue
            try:
                image = dicom_to_pil(path)
            except Exception as exc:
                print(f"  ! {folder}/{path.name}: не прочитан ({type(exc).__name__})")
                continue
            meta = describe(path)
            with torch.no_grad():
                inputs = processor(images=image, return_tensors="pt")
                logits = model(**inputs).logits
            probability = torch.softmax(logits, dim=-1)[0, tb_index].item()
            by_class[folder].append(probability)
            by_scanner[(folder, meta["modality"], meta["manufacturer"][:18])].append(
                probability)

    print(f"{'класс':<8}{'снимков':>9}{'ср. P(TB)':>12}{'предсказано TB':>17}")
    for folder in CLASSES:
        probabilities = by_class[folder]
        if not probabilities:
            continue
        predicted = sum(1 for p in probabilities if p >= 0.5)
        mean = sum(probabilities) / len(probabilities)
        print(f"{folder:<8}{len(probabilities):>9}{mean:>12.3f}"
              f"{predicted:>10} из {len(probabilities)}")

    print(f"\n{'класс / аппарат':<42}{'снимков':>9}{'ср. P(TB)':>12}")
    for (folder, modality, maker), probabilities in sorted(by_scanner.items()):
        mean = sum(probabilities) / len(probabilities)
        print(f"{folder + ' / ' + modality + ' ' + maker:<42}"
              f"{len(probabilities):>9}{mean:>12.3f}")


if __name__ == "__main__":
    main()
