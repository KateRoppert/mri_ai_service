"""Голова, обученная на публичных наборах, применяется к нашим снимкам.

Обучение идёт на Shenzhen + Montgomery (800 снимков, метки от NLM),
проверка — на IMPZ. Это честный порядок: наши 49 снимков ни разу не
участвовали в обучении, поэтому на них нет подгонки.

Но и измерением качества это не будет, и вот почему. В IMPZ 16 из 20
снимков с ТБ сняты на KONICA MINOLTA, а норм с этого аппарата нет ни
одной. Поэтому вывод разложен по аппаратам: если модель права только там,
где её мог бы заменить тег Modality, это надо видеть, а не прятать за
общей цифрой.

Запуск:
    HF_HOME=$PWD/weights venv/bin/python src/apply_to_impz.py
"""
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from transformers import AutoImageProcessor, AutoModel

sys.path.insert(0, str(Path(__file__).parent))
from dicom_image import describe, dicom_to_pil  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
NLM_CACHE = ROOT / "data" / "embeddings_nlm.npz"
IMPZ = ROOT / "data" / "impz"
HEAD = ROOT / "weights" / "head_shenzhen_montgomery.pkl"
MODEL_ID = "microsoft/rad-dino"


def train_head():
    cached = np.load(NLM_CACHE)
    vectors, labels = cached["vectors"], cached["labels"]
    head = LogisticRegression(max_iter=5000, C=1.0)
    head.fit(vectors, labels)
    print(f"голова обучена на {len(labels)} публичных снимках "
          f"(ТБ {int(labels.sum())})")
    with open(HEAD, "wb") as handle:
        pickle.dump(head, handle)
    print(f"сохранена: {HEAD.name}")
    return head


def main():
    head = train_head()

    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    encoder = AutoModel.from_pretrained(MODEL_ID)
    encoder.eval()

    by_class = defaultdict(list)
    by_scanner = defaultdict(list)
    truth, scores = [], []

    for folder, label in (("TB", 1), ("Norm", 0), ("Baze", None)):
        for path in sorted((IMPZ / folder).rglob("*")):
            if not path.is_file():
                continue
            try:
                image = dicom_to_pil(path)
            except Exception as exc:
                print(f"  ! {folder}/{path.name}: {type(exc).__name__}")
                continue
            meta = describe(path)
            with torch.no_grad():
                inputs = processor(images=image, return_tensors="pt")
                vector = encoder(**inputs).pooler_output[0].numpy()
            probability = float(head.predict_proba(vector.reshape(1, -1))[0, 1])
            by_class[folder].append(probability)
            by_scanner[(folder, meta["modality"], meta["manufacturer"][:16])].append(
                probability)
            if label is not None:
                truth.append(label)
                scores.append(probability)

    print(f"\n{'класс':<8}{'снимков':>9}{'ср. P(ТБ)':>12}{'отнесено к ТБ':>16}")
    for folder in ("TB", "Norm", "Baze"):
        probabilities = by_class[folder]
        if not probabilities:
            continue
        predicted = sum(1 for p in probabilities if p >= 0.5)
        mean = sum(probabilities) / len(probabilities)
        print(f"{folder:<8}{len(probabilities):>9}{mean:>12.3f}"
              f"{predicted:>9} из {len(probabilities)}")

    truth, scores = np.array(truth), np.array(scores)
    predicted = (scores >= 0.5).astype(int)
    tp = int(((predicted == 1) & (truth == 1)).sum())
    fn = int(((predicted == 0) & (truth == 1)).sum())
    tn = int(((predicted == 0) & (truth == 0)).sum())
    fp = int(((predicted == 1) & (truth == 0)).sum())
    print(f"\nTB против Norm: AUC {roc_auc_score(truth, scores):.3f}, "
          f"чувств. {tp}/{tp + fn}, специф. {tn}/{tn + fp}")
    print("ВНИМАНИЕ: в этом наборе класс совпадает с аппаратом, "
          "поэтому цифра выше — не оценка качества.")

    print(f"\n{'класс / аппарат':<40}{'снимков':>9}{'ср. P(ТБ)':>12}")
    for (folder, modality, maker), probabilities in sorted(by_scanner.items()):
        mean = sum(probabilities) / len(probabilities)
        print(f"{folder + ' / ' + modality + ' ' + maker:<40}"
              f"{len(probabilities):>9}{mean:>12.3f}")


if __name__ == "__main__":
    main()
