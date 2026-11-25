"""Разделяет ли пространство признаков RAD-DINO туберкулёз и норму.

RAD-DINO отдаёт эмбеддинги, а не классы, поэтому проверяем не предсказание,
а разделимость: обучаем простейший линейный зонд поверх эмбеддингов и
смотрим качество на отложенных снимках.

Главное здесь — две оценки, а не одна:

1. ВСЕ снимки. Цифра будет завышенной и бесполезной: в наборе 16 из 20
   снимков с ТБ сняты на KONICA MINOLTA CR, а норм с этого аппарата нет
   вовсе. Зонд выучит аппарат.
2. ТОЛЬКО Samsung. Единственное сравнение без подсказки по технике: и ТБ,
   и норма сняты на одном аппарате. Снимков мало (4 против 15), поэтому
   это не измерение качества, а проверка, есть ли сигнал вообще.

Запуск:
    venv/bin/python src/probe_raddino.py
"""
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import roc_auc_score
from transformers import AutoImageProcessor, AutoModel

sys.path.insert(0, str(Path(__file__).parent))
from dicom_image import describe, dicom_to_pil  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "impz"
MODEL_ID = "microsoft/rad-dino"


def embed_all():
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID)
    model.eval()

    vectors, labels, makers = [], [], []
    for folder, label in (("TB", 1), ("Norm", 0)):
        for path in sorted((DATA / folder).rglob("*")):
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
                output = model(**inputs)
            # CLS-эмбеддинг: сводка всего снимка.
            vectors.append(output.pooler_output[0].numpy())
            labels.append(label)
            makers.append(meta["manufacturer"][:18])
    return np.array(vectors), np.array(labels), np.array(makers)


def probe(vectors, labels, title):
    """Линейный зонд с проверкой по одному отложенному снимку.

    Выборка крошечная, поэтому leave-one-out: любое другое разбиение
    оставило бы в тесте один-два снимка.
    """
    positives = int(labels.sum())
    print(f"\n=== {title}")
    print(f"  снимков {len(labels)}: ТБ {positives}, норма {len(labels) - positives}")
    if positives < 2 or len(labels) - positives < 2:
        print("  слишком мало для зонда")
        return
    model = LogisticRegression(max_iter=2000, C=1.0)
    scores = cross_val_predict(model, vectors, labels,
                               cv=LeaveOneOut(), method="predict_proba")[:, 1]
    predicted = (scores >= 0.5).astype(int)
    tp = int(((predicted == 1) & (labels == 1)).sum())
    fp = int(((predicted == 1) & (labels == 0)).sum())
    fn = int(((predicted == 0) & (labels == 1)).sum())
    tn = int(((predicted == 0) & (labels == 0)).sum())
    print(f"  AUC {roc_auc_score(labels, scores):.3f}")
    print(f"  чувствительность {tp}/{tp + fn}, специфичность {tn}/{tn + fp}")


def main():
    vectors, labels, makers = embed_all()
    print(f"эмбеддингов получено: {len(vectors)}, размерность {vectors.shape[1]}")

    probe(vectors, labels, "ВСЕ снимки — цифра завышена подсказкой по аппарату")

    same = makers == "Samsung Electronic"
    probe(vectors[same], labels[same],
          "ТОЛЬКО Samsung — единственное сравнение без подсказки")


if __name__ == "__main__":
    main()
