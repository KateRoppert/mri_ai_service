"""Линейная голова поверх RAD-DINO на публичных наборах NLM.

ПРОТОКОЛ ОЦЕНКИ. Главное решение здесь — не модель, а то, как её
проверять. Shenzhen и Montgomery собраны в разных странах, на разной
технике и на разных популяциях. Случайное разбиение внутри одного набора
даёт завышенную оценку: зонд цепляется за особенности площадки, а не за
болезнь — ровно это мы видели на наборе IMPZ, где AUC упал с 0,971 до
0,617, стоило убрать подсказку по аппарату.

Поэтому основная оценка — ПЕРЕНОС МЕЖДУ ИСТОЧНИКАМИ: учим на одном
наборе, проверяем на другом, в обе стороны. Внутренняя кросс-валидация
печатается рядом как заведомо оптимистичная — чтобы разрыв между ними был
виден, а не додумывался.

Метки лежат в именах файлов, как их задал NLM: `_1.png` — туберкулёз,
`_0.png` — норма.

Запуск:
    HF_HOME=$PWD/weights venv/bin/python src/train_head.py
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from transformers import AutoImageProcessor, AutoModel

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "nlm_tb"
CACHE = ROOT / "data" / "embeddings_nlm.npz"
MODEL_ID = "microsoft/rad-dino"

SOURCES = {
    "shenzhen": DATA / "ChinaSet_AllFiles" / "CXR_png",
    "montgomery": DATA / "MontgomerySet" / "CXR_png",
}


def label_of(path: Path) -> int:
    """`CHNCXR_0001_1.png` -> 1. Так метки задал NLM, не мы."""
    return int(path.stem.rsplit("_", 1)[1])


def build_embeddings():
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID)
    model.eval()

    vectors, labels, sources = [], [], []
    for source, folder in SOURCES.items():
        files = sorted(folder.glob("*.png"))
        print(f"  {source}: {len(files)} снимков")
        for index, path in enumerate(files, 1):
            image = Image.open(path).convert("RGB")
            with torch.no_grad():
                inputs = processor(images=image, return_tensors="pt")
                output = model(**inputs)
            vectors.append(output.pooler_output[0].numpy())
            labels.append(label_of(path))
            sources.append(source)
            if index % 100 == 0:
                print(f"    {source}: {index}/{len(files)}", flush=True)
    return (np.array(vectors), np.array(labels), np.array(sources))


def load_embeddings():
    if CACHE.exists():
        # Без allow_pickle: массивы числовые и строковые, pickle им не
        # нужен, а чтение pickle — это исполнение произвольного кода из
        # файла, который кто угодно мог подменить.
        cached = np.load(CACHE)
        print(f"эмбеддинги из кэша: {CACHE.name}")
        return cached["vectors"], cached["labels"], cached["sources"]
    print("считаем эмбеддинги (RAD-DINO, CPU — это небыстро)")
    vectors, labels, sources = build_embeddings()
    np.savez_compressed(CACHE, vectors=vectors, labels=labels, sources=sources)
    print(f"сохранено в {CACHE.name}")
    return vectors, labels, sources


def report(name, truth, scores):
    """AUC, чувствительность и специфичность — то, что требует ПМИ."""
    predicted = (scores >= 0.5).astype(int)
    tp = int(((predicted == 1) & (truth == 1)).sum())
    fn = int(((predicted == 0) & (truth == 1)).sum())
    tn = int(((predicted == 0) & (truth == 0)).sum())
    fp = int(((predicted == 1) & (truth == 0)).sum())
    auc = roc_auc_score(truth, scores)
    sensitivity = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    print(f"  {name:<38} AUC {auc:.3f}   чувств. {sensitivity:.3f} ({tp}/{tp+fn})"
          f"   специф. {specificity:.3f} ({tn}/{tn+fp})")
    return auc


def main():
    vectors, labels, sources = load_embeddings()
    print(f"\nвсего {len(labels)} снимков, размерность {vectors.shape[1]}")
    for source in SOURCES:
        mask = sources == source
        print(f"  {source}: {int(mask.sum())} (ТБ {int(labels[mask].sum())})")

    print("\n=== ОСНОВНАЯ ОЦЕНКА: перенос между источниками")
    print("    учим на одном наборе, проверяем на другом — разная страна,")
    print("    техника и популяция, поэтому подсказок площадки нет")
    for train_source, test_source in (("shenzhen", "montgomery"),
                                      ("montgomery", "shenzhen")):
        train = sources == train_source
        test = sources == test_source
        head = LogisticRegression(max_iter=5000, C=1.0)
        head.fit(vectors[train], labels[train])
        scores = head.predict_proba(vectors[test])[:, 1]
        report(f"{train_source} -> {test_source}", labels[test], scores)

    print("\n=== ДЛЯ СРАВНЕНИЯ: кросс-валидация внутри источника")
    print("    заведомо оптимистична — те же площадка и техника в обучении")
    print("    и в проверке; разрыв с оценкой выше и есть цена переноса")
    for source in SOURCES:
        mask = sources == source
        head = LogisticRegression(max_iter=5000, C=1.0)
        scores = cross_val_predict(
            head, vectors[mask], labels[mask],
            cv=StratifiedKFold(5, shuffle=True, random_state=0),
            method="predict_proba")[:, 1]
        report(f"{source}, 5-кратная", labels[mask], scores)


if __name__ == "__main__":
    main()
