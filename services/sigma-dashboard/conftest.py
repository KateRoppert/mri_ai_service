"""Общий с бэкендом модуль подсчёта — на пути импорта.

В образе панели `backend/sigma_aggregate.py` лежит рядом с остальными
файлами: его кладёт туда сборка (контекст сборки — корень репозитория).
При локальном запуске тестов его надо найти в исходном дереве.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))
