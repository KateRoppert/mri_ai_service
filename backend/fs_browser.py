"""Папки машины, на которой сейчас выполняется сервис.

Локальный запуск на ноутбуке показывает диски ноутбука: в контейнер
смонтирован его /home. Тот же запрос через проброс портов баргузина
перечисляет папки баргузина, потому что отвечает уже его процесс.
Окно выбора файла в браузере не сообщает настоящий путь, а обработка
открывает папку сама. Содержимое файлов отсюда не читается.
"""
import os
from pathlib import Path
from typing import Iterable, List, Optional

# Данные лежат на домашних дисках и на смонтированных хранилищах.
# Корень системы в список не входит: иначе проводник показывал бы
# служебные каталоги машины, а не данные.
ALLOWED_ROOTS = ("/home", "/mnt", "/media")


def list_directories(path: Optional[str], roots: Optional[Iterable[Path]] = None) -> dict:
    """Папки внутри path. Пустой path — сами корни, без их содержимого."""
    allowed = _roots(roots)
    if path is None or not str(path).strip():
        return {
            "path": "",
            "parent": None,
            "start": starting_directory(roots=allowed),
            # is_dir обязателен: по нему фронт решает, можно ли войти.
            # Без него экран корней становится тупиком.
            "entries": [
                {"name": str(root), "path": str(root), "is_dir": True}
                for root in allowed
            ],
        }

    try:
        target = Path(path).expanduser()
        resolved = target.resolve()
    except (OSError, RuntimeError, ValueError):
        # `~чужой-пользователь` в контейнере даёт RuntimeError: хостовых
        # пользователей в нём нет. Слишком длинный путь — OSError, путь с
        # нулевым байтом — ValueError. Всё это отказ, а не поломка сервера.
        raise PermissionError(path)

    # Проверка корней идёт ПЕРЕД проверкой существования: иначе ответ
    # «это не папка» подтверждает, что файл вне корней существует, и
    # эндпоинт работает щупом по чужой файловой системе.
    if not _inside(resolved, allowed):
        raise PermissionError(path)
    if not target.exists():
        raise FileNotFoundError(path)
    if not target.is_dir():
        raise NotADirectoryError(path)

    # PermissionError из iterdir поднимается наверх: эндпоинт отвечает 403.
    children = sorted(resolved.iterdir(), key=lambda item: item.name.lower())

    # Папки идут первыми, файлы следом — внутри групп порядок уже задан
    # сортировкой выше. Файлы показываются для ориентира: по ним видно,
    # что снимки на месте, но выбрать их нельзя.
    directories: List[dict] = []
    files: List[dict] = []
    for child in children:
        if child.name.startswith("."):
            continue
        try:
            is_dir = child.is_dir()
        except OSError:
            continue
        if not is_dir:
            # Ограничение корней к файлу не применяется: он никуда не ведёт.
            files.append({"name": child.name, "path": str(child), "is_dir": False})
            continue
        try:
            child_resolved = child.resolve()
        except OSError:
            continue
        if not _inside(child_resolved, allowed):
            continue
        directories.append(
            {"name": child.name, "path": str(child_resolved), "is_dir": True}
        )
    entries = directories + files

    parent = resolved.parent
    parent_path = "" if parent == resolved or not _inside(parent, allowed) else str(parent)
    return {"path": str(resolved), "parent": parent_path, "entries": entries}


def starting_directory(roots: Optional[Iterable[Path]] = None,
                       home: Optional[str] = None) -> str:
    """Откуда открывать проводник, если поле ещё пустое.

    Домашний каталог называет хост переменной `FS_BROWSER_HOME`, а не
    угадывает контейнер. Внутри контейнера процесс работает от root, его
    дом `/root` в корни не входит, а хостовых пользователей он не знает.
    Угадать по содержимому `/home` тоже нельзя: на одной машине там
    настоящий дом вперемешку с выходными каталогами чужого прогона, на
    другой — семь домов разных людей.

    Непригодное значение — нет такого каталога, он вне корней — молча
    откатывается на первый корень: проводник должен открыться всегда.
    """
    allowed = _roots(roots)
    candidate = home if home is not None else os.environ.get("FS_BROWSER_HOME")
    if candidate:
        try:
            resolved = Path(candidate).expanduser().resolve()
            usable = resolved.is_dir() and _inside(resolved, allowed)
        except (OSError, RuntimeError, ValueError):
            usable = False
        if usable:
            return str(resolved)
    return str(allowed[0]) if allowed else ""


def _roots(roots: Optional[Iterable[Path]]) -> List[Path]:
    if roots is not None:
        return [Path(root).resolve() for root in roots if Path(root).is_dir()]
    return [Path(root).resolve() for root in ALLOWED_ROOTS if Path(root).is_dir()]


def _inside(path: Path, roots: List[Path]) -> bool:
    for root in roots:
        if path == root or root in path.parents:
            return True
    return False
