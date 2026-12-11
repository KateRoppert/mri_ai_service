"""Проводник папок для формы запуска. Путь нужен серверу, не браузеру."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fs_browser import list_directories, starting_directory


def test_lists_children_with_folders_first_and_hidden_names_skipped(tmp_path):
    root = tmp_path / "home"
    folder = root / "dicom"
    (folder / "series").mkdir(parents=True)
    (folder / "note.txt").write_text("x", encoding="utf-8")
    (folder / ".hidden").mkdir()

    listing = list_directories(str(folder), roots=[root.resolve()])

    assert [item["name"] for item in listing["entries"]] == ["series", "note.txt"]
    assert listing["parent"] == str(root.resolve())
    assert listing["path"] == str(folder.resolve())


def test_a_path_outside_the_roots_is_refused(tmp_path):
    root = tmp_path / "home"
    root.mkdir()
    outside = tmp_path / "etc"
    outside.mkdir()

    with pytest.raises(PermissionError):
        list_directories(str(outside), roots=[root.resolve()])


def test_a_symlink_leaving_the_roots_is_not_offered(tmp_path):
    root = tmp_path / "home"
    (root / "ok").mkdir(parents=True)
    outside = tmp_path / "secret"
    outside.mkdir()
    (root / "link").symlink_to(outside)

    listing = list_directories(str(root), roots=[root.resolve()])

    assert [item["name"] for item in listing["entries"]] == ["ok"]


def test_missing_folder_and_a_file_are_not_places_to_open(tmp_path):
    root = tmp_path / "home"
    root.mkdir()
    (root / "a.txt").write_text("x", encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        list_directories(str(root / "nope"), roots=[root.resolve()])
    with pytest.raises(NotADirectoryError):
        list_directories(str(root / "a.txt"), roots=[root.resolve()])


def test_empty_path_lists_the_roots_and_a_root_steps_back_there(tmp_path):
    root = tmp_path / "home"
    (root / "a").mkdir(parents=True)

    top = list_directories("", roots=[root.resolve()])
    assert top["path"] == ""
    assert top["parent"] is None
    assert top["entries"] == [
        {"name": str(root.resolve()), "path": str(root.resolve()), "is_dir": True},
    ]

    opened = list_directories(str(root), roots=[root.resolve()])
    assert opened["parent"] == ""


def test_entries_carry_files_marked_as_not_directories(tmp_path):
    """Файлы видны для ориентира: по ним понятно, что DICOM-ы на месте."""
    (tmp_path / "sub").mkdir()
    (tmp_path / "scan.dcm").write_bytes(b"x")

    listing = list_directories(str(tmp_path), roots=[tmp_path.resolve()])

    assert [(item["name"], item["is_dir"]) for item in listing["entries"]] == [
        ("sub", True), ("scan.dcm", False),
    ]


def test_the_host_names_the_home_directory(tmp_path, monkeypatch):
    """Контейнер работает от root и хостовых пользователей не знает."""
    home = tmp_path / "roppert"
    home.mkdir()
    monkeypatch.setenv("FS_BROWSER_HOME", str(home))

    assert starting_directory(roots=[tmp_path.resolve()]) == str(home.resolve())


def test_a_home_outside_the_roots_falls_back(tmp_path, monkeypatch):
    monkeypatch.setenv("FS_BROWSER_HOME", "/etc")

    assert starting_directory(roots=[tmp_path.resolve()]) == str(tmp_path.resolve())


def test_a_missing_home_falls_back(tmp_path, monkeypatch):
    monkeypatch.setenv("FS_BROWSER_HOME", str(tmp_path / "нет"))

    assert starting_directory(roots=[tmp_path.resolve()]) == str(tmp_path.resolve())


def test_an_unset_home_falls_back(tmp_path, monkeypatch):
    monkeypatch.delenv("FS_BROWSER_HOME", raising=False)

    assert starting_directory(roots=[tmp_path.resolve()]) == str(tmp_path.resolve())


# root обходит права доступа, и под ним этот тест бессмыслен.
@pytest.mark.skipif(os.geteuid() == 0, reason="root читает любой каталог")
def test_an_unreadable_directory_raises_permission_error(tmp_path):
    closed = tmp_path / "closed"
    closed.mkdir(mode=0o000)
    try:
        with pytest.raises(PermissionError):
            list_directories(str(closed), roots=[tmp_path.resolve()])
    finally:
        closed.chmod(0o755)


def test_roots_are_offered_as_directories(tmp_path):
    """Без is_dir фронт рисует корни файлами, и экран корней — тупик.

    Строку не кликнуть, «вверх» и «выбрать» отключены: выйти можно только
    отменой. А экран корней — единственный способ перейти с /home на /mnt
    мышью.
    """
    (tmp_path / "a").mkdir()

    top = list_directories("", roots=[tmp_path.resolve()])

    assert all(item["is_dir"] for item in top["entries"])


def test_a_file_outside_the_roots_is_refused_without_confirming_it_exists(tmp_path):
    """Иначе эндпоинт отвечает «это не папка» и подтверждает: файл есть."""
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("x", encoding="utf-8")
    root = tmp_path / "home"
    root.mkdir()

    with pytest.raises(PermissionError):
        list_directories(str(secret), roots=[root.resolve()])


def test_a_missing_path_outside_the_roots_is_also_refused(tmp_path):
    """Отказ не должен зависеть от того, существует путь или нет."""
    root = tmp_path / "home"
    root.mkdir()

    with pytest.raises(PermissionError):
        list_directories(str(tmp_path / "outside" / "нет"), roots=[root.resolve()])


def test_an_unknown_user_in_a_tilde_path_is_refused_not_crashed(tmp_path):
    """В контейнере хостовых пользователей нет, и expanduser бросает RuntimeError.

    Без обработки оператор получает 500 и английское «Internal Server
    Error» вместо понятного отказа.
    """
    with pytest.raises(PermissionError):
        list_directories("~нетакогопользователя", roots=[tmp_path.resolve()])


def test_an_unreadable_home_does_not_break_opening(tmp_path, monkeypatch):
    """starting_directory зовётся при каждом открытии окна, не только на старте."""
    monkeypatch.setenv("FS_BROWSER_HOME", "~нетакогопользователя")

    assert starting_directory(roots=[tmp_path.resolve()]) == str(tmp_path.resolve())
