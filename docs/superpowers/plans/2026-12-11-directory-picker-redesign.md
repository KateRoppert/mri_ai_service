# Переделка выбора папок на форме запуска — план реализации

> **Для агентных исполнителей:** ОБЯЗАТЕЛЬНЫЙ ПОДНАВЫК: выполняйте план по
> задачам через superpowers:subagent-driven-development или
> superpowers:executing-plans. Шаги помечены чекбоксами (`- [ ]`).

**Цель:** вернуть возможность вписывать и вставлять путь, а иконку папки
превратить в окно выбора со строкой пути, перечисляющее каталоги той
машины, где идёт обработка.

**Архитектура:** перечисление остаётся серверным — только процесс на
баргузине может показать диски баргузина. Меняются три вещи: ответ
`list_directories` начинает нести файлы, стартовый каталог называет хост
переменной окружения, а окно и поле на фронте переписываются.

**Технологии:** FastAPI, pathlib, React 19, Ant Design, Vite.

**Спецификация:**
[docs/superpowers/specs/2026-12-11-directory-picker-redesign-design.md](../specs/2026-12-11-directory-picker-redesign-design.md)

## Общие ограничения

- Корни доступа: `ALLOWED_ROOTS = ("/home", "/mnt", "/media")`. Выход за
  них — 403.
- Выбрать можно только каталог. Файлы показываются, но не выбираются.
- Поле пути не проверяется на лету; проверка остаётся на старте прогона.
- Тесты пишут только в `tmp_path`.
- Фронтовых тестов в проекте нет и в этой задаче не заводим: проверка —
  `npm run lint`, `npm run build` и снимок экрана.
- Комментарии в коде на английском, тексты интерфейса на русском.

## На что смотреть при проверке

Случаи, которые спецификация подразумевает, но на которые легко не
написать тест. Каждый закреплён за задачей ниже.

1. В строке пути набран несуществующий каталог — сообщение, а не пустой
   список (задача 2).
2. В строке пути набран путь вне корней — читаемое сообщение, не «ничего
   не произошло» (задачи 1 и 2).
3. `FS_BROWSER_HOME` указывает на несуществующий каталог или вне корней —
   откат на `/home`, а не падение (задача 1).
4. Каталог не читается из-за прав — сообщение, а не пустое окно
   (задачи 1 и 2).
5. Путь вписан руками и не существует — прогон отвергает его с понятной
   ошибкой; поведение не меняется (задача 3).

---

### Задача 1: Файлы в ответе и стартовый каталог от хоста

**Файлы:**
- Изменить: `backend/fs_browser.py`
- Изменить: `backend/test_fs_browser.py`
- Изменить: `docker-compose.yml` (сервис `web`, блок `environment`)

**Интерфейсы:**
- Производит: `list_directories(path, roots=None) -> dict` с теми же
  ключами `path`, `parent`, `start`, `entries`, где каждый элемент
  `entries` получает поле `is_dir: bool`; файлы перечисляются наравне с
  каталогами, отсортированные после них.
- Производит: `starting_directory(roots=None, home=None) -> str`, где
  `home` по умолчанию читается из переменной окружения
  `FS_BROWSER_HOME`.

- [ ] **Шаг 1: Написать падающие тесты**

```python
def test_entries_carry_files_marked_as_not_directories(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "scan.dcm").write_bytes(b"x")
    listing = list_directories(str(tmp_path), roots=[tmp_path])
    assert [(e["name"], e["is_dir"]) for e in listing["entries"]] == [
        ("sub", True), ("scan.dcm", False),
    ]


def test_the_host_names_the_home_directory(tmp_path, monkeypatch):
    home = tmp_path / "roppert"
    home.mkdir()
    monkeypatch.setenv("FS_BROWSER_HOME", str(home))
    assert starting_directory(roots=[tmp_path]) == str(home)


def test_a_home_outside_the_roots_falls_back(tmp_path, monkeypatch):
    monkeypatch.setenv("FS_BROWSER_HOME", "/etc")
    assert starting_directory(roots=[tmp_path]) == str(tmp_path)


def test_a_missing_home_falls_back(tmp_path, monkeypatch):
    monkeypatch.setenv("FS_BROWSER_HOME", str(tmp_path / "нет"))
    assert starting_directory(roots=[tmp_path]) == str(tmp_path)


def test_an_unset_home_falls_back(tmp_path, monkeypatch):
    monkeypatch.delenv("FS_BROWSER_HOME", raising=False)
    assert starting_directory(roots=[tmp_path]) == str(tmp_path)


# root обходит права доступа, и под ним этот тест бессмыслен.
@pytest.mark.skipif(os.geteuid() == 0, reason="root читает любой каталог")
def test_an_unreadable_directory_raises_permission_error(tmp_path):
    closed = tmp_path / "closed"
    closed.mkdir(mode=0o000)
    try:
        with pytest.raises(PermissionError):
            list_directories(str(closed), roots=[tmp_path])
    finally:
        closed.chmod(0o755)
```

Файлу понадобятся импорты `os` и `pytest`, если их там ещё нет.

- [ ] **Шаг 2: Убедиться, что тесты падают**

Выполнить: `python -m pytest backend/test_fs_browser.py -q`
Ожидается: падение на `is_dir` и на `FS_BROWSER_HOME`.

- [ ] **Шаг 3: Перечислять файлы наравне с каталогами**

В `list_directories` снять пропуск не-каталогов и помечать каждый элемент
`is_dir`. Порядок: сначала каталоги, внутри каждой группы — по имени без
учёта регистра. Скрытые имена (с точки) по-прежнему пропускаются.
Ограничение корней применяется только к каталогам: файл никуда не ведёт.

- [ ] **Шаг 4: Стартовый каталог называет хост**

Переписать `starting_directory(roots=None, home=None)`: берёт `home`, при
`None` — `os.environ.get("FS_BROWSER_HOME")`. Возвращает его, если это
существующий каталог внутри корней; иначе первый корень. Прежнюю
эвристику «единственный каталог в /home» удалить вместе с её тестами
(`test_start_opens_the_only_home_directory_in_a_container`,
`test_start_stays_at_home_when_the_machine_has_several_users`): на
баргузине в `/home` семь домов, и угадать среди них нельзя.

- [ ] **Шаг 5: Пробросить переменную в контейнер**

В `docker-compose.yml`, сервис `web`, блок `environment`, рядом с
прочими переменными: `- FS_BROWSER_HOME=${FS_BROWSER_HOME:-}`.
Комментарием — почему контейнер не может угадать дом сам.

- [ ] **Шаг 6: Убедиться, что тесты проходят**

Выполнить: `python -m pytest backend/test_fs_browser.py -q`
Ожидается: PASS, старых тестов эвристики больше нет.

- [ ] **Шаг 7: Коммит**

```bash
git add backend/fs_browser.py backend/test_fs_browser.py docker-compose.yml
git commit -m "feat(ui): файлы в списке проводника и стартовый каталог от хоста"
```

---

### Задача 2: Окно выбора папки

**Файлы:**
- Изменить: `frontend/src/components/DirectoryPicker.jsx` (переписать)

**Интерфейсы:**
- Потребляет: `listDirectories(path)` из `../services/api` — возвращает
  `{ path, parent, start, entries: [{ name, path, is_dir }] }`.
- Производит: компонент `DirectoryPicker({ open, title, initialPath,
  onCancel, onSelect })`; `onSelect` вызывается с абсолютным путём
  открытой папки.

- [ ] **Шаг 1: Переписать компонент**

Содержимое окна сверху вниз:

- Строка пути: `Input` с текущим путём, принимает ввод и вставку, переход
  по `onPressEnter`; рядом кнопка «вверх», ведущая на `parent` и
  неактивная, когда `parent` пуст.
- Список `entries`: каталоги кликабельны и входят внутрь, файлы
  показываются `type="secondary"` и не кликабельны.
- Низ: «Отмена» и «Выбрать эту папку». Вторая вызывает `onSelect` с
  текущим `path`, то есть с открытой папкой, и неактивна, когда открыты
  корни (`path` пуст).

Ошибку запроса показывать в `Alert` над списком, текстом из `detail`
ответа; при ошибке прежний список остаётся на экране, чтобы было откуда
продолжить. Пустая папка — строка «Папок нет», а не пустое окно.

Открывается окно по `initialPath`, если он непустой, иначе по `start`
из ответа на пустой путь.

- [ ] **Шаг 2: Проверить линтером и сборкой**

Выполнить: `cd frontend && npm run lint && npm run build`
Ожидается: в выводе нет ошибок из `DirectoryPicker.jsx`; сборка
завершается успешно.

- [ ] **Шаг 3: Коммит**

```bash
git add frontend/src/components/DirectoryPicker.jsx
git commit -m "feat(ui): окно выбора папки со строкой пути"
```

---

### Задача 3: Поле пути на форме

**Файлы:**
- Изменить: `frontend/src/components/PipelineForm.jsx`

**Интерфейсы:**
- Потребляет: `DirectoryPicker` из задачи 2.

- [ ] **Шаг 1: Вернуть полям ввод**

У обоих полей (`inputPath`, `outputPath`) снять `readOnly`,
`style={{ cursor: 'pointer' }}` и `onClick` с самого поля. Вернуть
осмысленные подсказки с примером пути, а не «Выберите папку».

Иконку папки перенести в `suffix` поля и повесить открытие окна на неё:
`suffix={<FolderOpenOutlined onClick={...} />}`. Клик по иконке не
должен мешать правке текста в поле.

- [ ] **Шаг 2: Проверить линтером и сборкой**

Выполнить: `cd frontend && npm run lint && npm run build`
Ожидается: в выводе нет ошибок из `PipelineForm.jsx`; сборка успешна.

- [ ] **Шаг 3: Посмотреть глазами**

Поднять стек, открыть форму запуска, снять экран формы и открытого окна.
Проверить на снимках: в поле можно вставить путь; иконка открывает окно;
окно стартует в домашнем каталоге; в строке пути можно набрать путь;
файлы видны серым и не кликаются.

- [ ] **Шаг 4: Коммит**

```bash
git add frontend/src/components/PipelineForm.jsx
git commit -m "feat(ui): путь можно вписать и вставить, иконка открывает выбор"
```

---

## Отдельно, вне плана

В `/home` на ноутбуке лежат девять выходных каталогов прогона с
`root_output_dir: /home` (`bids_organized`, `logs`, `metadata`, `nifti`,
`preprocessed`, `quality_reports`, `segmentation`, `temp`,
`transformations`). Они не ломают эту задачу — стартовый каталог теперь
приходит от хоста, — но лежат среди домашних каталогов и их стоит
убрать. Отдельным действием, с подтверждением владельца.
