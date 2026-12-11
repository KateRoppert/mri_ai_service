"""Отрисовка панели в HTML.

Без CDN: контур закрытый, внешние адреса оттуда недоступны, и панель,
подтягивающая библиотеку из интернета, показала бы пустую страницу. Поэтому
весь стиль и вся разметка здесь, а диаграммы — полосы из `div`, а не SVG.
Русские названия классов длинные, полосы горизонтальные, и `div` с процентной
шириной тянется по месту сам, без пересчёта координат.

Каждое значение подписано прямо у полосы, и под каждым блоком лежит таблица.
Это не украшение: три цвета палитры на светлой подложке не добирают контраст
3:1, и видимая подпись — обязательная замена, а не альтернатива. По той же
причине цвет нигде не единственный носитель смысла.
"""
import html
from typing import Dict, List, Optional

from summary import CLASS_NAMES

#: Порядок классов фиксирован: слот палитры закреплён за классом, а не за его
#: местом в выдаче. Иначе фильтр, убравший класс, перекрасил бы остальные.
CLASS_ORDER = ["normal", "glioblastoma", "multiple_sclerosis", "tuberculosis"]

#: Слоты 1–4 категориальной палитры. Проверены валидатором в обоих режимах
#: на соседних парах (худшая CVD ΔE 9.1 светлая / 8.4 тёмная).
CLASS_COLORS = {
    "normal": ("#2a78d6", "#3987e5"),
    "glioblastoma": ("#eb6834", "#d95926"),
    "multiple_sclerosis": ("#1baf7a", "#199e70"),
    "tuberculosis": ("#eda100", "#c98500"),
}

STYLE = """
:root {
  --plane: #f9f9f7; --surface: #fcfcfb;
  --ink: #0b0b0b; --ink-2: #52514e; --muted: #898781;
  --rule: #e1e0d9; --ring: rgba(11,11,11,0.10);
  --good: #0ca30c; --critical: #d03b3b;
  --s-normal: #2a78d6; --s-gbm: #eb6834; --s-ms: #1baf7a; --s-tb: #eda100;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --plane: #0d0d0d; --surface: #1a1a19;
    --ink: #f0efec; --ink-2: #c3c2b7; --muted: #898781;
    --rule: #2c2c2a; --ring: rgba(255,255,255,0.10);
    --good: #0ca30c; --critical: #d03b3b;
    --s-normal: #3987e5; --s-gbm: #d95926; --s-ms: #199e70; --s-tb: #c98500;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--plane); color: var(--ink);
  font: 15px/1.5 -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  -webkit-font-smoothing: antialiased;
}
.wrap { max-width: 980px; margin: 0 auto; padding: 32px 16px 64px; }
header { margin-bottom: 28px; }
h1 { font-size: 23px; font-weight: 600; margin: 0 0 6px; letter-spacing: -0.01em; }
.sub { color: var(--ink-2); font-size: 14px; margin: 0; }
.card {
  background: var(--surface); border: 1px solid var(--ring);
  border-radius: 10px; padding: 20px 22px; margin-bottom: 18px;
}
h2 { font-size: 15px; font-weight: 600; margin: 0 0 16px; letter-spacing: -0.005em; }
/* Ровно три колонки: шесть плиток ложатся двумя рядами по три, без сироты
   в последнем ряду. Ниже 760px — две, на телефоне — одна. */
.tiles { display: grid; gap: 14px; grid-template-columns: repeat(3, 1fr); margin-bottom: 18px; }
@media (max-width: 760px) { .tiles { grid-template-columns: repeat(2, 1fr); } }
@media (max-width: 440px) { .tiles { grid-template-columns: 1fr; } }
.tile { background: var(--surface); border: 1px solid var(--ring); border-radius: 10px; padding: 16px 18px; }
.tile .n { font-size: 27px; font-weight: 600; letter-spacing: -0.02em; line-height: 1.15;
           white-space: nowrap; }
.tile .k { color: var(--ink-2); font-size: 13px; margin-top: 4px; }
.tile .note { color: var(--muted); font-size: 12px; margin-top: 6px; }
.ok { color: var(--good); } .bad { color: var(--critical); }
/* Полоса: закруглён только конец данных, 4px, прижат к базовой линии. */
.row { display: grid; grid-template-columns: minmax(96px, 200px) 1fr auto; gap: 12px;
       align-items: center; margin-bottom: 9px; font-size: 14px; }
.row .lbl { color: var(--ink-2); overflow-wrap: anywhere; }
.row .val { font-variant-numeric: tabular-nums; color: var(--ink); min-width: 2.5em; text-align: right; }
.track { background: var(--rule); border-radius: 0 4px 4px 0; height: 16px; display: flex; }
.seg { height: 16px; min-width: 2px; }
.seg + .seg { margin-left: 2px; }   /* зазор подложки между сегментами */
.seg:last-child { border-radius: 0 4px 4px 0; }
.legend { display: flex; flex-wrap: wrap; gap: 14px; margin: 0 0 16px; padding: 0; list-style: none;
          font-size: 13px; color: var(--ink-2); }
.legend li { display: flex; align-items: center; gap: 6px; }
.dot { width: 10px; height: 10px; border-radius: 2px; flex: none; }
details { margin-top: 14px; font-size: 13px; }
summary { color: var(--ink-2); cursor: pointer; }
table { border-collapse: collapse; margin-top: 10px; width: 100%; font-size: 13px; }
th, td { text-align: left; padding: 5px 10px 5px 0; border-bottom: 1px solid var(--rule); }
th { color: var(--ink-2); font-weight: 500; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.empty { color: var(--muted); font-size: 14px; margin: 0; }
footer { color: var(--muted); font-size: 12px; margin-top: 26px; line-height: 1.6; }
"""

VAR_BY_CLASS = {"normal": "--s-normal", "glioblastoma": "--s-gbm",
                "multiple_sclerosis": "--s-ms", "tuberculosis": "--s-tb"}


def _esc(value) -> str:
    return html.escape(str(value), quote=True)


def _name(key: str) -> str:
    return CLASS_NAMES.get(key, key or "не определён")


def _present(counts: Dict[str, int]) -> List[str]:
    """Классы в фиксированном порядке, затем незнакомые — по алфавиту."""
    known = [key for key in CLASS_ORDER if counts.get(key)]
    extra = sorted(key for key in counts if key not in CLASS_ORDER and counts[key])
    return known + extra


def _color(key: str) -> str:
    variable = VAR_BY_CLASS.get(key)
    return f"var({variable})" if variable else "var(--muted)"


def _legend(keys: List[str]) -> str:
    if len(keys) < 2:
        # Один ряд легенды не требует: его называет заголовок блока.
        return ""
    items = "".join(
        f'<li><span class="dot" style="background:{_color(key)}"></span>'
        f'{_esc(_name(key))}</li>' for key in keys)
    return f'<ul class="legend">{items}</ul>'


def _stacked_row(label: str, counts: Dict[str, int], keys: List[str],
                 scale: int) -> str:
    """Одна строка составной полосы. Доля от `scale`, а не от своей суммы."""
    total = sum(counts.get(key, 0) for key in keys)
    segments = ""
    for key in keys:
        value = counts.get(key, 0)
        if not value:
            continue
        width = value / scale * 100 if scale else 0
        segments += (f'<span class="seg" style="width:{width:.2f}%;'
                     f'background:{_color(key)}" title="{_esc(_name(key))}: {value}">'
                     f'</span>')
    return (f'<div class="row"><span class="lbl">{_esc(label)}</span>'
            f'<span class="track">{segments}</span>'
            f'<span class="val">{total}</span></div>')


def _table(head: List[str], rows: List[List[str]], caption: str) -> str:
    """Табличный вид — обязательная замена цвету, а не дополнение к нему."""
    # Первый столбец текстовый, остальные числовые и выравниваются вправо.
    numeric = ' class="num"'
    header = "".join(
        "<th{}>{}</th>".format(numeric if index else "", _esc(title))
        for index, title in enumerate(head))
    body = ""
    for row in rows:
        cells = "".join(
            "<td{}>{}</td>".format(numeric if index else "", _esc(cell))
            for index, cell in enumerate(row))
        body += f"<tr>{cells}</tr>"
    return (f'<details><summary>{_esc(caption)}</summary>'
            f'<table><thead><tr>{header}</tr></thead>'
            f'<tbody>{body}</tbody></table></details>')


def _seconds(value: Optional[int]) -> str:
    if value is None:
        return "—"
    if value < 60:
        return f"{value} с"
    return f"{value // 60} мин {value % 60:02d} с"


def _by_class_block(by_class: Dict[str, int]) -> str:
    keys = _present(by_class)
    if not keys:
        return ('<section class="card"><h2>Исследования по заключениям</h2>'
                '<p class="empty">За период событий нет.</p></section>')
    peak = max(by_class[key] for key in keys)
    rows = "".join(
        _stacked_row(_name(key), {key: by_class[key]}, [key], peak)
        for key in keys)
    table = _table(["Заключение", "Исследований"],
                   [[_name(key), by_class[key]] for key in keys],
                   "Показать таблицей")
    return (f'<section class="card"><h2>Исследования по заключениям</h2>'
            f'{rows}{table}</section>')


def _by_organization_block(by_organization: Dict[str, Dict[str, int]]) -> str:
    if not by_organization:
        return ""
    totals = {name: sum(counts.values()) for name, counts in by_organization.items()}
    keys = _present({key: 1 for counts in by_organization.values() for key in counts})
    peak = max(totals.values())
    ordered = sorted(by_organization, key=lambda name: -totals[name])
    rows = "".join(_stacked_row(name, by_organization[name], keys, peak)
                   for name in ordered)
    table = _table(["Организация"] + [_name(key) for key in keys] + ["Всего"],
                   [[name] + [by_organization[name].get(key, 0) for key in keys]
                    + [totals[name]] for name in ordered],
                   "Показать таблицей")
    return (f'<section class="card"><h2>По медицинским организациям</h2>'
            f'{_legend(keys)}{rows}{table}</section>')


def _trend_block(trend: List[Dict[str, int]]) -> str:
    totals = [sum(week.values()) for week in trend]
    if not any(totals):
        return ""
    keys = _present({key: 1 for week in trend for key in week})
    peak = max(totals)
    count = len(trend)
    labels = [f"{(count - index) * 7}–{(count - index - 1) * 7} дн. назад"
              for index in range(count)]
    labels[-1] = "последние 7 дн."
    rows = "".join(_stacked_row(labels[index], trend[index], keys, peak)
                   for index in range(count))
    table = _table(["Неделя", "Исследований"],
                   [[labels[index], totals[index]] for index in range(count)],
                   "Показать таблицей")
    return (f'<section class="card"><h2>Динамика по неделям</h2>'
            f'{_legend(keys)}{rows}{table}</section>')


def render(summary: dict, *, generated_at: str) -> str:
    studies = summary["studies_total"]
    share = summary["normal_share"]
    processing = summary["processing"]
    runs = summary["runs"]

    limit = processing["limit_seconds"]
    if processing["median_seconds"] is None:
        verdict = '<div class="note">нет измерений за период</div>'
    elif processing["within_limit"]:
        verdict = (f'<div class="note ok">✓ в пределах норматива '
                   f'({_seconds(limit)} на исследование)</div>')
    else:
        verdict = (f'<div class="note bad">✗ превышение норматива '
                   f'({_seconds(limit)} на исследование)</div>')

    tiles = f"""
    <div class="tiles">
      <div class="tile"><div class="n">{studies}</div>
        <div class="k">исследований обработано</div></div>
      <div class="tile"><div class="n">{summary["detected_total"]}</div>
        <div class="k">с признаками патологии</div></div>
      <div class="tile"><div class="n">{"—" if share is None else f"{share * 100:.0f}%"}</div>
        <div class="k">доля без патологии</div></div>
      <div class="tile"><div class="n">{_seconds(processing["median_seconds"])}</div>
        <div class="k">медиана обработки</div>{verdict}</div>
      <div class="tile"><div class="n">{_seconds(processing["max_seconds"])}</div>
        <div class="k">максимум обработки</div></div>
      <div class="tile"><div class="n">{runs["completed"]}<span
        style="color:var(--muted)">/{runs["completed"] + runs["failed"]}</span></div>
        <div class="k">успешных обработок</div></div>
    </div>"""

    return f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Сводка ИИ-диагностики</title>
<style>{STYLE}</style></head>
<body><div class="wrap">
<header>
  <h1>ИИ-диагностика по медицинским изображениям</h1>
  <p class="sub">Сводка за последние {summary["period"]["days"]} суток.
     Обновлено {_esc(generated_at)}.</p>
</header>
{tiles}
{_by_class_block(summary["by_class"])}
{_by_organization_block(summary["by_organization"])}
{_trend_block(summary["trend"])}
<footer>
  Сводка обезличена: персональных данных и изображений не содержит и не
  передаёт. Решения по результатам (направление к специалисту, внеплановый
  скрининг) принимаются на стороне СИГМЫ по настроенным там порогам.
</footer>
</div></body></html>"""
