"""Тесты отрисовки панели."""
import pytest

from render import CLASS_COLORS, render

BASE = {
    "period": {"start": "2026-11-08T00:00:00Z", "end": "2026-12-08T00:00:00Z",
               "days": 30},
    "studies_total": 0, "detected_total": 0, "normal_share": None,
    "by_class": {}, "by_organization": {}, "trend": [{}, {}, {}, {}],
    "processing": {"median_seconds": None, "max_seconds": None,
                   "limit_seconds": 300, "within_limit": False,
                   "measured_on": 0},
    "runs": {"completed": 0, "failed": 0},
}


def page(**overrides) -> str:
    return render({**BASE, **overrides}, generated_at="08.12.2026 19:00 (UTC+7)")


def test_organization_name_is_escaped():
    """Названия приходят из данных прогона и в разметку попадают как текст."""
    html = page(studies_total=1, detected_total=1,
                by_organization={"<script>alert(1)</script>": {"normal": 1}})

    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_class_keeps_its_colour_when_another_disappears():
    """Цвет закреплён за классом, а не за его местом в выдаче."""
    both = page(by_class={"normal": 5, "tuberculosis": 2})
    alone = page(by_class={"tuberculosis": 2})

    variable = "var(--s-tb)"
    assert variable in both and variable in alone
    # Туберкулёз не перекрасился в слот нормы, когда норма исчезла.
    assert "var(--s-normal)" not in alone


def test_unknown_class_is_shown_not_dropped():
    """Новый тип поражения появится в данных раньше, чем в этом коде."""
    html = page(studies_total=3, by_class={"normal": 1, "dementia": 2})

    assert "dementia" in html


def test_single_series_has_no_legend():
    html = page(by_class={"normal": 5},
                by_organization={"ГКБ №1": {"normal": 5}})

    assert '<ul class="legend">' not in html


def test_two_series_get_a_legend():
    html = page(by_organization={"ГКБ №1": {"normal": 5, "glioblastoma": 2}})

    assert '<ul class="legend">' in html


def test_every_block_offers_a_table_view():
    """Три цвета палитры не добирают контраст — таблица обязательна."""
    html = page(studies_total=7, by_class={"normal": 5, "glioblastoma": 2},
                by_organization={"ГКБ №1": {"normal": 5, "glioblastoma": 2}},
                trend=[{}, {}, {"normal": 5}, {"glioblastoma": 2}])

    assert html.count("Показать таблицей") == 3


def test_empty_period_renders_without_charts():
    html = page()

    assert "За период событий нет." in html
    assert "По медицинским организациям" not in html
    assert "Динамика по неделям" not in html


def test_limit_breach_is_stated_in_words_not_colour_alone():
    html = page(processing={**BASE["processing"], "median_seconds": 400,
                            "max_seconds": 900, "within_limit": False})

    assert "превышение норматива" in html


def test_within_limit_is_stated_in_words():
    html = page(processing={**BASE["processing"], "median_seconds": 100,
                            "max_seconds": 200, "within_limit": True})

    assert "в пределах норматива" in html


def test_page_says_decisions_belong_to_sigma():
    """Пороги настраиваются на стороне СИГМЫ — панель решений не выносит."""
    assert "на стороне СИГМЫ" in page()


@pytest.mark.parametrize("key", list(CLASS_COLORS))
def test_every_known_class_has_a_colour_variable(key):
    html = page(by_class={key: 1})

    assert "var(--muted)" not in html.split("Исследования по заключениям")[1][:600]


def test_the_heading_does_not_claim_mri_only():
    """Туберкулёз диагностируется по рентгенограмме, а не по МРТ."""
    html = page(by_class={"tuberculosis": 2})

    assert "по МРТ" not in html
