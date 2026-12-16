/**
 * Логика наложения лобарного атласа.
 *
 * Эти тесты заведены после двух подряд ошибок, которых не видят ни линтер,
 * ни сборка: набор затронутых долей читался не оттуда, где лежал, а
 * защитный откат «данных нет — показать всё» маскировал это под
 * правдоподобное поведение. Обе ошибки — в чистых функциях ниже.
 */
import { describe, expect, it } from 'vitest';

import {
  affectedLobeIndices,
  lobeColormap,
  sameSet,
  seedLobeSelection,
  tintRgb,
  toggleLobe,
} from './lobeOverlay';

const PALETTE = [
  { index: 1, key: 'frontal', color: '#a93772' },
  { index: 2, key: 'temporal', color: '#137f1f' },
  { index: 3, key: 'parietal', color: '#3069b2' },
];

const layer = (indices, affected) => ({
  entries: indices.map((index) => ({ index })),
  affected: affected === undefined ? undefined : new Set(affected),
});

describe('tintRgb', () => {
  it('осветляет цвет, не меняя его в ноль и не выходя за 255', () => {
    expect(tintRgb('#000000', 0.5)).toEqual([128, 128, 128]);
    expect(tintRgb('#ffffff', 0.5)).toEqual([255, 255, 255]);
  });

  it('при нулевом коэффициенте оставляет цвет как есть', () => {
    expect(tintRgb('#a93772', 0)).toEqual([169, 55, 114]);
  });
});

describe('lobeColormap', () => {
  it('нулевой индекс всегда прозрачный фон', () => {
    const map = lobeColormap(PALETTE);
    expect(map.I[0]).toBe(0);
    expect(map.A[0]).toBe(0);
  });

  it('скрывает доли вне списка видимых', () => {
    const map = lobeColormap(PALETTE, { visibleIndices: new Set([2]) });
    expect(map.A).toEqual([0, 0, 255, 0]);
  });

  it('null в visibleIndices означает «все», а не «ничего»', () => {
    expect(lobeColormap(PALETTE, { visibleIndices: null }).A).toEqual([0, 255, 255, 255]);
  });

  it('заливка бледнее насыщенного цвета той же доли', () => {
    const solid = lobeColormap(PALETTE);
    const tinted = lobeColormap(PALETTE, { tint: true });
    expect(tinted.R[1]).toBeGreaterThan(solid.R[1]);
    expect(tinted.G[1]).toBeGreaterThan(solid.G[1]);
  });
});

describe('affectedLobeIndices', () => {
  const report = (lobes) => ({ lobar_report: { lobes } });

  it('берёт доли с ненулевым объёмом поражения', () => {
    const file = report({
      frontal: { total_volume_cm3: 1.2 },
      temporal: { total_volume_cm3: 0 },
      parietal: { total_volume_cm3: 0.4 },
    });
    expect(affectedLobeIndices(file, PALETTE)).toEqual(new Set([1, 3]));
  });

  it('доля с нулевым ядром, но с отёком затронутой не считается', () => {
    // В отчёте такие строки есть: объём ядра 0, отёк ненулевой. Проценты
    // в отчёте считаются по ядру, и доли обязаны считаться так же.
    const file = report({ frontal: { total_volume_cm3: 0 } });
    expect(affectedLobeIndices(file, PALETTE)).toEqual(new Set());
  });

  it('без отчёта возвращает null — это «неизвестно», а не «пусто»', () => {
    expect(affectedLobeIndices({}, PALETTE)).toBeNull();
    expect(affectedLobeIndices(null, PALETTE)).toBeNull();
  });
});

describe('seedLobeSelection', () => {
  it('без флажка показывает все присутствующие доли', () => {
    expect(seedLobeSelection(layer([1, 2, 3], [2]), false)).toEqual(new Set([1, 2, 3]));
  });

  it('с флажком оставляет только затронутые', () => {
    expect(seedLobeSelection(layer([1, 2, 3], [2, 3]), true)).toEqual(new Set([2, 3]));
  });

  it('затронутая доля, отсутствующая на снимке, не попадает в выбор', () => {
    expect(seedLobeSelection(layer([1, 2], [2, 6]), true)).toEqual(new Set([2]));
  });

  it('ни одна доля не затронута — не рисуется ни одна', () => {
    // Прежний откат «показать все» выглядел бы как неработающий флажок —
    // ровно так и проявилась ошибка, из-за которой заведены эти тесты.
    expect(seedLobeSelection(layer([1, 2], []), true)).toEqual(new Set());
  });

  it('поля affected нет вовсе — показываем все, а не пустоту', () => {
    // Та самая ошибка: affected лежал в ref, а читался из состояния, и
    // undefined молча уводил в эту ветку.
    expect(seedLobeSelection(layer([1, 2, 3]), true)).toEqual(new Set([1, 2, 3]));
  });
});

describe('sameSet', () => {
  it('сравнивает по содержимому, а не по ссылке', () => {
    expect(sameSet(new Set([1, 2]), new Set([2, 1]))).toBe(true);
    expect(sameSet(new Set([1]), new Set([1, 2]))).toBe(false);
    expect(sameSet(new Set(), new Set())).toBe(true);
  });

  it('null не равен ничему, включая другой null', () => {
    expect(sameSet(null, new Set())).toBe(false);
    expect(sameSet(null, null)).toBe(false);
  });
});

describe('toggleLobe', () => {
  const seed = new Set([1, 2]);

  it('снятие активной доли уводит выбор от флажка', () => {
    const { selection, matchesSeed } = toggleLobe(seed, 1, seed);
    expect(selection).toEqual(new Set([2]));
    expect(matchesSeed).toBe(false);
  });

  it('добавление лишней доли тоже уводит от флажка', () => {
    expect(toggleLobe(seed, 3, seed).matchesSeed).toBe(false);
  });

  it('возврат к исходному набору снова совпадает с флажком', () => {
    const removed = toggleLobe(seed, 1, seed).selection;
    expect(toggleLobe(removed, 1, seed).matchesSeed).toBe(true);
  });

  it('не изменяет переданный набор', () => {
    const before = new Set(seed);
    toggleLobe(seed, 3, seed);
    expect(seed).toEqual(before);
  });
});
