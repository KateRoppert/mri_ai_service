/**
 * Чистая логика наложения лобарного атласа: цвета, видимость, выбор долей.
 *
 * Вынесено из NIfTIViewer, чтобы быть проверяемым без браузера и без NiiVue.
 * Поводом стали две ошибки подряд, которых не видят ни линтер, ни сборка:
 * поле читалось не оттуда, где лежало, и защитный откат маскировал это под
 * правдоподобное поведение.
 */

/**
 * Насколько осветляется цвет доли под заливку.
 *
 * Доли рисуются бледной заливкой своего цвета, а поражение остаётся
 * насыщенным: так разделяются фигура и фон, и они не спорят за внимание.
 *
 * РАЗЛИЧИМОСТЬ БЛЕДНЫХ ЗАЛИВОК МЕЖДУ СОБОЙ НЕДОСТИЖИМА, и это осознанно.
 * Осветление монотонно сближает цвета: минимум по всем парам падает с
 * ΔE 16.0 у насыщенных до 10.5 при этом коэффициенте и 7.2 при более
 * сильном. Опознание доли несут легенда с насыщенными свотчами и выбор в
 * ней, а не способность отличить бледно-сиреневый от бледно-голубого.
 */
export const LOBE_TINT = 0.35;

export const hexToRgb = (hex) => [
  parseInt(hex.slice(1, 3), 16),
  parseInt(hex.slice(3, 5), 16),
  parseInt(hex.slice(5, 7), 16),
];

/** Бледный оттенок того же цвета: подмешать белого. */
export const tintRgb = (hex, amount = LOBE_TINT) =>
  hexToRgb(hex).map((channel) => Math.round(channel + (255 - channel) * amount));

/**
 * Таблица цветов (LUT) для тома долей.
 *
 * @param {object} options
 *   tint           — бледная заливка (наложение поверх снимка с опухолью)
 *   visibleIndices — какие доли рисовать; null означает «все»
 */
export function lobeColormap(palette, options = {}) {
  const { tint = false, visibleIndices = null } = options;
  const map = { I: [0], R: [0], G: [0], B: [0], A: [0] };
  for (const { index, color } of palette) {
    const [r, g, b] = tint ? tintRgb(color) : hexToRgb(color);
    map.I.push(index);
    map.R.push(r);
    map.G.push(g);
    map.B.push(b);
    map.A.push(visibleIndices && !visibleIndices.has(index) ? 0 : 255);
  }
  return map;
}

/**
 * Доли, в которых есть поражение, по лобарному отчёту этого снимка.
 *
 * Именно отчёт, а не пересчёт по вокселям: числа в подсказке и в таблице
 * обязаны совпадать, а два источника одного знания расходятся. Отчёта нет
 * (старый прогон, запись из Kappa) — возвращаем null, и вызывающий покажет
 * все доли: это честнее, чем молча скрыть часть анатомии.
 */
export function affectedLobeIndices(file, palette) {
  const lobes = file?.lobar_report?.lobes;
  if (!lobes) return null;
  const affected = new Set();
  for (const { index, key } of palette) {
    if ((lobes[key]?.total_volume_cm3 ?? 0) > 0) affected.add(index);
  }
  return affected.size ? affected : new Set();
}

/**
 * Набор долей, который флажок «только затронутые» засевает в выбор.
 *
 * Флажок и выбор в легенде — один механизм, а не два: флажок задаёт
 * начальный набор, легенда его правит, рисуется ровно выбор. Иначе легенда
 * показывала бы одно, а снимок другое.
 */
export function seedLobeSelection(layer, onlyAffected) {
  const present = new Set((layer?.entries || []).map(({ index }) => index));
  if (!onlyAffected || !layer?.affected) return present;
  return new Set([...layer.affected].filter((index) => present.has(index)));
}

/** Равны ли два набора — нужно, чтобы понять, отступил ли выбор от флажка. */
export function sameSet(first, second) {
  if (!first || !second || first.size !== second.size) return false;
  for (const value of first) if (!second.has(value)) return false;
  return true;
}

/**
 * Переключить долю в выборе.
 *
 * Возвращает новый выбор и признак того, что он разошёлся с набором
 * «только затронутые». Разошёлся — флажок обязан сняться: он утверждает
 * «показаны ровно затронутые», и оставлять его стоящим значило бы лгать.
 */
export function toggleLobe(selected, index, affectedSeed) {
  const next = new Set(selected);
  if (next.has(index)) next.delete(index); else next.add(index);
  return { selection: next, matchesSeed: sameSet(next, affectedSeed) };
}
