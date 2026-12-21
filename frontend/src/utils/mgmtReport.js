/**
 * Отображение исследовательского MGMT-отчёта.
 *
 * Вынесено из компонента ради проверяемости: отчёт приходит с диска, и любое
 * поле может оказаться не тем. Невалидный отчёт даёт `null` — лучше не
 * показать ничего, чем показать вероятность без контекста.
 */

/** Текст сноски задан приёмкой дословно; ничего сверх этого в плашке нет. */
export const MGMT_FOOTNOTE = 'Исследовательский режим. Не заменяет молекулярное исследование.';

const percent = new Intl.NumberFormat('ru-RU', { style: 'percent', maximumFractionDigits: 2 });
const decimal = new Intl.NumberFormat('ru-RU', { minimumFractionDigits: 3, maximumFractionDigits: 3 });
const isProbability = (value) => Number.isFinite(value) && value >= 0 && value <= 1;

export function formatMgmtReport(report) {
  const { probability_methylated: probability, predicted_label: label, threshold, provenance, device } = report || {};
  const performance = provenance?.performance;
  const auc = performance?.ensemble_five_folds?.roc_auc;
  const fold = provenance?.fold;
  if (!isProbability(probability) || !isProbability(threshold) || label !== Number(probability >= threshold)
      || !isProbability(auc) || !Number.isInteger(fold) || fold < 1 || fold > 5
      || !performance.intended_use?.trim() || !performance.caveat?.trim()
      || (device === 'cpu' && provenance.cuda_equivalence_unverified !== true)) return null;

  const conclusion = label === 1 ? 'метилирован' : 'не метилирован';
  return {
    // Именно «вероятность метилирования», а не «вероятность»: у значения
    // около порога голое «вероятность 49 %» читается как вероятность
    // названного вывода, а не метилирования промотора.
    summary: `MGMT статус: ${conclusion} (вероятность метилирования ${percent.format(probability)})`,
    threshold: percent.format(threshold),
    quality: `Ансамбль пяти фолдов: AUC ${decimal.format(auc)}. Использован один фолд ${fold}, отобранный задним числом.`,
    deviceNote: provenance.cuda_equivalence_unverified ? 'Согласие расчёта на CPU с результатами на CUDA не проверено.' : null,
  };
}
