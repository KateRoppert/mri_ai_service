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

  return {
    probability: percent.format(probability),
    threshold: percent.format(threshold),
    conclusion: label === 1 ? 'По модели: метилирован' : 'По модели: не метилирован',
    notice: 'Исследовательский режим. Не заменяет молекулярное исследование.',
    quality: `Ансамбль пяти фолдов: AUC ${decimal.format(auc)}. Использован один фолд ${fold}, отобранный задним числом.`,
    deviceNote: provenance.cuda_equivalence_unverified ? 'Согласие расчёта на CPU с результатами на CUDA не проверено.' : null,
  };
}
