import { describe, expect, it } from 'vitest';
import { formatMgmtReport } from './mgmtReport';

const report = {
  probability_methylated: 0.634,
  predicted_label: 1,
  threshold: 0.5,
  device: 'cpu',
  provenance: {
    fold: 2,
    cuda_equivalence_unverified: true,
    performance: {
      ensemble_five_folds: { roc_auc: 0.5384 },
      intended_use: 'Research use only',
      caveat: 'Retrospective selection',
    },
  },
};

describe('MGMT report formatting', () => {
  it('presents the probability in the same model as the research context', () => {
    const display = formatMgmtReport(report);
    expect(display.probability).toMatch(/^63,4\s%$/);
    expect(display.threshold).toMatch(/^50\s%$/);
    expect(display.conclusion).toBe('По модели: метилирован');
    expect(display.notice).toContain('Не заменяет молекулярное исследование');
    expect(display.quality).toContain('AUC 0,538');
    expect(display.quality).toContain('фолд 2, отобранный задним числом');
    expect(display.deviceNote).toContain('CPU');
  });

  it('formats the negative class without claiming a clinical conclusion', () => {
    expect(formatMgmtReport({ ...report, probability_methylated: 0.21, predicted_label: 0 })
      .conclusion).toBe('По модели: не метилирован');
  });

  it('does not present a bare or inconsistent probability', () => {
    expect(formatMgmtReport({ probability_methylated: 0.63 })).toBeNull();
    expect(formatMgmtReport({ ...report, predicted_label: 0 })).toBeNull();
    expect(formatMgmtReport({ ...report, probability_methylated: NaN })).toBeNull();
  });
});
