import { describe, expect, it } from 'vitest';
import { MGMT_FOOTNOTE, formatMgmtReport } from './mgmtReport';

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
  it('builds the one line the doctor reads', () => {
    const display = formatMgmtReport(report);
    expect(display.summary).toMatch(/^MGMT статус: метилирован \(вероятность метилирования 63,4\s%\)$/);
    expect(display.threshold).toMatch(/^50\s%$/);
  });

  it('names the probability it reports, not the conclusion', () => {
    // «вероятность 49 %» рядом с «не метилирован» читается как вероятность
    // вывода. У порога это прямая клиническая двусмысленность.
    const borderline = formatMgmtReport({ ...report, probability_methylated: 0.49, predicted_label: 0 });
    expect(borderline.summary)
      .toMatch(/^MGMT статус: не метилирован \(вероятность метилирования 49\s%\)$/);
  });

  it('keeps the footnote text exactly as the acceptance requires', () => {
    expect(MGMT_FOOTNOTE).toBe('Исследовательский режим. Не заменяет молекулярное исследование.');
  });

  it('keeps the quality of the model available for the hint', () => {
    const display = formatMgmtReport(report);
    expect(display.quality).toContain('AUC 0,538');
    expect(display.quality).toContain('фолд 2, отобранный задним числом');
    expect(display.deviceNote).toContain('CPU');
  });

  it('does not present a bare or inconsistent probability', () => {
    expect(formatMgmtReport({ probability_methylated: 0.63 })).toBeNull();
    expect(formatMgmtReport({ ...report, predicted_label: 0 })).toBeNull();
    expect(formatMgmtReport({ ...report, probability_methylated: NaN })).toBeNull();
    expect(formatMgmtReport({ ...report, device: 'cpu', provenance: { ...report.provenance, cuda_equivalence_unverified: false } })).toBeNull();
  });
});
