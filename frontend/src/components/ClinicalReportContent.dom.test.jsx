// @vitest-environment jsdom
import { act, cleanup, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import ClinicalReportContent from './ClinicalReportContent';
import { getMgmtReports } from '../services/api';

vi.mock('../services/api', async (importOriginal) => ({
  ...await importOriginal(),
  getVolumeReports: async () => ({ reports: [] }),
  getLobarReports: async () => ({ reports: [] }),
  getPatientMap: async () => ({ patient_map: {} }),
  getLobarPalette: async () => null,
  getMsTrackingConfig: async () => ({ enabled: false }),
  getMgmtReports: vi.fn(),
}));

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.resetAllMocks();
});

it('refreshes an open MGMT report and keeps the warning and quality next to the result', async () => {
  vi.useFakeTimers();
  const report = {
    patient_id: 'sub-003', session_id: 'ses-001',
    probability_methylated: 0.634, predicted_label: 1, threshold: 0.5, device: 'cuda:0',
    provenance: {
      fold: 2,
      performance: {
        ensemble_five_folds: { roc_auc: 0.5384 },
        intended_use: 'Research use only', caveat: 'Retrospective selection',
      },
    },
  };
  getMgmtReports.mockResolvedValueOnce({ pending: true, reports: [] })
    .mockResolvedValueOnce({ pending: false, reports: [report] });

  const props = { runId: 'run-1', autoLoad: true, lesionType: 'glioblastoma' };
  const view = render(<ClinicalReportContent {...props} selectedPatientId="sub-003" />);
  await act(async () => {});
  expect(screen.queryByText(/вероятность метилирования/i)).toBeNull();
  await act(async () => { await vi.advanceTimersByTimeAsync(5000); });
  const block = screen.getByRole('alert');
  expect(block.textContent).toContain('63,4');
  expect(block.textContent).toContain('Не заменяет молекулярное исследование');
  expect(block.textContent).toContain('AUC 0,538');
  expect(block.textContent).toContain('фолд 2, отобранный задним числом');
  expect(getMgmtReports).toHaveBeenCalledTimes(2);
  view.rerender(<ClinicalReportContent {...props} selectedPatientId="sub-004" />);
  expect(screen.queryByText(/вероятность метилирования/i)).toBeNull();
});
