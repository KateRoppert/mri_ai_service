// @vitest-environment jsdom
/**
 * Блок MGMT в клиническом отчёте: кнопка, строка и сноска.
 *
 * Отчёт монтируется в двух местах — под визуализацией и отдельным окном, — и
 * ведёт себя по-разному: под визуализацией состояние приходит пропом от
 * просмотрщика (кнопок две, показывать они обязаны одно и то же), отдельным
 * окном запрашивает сам.
 */
import { act, cleanup, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';

vi.mock('../services/api', async (importOriginal) => ({
  ...await importOriginal(),
  getVolumeReports: vi.fn(),
  getLobarReports: async () => ({ reports: [] }),
  getPatientMap: async () => ({ patient_map: {} }),
  getLobarPalette: async () => null,
  getMsTrackingConfig: async () => ({ enabled: false }),
  getMgmtReports: vi.fn(),
  runMgmtReport: vi.fn(),
}));

const { default: ClinicalReportContent } = await import('./ClinicalReportContent');
const api = await import('../services/api');

const VOLUME = { patient_id: 'sub-003', session_id: 'ses-001', report_text: '' };

const MGMT_REPORT = {
  patient_id: 'sub-003',
  session_id: 'ses-001',
  probability_methylated: 0.3,
  predicted_label: 0,
  threshold: 0.5,
  device: 'cuda:0',
  provenance: {
    fold: 2,
    cuda_equivalence_unverified: false,
    performance: {
      ensemble_five_folds: { roc_auc: 0.5384 },
      intended_use: 'Research use only',
      caveat: 'Retrospective selection',
    },
  },
};

const props = { runId: 'run-1', autoLoad: true, lesionType: 'glioblastoma', selectedPatientId: 'sub-003' };

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

it('берёт состояние MGMT из пропа и сама за ним не ходит', async () => {
  api.getVolumeReports.mockResolvedValue({ reports: [VOLUME] });
  const mgmt = { reportFor: () => null, jobFor: () => null, run: vi.fn(), enabled: true };

  render(<ClinicalReportContent {...props} mgmt={mgmt} />);
  await act(async () => {});

  expect(screen.getByRole('button', { name: /MGMT статус/ })).toBeTruthy();
  expect(api.getMgmtReports).not.toHaveBeenCalled();
});

it('запрашивает состояние сама, когда открыта отдельным окном', async () => {
  api.getVolumeReports.mockResolvedValue({ reports: [VOLUME] });
  api.getMgmtReports.mockResolvedValue({ reports: [], jobs: {}, pending: false });

  render(<ClinicalReportContent {...props} />);
  await act(async () => {});

  expect(api.getMgmtReports).toHaveBeenCalledWith('run-1');
  expect(screen.getByRole('button', { name: /MGMT статус/ })).toBeTruthy();
});

it('ставит сноску MGMT рядом с анатомической, помечая * и **', async () => {
  api.getVolumeReports.mockResolvedValue({ reports: [VOLUME] });
  api.getMgmtReports.mockResolvedValue({ reports: [MGMT_REPORT], jobs: {}, pending: false });

  render(<ClinicalReportContent {...props} />);
  await act(async () => {});

  expect(screen.getByRole('status').textContent)
    .toMatch(/MGMT статус: не метилирован \(вероятность метилирования 30\s%\)\*/);
  expect(screen.getByText(/^\*\s*Исследовательский режим\. Не заменяет молекулярное исследование\.$/))
    .toBeTruthy();
  expect(screen.getByText(/^\*\*\s*Результаты анатомической локализации/)).toBeTruthy();
});

it('не показывает сноску MGMT, пока звёздочке не к чему относиться', async () => {
  api.getVolumeReports.mockResolvedValue({ reports: [VOLUME] });
  api.getMgmtReports.mockResolvedValue({ reports: [], jobs: {}, pending: false });

  render(<ClinicalReportContent {...props} />);
  await act(async () => {});

  expect(screen.queryByText(/Исследовательский режим/)).toBeNull();
  expect(screen.getByText(/^\*\*\s*Результаты анатомической локализации/)).toBeTruthy();
});

it('не трогает MGMT на отчёте из Каппы: входов прогона там нет', async () => {
  render(<ClinicalReportContent {...props} kappaEntityInfo={{ volume_report: { classes: [] } }} />);
  await act(async () => {});

  expect(api.getMgmtReports).not.toHaveBeenCalled();
  expect(screen.queryByRole('button', { name: /MGMT статус/ })).toBeNull();
});
