// @vitest-environment jsdom
/**
 * Кнопка MGMT-статуса: ничего не считается без решения врача.
 *
 * Компонент сознательно без собственных запросов — состояние приходит
 * пропами. Иначе две точки монтирования (панель визуализации и блок сессии
 * в отчёте) разошлись бы: нажатие в одной не дошло бы до другой.
 */
import { cleanup, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import MgmtStatus from './MgmtStatus';

const REPORT = {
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

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe('MgmtStatus', () => {
  it('ничего не запускает, пока врач не нажал', () => {
    const onRun = vi.fn();
    render(<MgmtStatus onRun={onRun} />);

    expect(screen.getByRole('button', { name: /MGMT статус/ })).toBeTruthy();
    expect(onRun).not.toHaveBeenCalled();
  });

  it('запускает расчёт один раз и блокируется от повторного нажатия', async () => {
    const onRun = vi.fn();
    const view = render(<MgmtStatus onRun={onRun} />);

    await userEvent.click(screen.getByRole('button', { name: /MGMT статус/ }));
    expect(onRun).toHaveBeenCalledTimes(1);

    view.rerender(<MgmtStatus onRun={onRun} job={{ state: 'running', error: null }} />);
    const button = screen.getByRole('button');
    expect(button.disabled).toBe(true);
    expect(button.textContent).toMatch(/Классификация/);
  });

  it('говорит, сколько ждать, пока идёт расчёт', () => {
    // 103 с на сессию, из них 102 — коррекция поля N4 в авторском
    // препроцессинге. Ускорить нельзя, а молчать на две минуты нельзя тем
    // более: ожидание без срока читается как зависание.
    render(<MgmtStatus onRun={vi.fn()} job={{ state: 'running', error: null }} />);

    expect(screen.getByText(/около 2 минут/)).toBeTruthy();
  });

  it('показывает одну строку со звёздочкой, когда отчёт готов', () => {
    render(<MgmtStatus onRun={vi.fn()} report={REPORT} />);

    const line = screen.getByRole('status');
    expect(line.textContent).toMatch(/MGMT статус: не метилирован \(вероятность метилирования 30\s%\)\*/);
    expect(screen.queryByRole('button')).toBeNull();
  });

  it('доносит причину отказа и оставляет возможность повторить', () => {
    render(<MgmtStatus onRun={vi.fn()} job={{ state: 'failed', error: 'Empty tumor segmentation' }} />);

    expect(screen.getByText(/Empty tumor segmentation/)).toBeTruthy();
    expect(screen.getByRole('button').disabled).toBe(false);
  });

  it('выключается, когда результат относился бы не к тому, что на экране', () => {
    render(<MgmtStatus onRun={vi.fn()} disabledReason="Доступно для исходной маски сессии" />);

    expect(screen.getByRole('button').disabled).toBe(true);
  });

  it('молчит о невалидном отчёте вместо вероятности без контекста', () => {
    render(<MgmtStatus onRun={vi.fn()} report={{ probability_methylated: 0.3 }} />);

    expect(screen.queryByRole('status')).toBeNull();
    expect(screen.getByRole('button')).toBeTruthy();
  });
});
