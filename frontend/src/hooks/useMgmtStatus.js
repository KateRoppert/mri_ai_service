/**
 * Живое состояние MGMT для одного прогона: отчёты, идущие задачи, запуск.
 *
 * Единственное место, где живут запрос, опрос и запуск. Состояние поднимается
 * в `NIfTIViewer` и оттуда передаётся в отчёт, потому что кнопок две и они
 * обязаны показывать одно и то же: опрашивай каждая сама, нажатие в панели не
 * дошло бы до блока сессии.
 *
 * При `runId === null` хук не делает ничего — так он молчит в управляемом
 * режиме и на чужих типах поражения, не нарушая правила хуков.
 *
 * Состояние помечено прогоном и при смене `runId` считается пустым, а не
 * сбрасывается эффектом: сброс в эффекте — это лишний рендер со старыми
 * данными на экране.
 */
import { useCallback, useEffect, useMemo, useState } from 'react';
import { getMgmtReports, runMgmtReport } from '../services/api';

const POLL_MS = 5000;
const EMPTY = { reports: {}, jobs: {}, pending: {} };

export const mgmtSessionKey = (patientId, sessionId) => `${patientId}/${sessionId}`;

export default function useMgmtStatus(runId) {
  const [data, setData] = useState({ runId: null, ...EMPTY });
  const [tick, setTick] = useState(0);
  const current = useMemo(() => (data.runId === runId && runId ? data : EMPTY), [data, runId]);

  useEffect(() => {
    if (!runId) return undefined;
    let active = true;
    let timer;
    const load = async () => {
      try {
        const { reports = [], jobs = {}, pending: running } = await getMgmtReports(runId);
        if (!active) return;
        setData({
          runId,
          reports: Object.fromEntries(
            reports.map((report) => [mgmtSessionKey(report.patient_id, report.session_id), report]),
          ),
          jobs,
          pending: {},  // Ответ сервера главнее локального ожидания.
        });
        if (running) timer = setTimeout(load, POLL_MS);
      } catch {
        // Прогон не глиобластома или ещё без выходных данных — это не ошибка.
        if (active) setData({ runId, ...EMPTY });
      }
    };
    load();
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [runId, tick]);

  const mark = useCallback((key, value) => {
    setData((prev) => (prev.runId === runId
      ? { ...prev, pending: { ...prev.pending, [key]: value } }
      : { runId, ...EMPTY, pending: { [key]: value } }));
  }, [runId]);

  const run = useCallback(async (patientId, sessionId) => {
    if (!runId) return;
    const key = mgmtSessionKey(patientId, sessionId);
    // Локальная отметка закрывает окно между нажатием и ответом сервера: без
    // неё кнопка на мгновение снова включается и ловит второй клик.
    mark(key, { state: 'running', error: null });
    try {
      await runMgmtReport(runId, patientId, sessionId);
    } catch (error) {
      // Отказ эндпоинта задачи не создаёт, поэтому в `jobs` его не будет:
      // причина дойдёт до врача только отсюда.
      const reason = error?.response?.data?.detail || error?.message || 'неизвестная ошибка';
      mark(key, { state: 'failed', error: reason });
    }
    setTick((value) => value + 1);
  }, [runId, mark]);

  const reportFor = useCallback(
    (patientId, sessionId) => current.reports[mgmtSessionKey(patientId, sessionId)] ?? null,
    [current],
  );

  const jobFor = useCallback((patientId, sessionId) => {
    const key = mgmtSessionKey(patientId, sessionId);
    if (current.reports[key]) return null;  // Готово — состояние задачи неинтересно.
    return current.jobs[key] ?? current.pending[key] ?? null;
  }, [current]);

  return { reportFor, jobFor, run, enabled: Boolean(runId) };
}
