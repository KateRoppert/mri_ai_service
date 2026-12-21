/**
 * Кнопка «MGMT статус» и её результат — на одну сессию.
 *
 * Компонент сознательно без собственных запросов: состояние приходит пропами.
 * Точек монтирования две — панель визуализации и блок сессии в клиническом
 * отчёте, — и, запрашивай каждая сама, нажатие в одной не дошло бы до другой.
 *
 * Уровень качества модели (AUC ансамбля 0.538, фолд отобран задним числом)
 * рядом со строкой не показывается — 18.12.2026 заказчик снял и подсказку
 * при наведении. Величины по-прежнему считает `formatMgmtReport` и несёт
 * отчёт на диске, так что вернуть их — одна строка. Решение и его цена
 * записаны в спеке: вероятность без указания, чего она стоит, — главная
 * опасность этой функции.
 */
import { Button, Space, Tooltip } from 'antd';
import { ExperimentOutlined } from '@ant-design/icons';
import { formatMgmtReport } from '../utils/mgmtReport';

const MgmtStatus = ({ report = null, job = null, onRun, disabledReason = null }) => {
  const display = formatMgmtReport(report);

  if (display) {
    return (
      <span role="status" style={{ fontSize: 13 }}>
        {display.summary}
        <sup>*</sup>
      </span>
    );
  }

  const running = job?.state === 'running';
  return (
    <Space wrap size="small">
      {/* Обёртка в span обязательна: заблокированная кнопка не отдаёт
          события мыши, и подсказка на ней не всплыла бы. */}
      <Tooltip title={disabledReason || ''}>
        <span>
          <Button
            size="small"
            icon={<ExperimentOutlined />}
            loading={running}
            disabled={running || Boolean(disabledReason)}
            onClick={onRun}
          >
            {running ? 'Классификация…' : 'MGMT статус'}
          </Button>
        </span>
      </Tooltip>
      {running && (
        // Почти всё время — коррекция поля N4 в авторском препроцессинге.
        // Ожидание без названного срока читается как зависший интерфейс, а
        // это мы уже проходили.
        <span style={{ fontSize: 12, color: '#999' }}>около минуты</span>
      )}
      {job?.state === 'failed' && (
        <span style={{ fontSize: 12, color: '#cf1322' }}>
          Не удалось: {job.error}
        </span>
      )}
    </Space>
  );
};

export default MgmtStatus;
