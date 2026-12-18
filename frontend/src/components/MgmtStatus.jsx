/**
 * Кнопка «MGMT статус» и её результат — на одну сессию.
 *
 * Компонент сознательно без собственных запросов: состояние приходит пропами.
 * Точек монтирования две — панель визуализации и блок сессии в клиническом
 * отчёте, — и, запрашивай каждая сама, нажатие в одной не дошло бы до другой.
 *
 * Уровень качества модели (AUC ансамбля 0.538, фолд отобран задним числом)
 * уезжает в подсказку, а не стоит текстом рядом: приёмка требует лаконичной
 * строки, а текст сноски задан дословно. Решение записано в спеке как
 * осознанный компромисс — вероятность без указания, чего она стоит, здесь
 * главная опасность.
 */
import { Button, Space, Tooltip } from 'antd';
import { ExperimentOutlined } from '@ant-design/icons';
import { MGMT_FOOTNOTE, formatMgmtReport } from '../utils/mgmtReport';

const MgmtStatus = ({ report = null, job = null, onRun, disabledReason = null }) => {
  const display = formatMgmtReport(report);

  if (display) {
    const hint = [MGMT_FOOTNOTE, display.quality, display.deviceNote].filter(Boolean).join(' ');
    return (
      <Tooltip title={hint}>
        <span role="status" style={{ fontSize: 13, cursor: 'help' }}>
          {display.summary}
          <sup>*</sup>
        </span>
      </Tooltip>
    );
  }

  const running = job?.state === 'running';
  return (
    <Space wrap size="small">
      <Tooltip title={disabledReason || ''}>
        <Button
          size="small"
          icon={<ExperimentOutlined />}
          loading={running}
          disabled={running || Boolean(disabledReason)}
          onClick={onRun}
        >
          {running ? 'Классификация…' : 'MGMT статус'}
        </Button>
      </Tooltip>
      {job?.state === 'failed' && (
        <span style={{ fontSize: 12, color: '#cf1322' }}>
          Не удалось: {job.error}
        </span>
      )}
    </Space>
  );
};

export default MgmtStatus;
