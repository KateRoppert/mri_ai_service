/**
 * Плашка об отклонённых входных файлах (ПМИ, таблица 19).
 *
 * Показывается только когда отклонённые файлы есть. Отчёта нет (404) —
 * этап 01 ещё не дошёл до конца или прогон старше самой проверки; ноль
 * отклонённых — проверка прошла. В обоих случаях плашка не нужна.
 */
import { Alert, Collapse, Table } from 'antd';
import { WarningOutlined } from '@ant-design/icons';
import { useEffect, useState } from 'react';
import { getValidationErrors } from '../services/api';

const COLUMNS = [
  { title: 'Файл', dataIndex: 'file', key: 'file', width: 220 },
  { title: 'Пациент', dataIndex: 'patient_id', key: 'patient', width: 110,
    render: val => val || '—' },
  { title: 'Сессия', dataIndex: 'session_id', key: 'session', width: 110,
    render: val => val || '—' },
  { title: 'Модальность', dataIndex: 'modality', key: 'modality', width: 110,
    render: val => (val ? val.toUpperCase() : '—') },
  { title: 'Причина', dataIndex: 'reason', key: 'reason' },
];

const ValidationErrorsAlert = ({ runId, reloadKey }) => {
  const [rejected, setRejected] = useState([]);

  useEffect(() => {
    if (!runId) return;
    let cancelled = false;
    getValidationErrors(runId)
      .then(data => {
        if (!cancelled) setRejected(data.rejected_files || []);
      })
      .catch(() => {
        if (!cancelled) setRejected([]);
      });
    return () => { cancelled = true; };
    // reloadKey меняется, когда этап 01 завершился: отчёт пишется в его
    // конце, а плашка монтируется раньше и при первом запросе получает
    // 404. Без перезапроса она не появилась бы именно в том сценарии,
    // ради которого нужна, — когда за прогоном смотрят с начала.
  }, [runId, reloadKey]);

  if (rejected.length === 0) return null;

  return (
    <Alert
      type="warning"
      showIcon
      icon={<WarningOutlined />}
      style={{ marginBottom: 16 }}
      message={`Отклонено файлов как некорректные: ${rejected.length}`}
      description={
        <Collapse
          ghost
          size="small"
          items={[{
            key: 'files',
            label: 'Показать список и причины',
            children: (
              <Table
                columns={COLUMNS}
                dataSource={rejected.map((r, i) => ({ ...r, key: i }))}
                size="small"
                pagination={rejected.length > 10 ? { pageSize: 10 } : false}
              />
            ),
          }]}
        />
      }
    />
  );
};

export default ValidationErrorsAlert;
