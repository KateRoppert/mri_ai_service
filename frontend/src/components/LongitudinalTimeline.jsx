// frontend/src/components/LongitudinalTimeline.jsx
import { useEffect, useState } from 'react';
import { Table, Spin, Alert, Tag, Space, Tooltip } from 'antd';
import {
  getLongitudinalReport,
  getLongitudinalDiff,
  getLongitudinalVolumeDiff,
} from '../services/api';

const STATUS_LABEL = {
  new: 'новый',
  resolved: 'исчез',
  growing: 'растёт',
  stable: 'стабилен',
};

// Очаги, для которых автоматическое сопоставление между сессиями ненадёжно
// (KI-074): рядом в другой сессии есть очаг, и порог сопоставления решает,
// считать их одним очагом или новым/исчезнувшим. Порог предварительный, его
// значение — клинический вопрос, поэтому вердикт мы не меняем.
//
// В подсказке — только то, что нужно врачу: где смотреть и почему. Наша
// внутренняя механика (допуск, воксели, номера KI) сюда не идёт.
const renderBorderline = (pair) => {
  const marginal = (pair.lesions || []).filter((l) => l.borderline);
  if (marginal.length === 0) return null;
  const detail = marginal
    .map((l) => `${STATUS_LABEL[l.status] || l.status} — ${l.margin_mm} мм`)
    .join('; ');
  return (
    <Tooltip
      title={'Для этих очагов автоматическое сравнение сессий ненадёжно: рядом есть '
        + `очаг другой сессии (${detail}). Возможно, это один и тот же очаг, `
        + 'слегка сместившийся, а не появление или исчезновение. Стоит оценить их '
        + 'самостоятельно.'}
    >
      <Tag color="purple">{marginal.length} требуют проверки</Tag>
    </Tooltip>
  );
};

const LongitudinalTimeline = ({ patientId, lesionType, runId = null }) => {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [diffPairs, setDiffPairs] = useState([]);

  // У ГБМ очаг один: динамика измеряется объёмом по клиническим классам
  // (/volume-diff), а не сопоставлением отдельных очагов, как у МС (/diff).
  const isGbm = lesionType === 'glioblastoma';

  useEffect(() => {
    if (!patientId) return;
    setLoading(true);
    const fetchDiff = isGbm ? getLongitudinalVolumeDiff : getLongitudinalDiff;
    Promise.all([
      getLongitudinalReport(patientId, lesionType, runId),
      fetchDiff(patientId, lesionType, runId).catch(() => ({ pairs: [] })),
    ])
      .then(([reportResp, diffResp]) => {
        setData(reportResp.points);
        setDiffPairs(diffResp.pairs || []);
      })
      .catch(err => {
        if (err.response?.status === 404) setData([]);
        else setError('Не удалось загрузить динамику');
      })
      .finally(() => setLoading(false));
  }, [patientId, lesionType, runId, isGbm]);

  if (loading) return <Spin size="small" />;
  if (error) return <Alert message={error} type="warning" showIcon />;
  if (!data || data.length < 2) return null;

  const commonColumns = [
    { title: 'Дата', dataIndex: 'scan_date', key: 'date', width: 130 },
    { title: 'Сессия', dataIndex: 'session_id', key: 'session', width: 130 },
    {
      // У ГБМ это суммарная опухоль (CE+ + CE−), у МС — суммарный объём очагов.
      title: isGbm ? 'Опухоль (см³)' : 'Объём (см³)',
      dataIndex: 'total_volume_cm3',
      key: 'volume',
      align: 'right',
      render: val => val.toFixed(3),
    },
  ];

  // ГБМ: отёк отдельной колонкой, динамика — разницей объёма опухоли.
  // Знак, процент и направление считает сервер, здесь только показ.
  const gbmColumns = [
    {
      title: 'Отёк (см³)',
      dataIndex: 'edema_cm3',
      key: 'edema',
      align: 'right',
      render: val => (val === null || val === undefined ? '—' : val.toFixed(3)),
    },
    {
      title: 'Δ опухоли',
      key: 'tumor_delta',
      align: 'right',
      render: (_, record, idx) => {
        if (idx === 0) return '—';
        const pair = diffPairs.find(
          p => p.from_session_id === data[idx - 1].session_id && p.to_session_id === record.session_id
        );
        const core = (pair?.classes || []).find(c => c.name === 'tumor_core');
        if (!core) return <span style={{ color: '#bbb' }}>н/д</span>;
        const color = core.direction === 'growth' ? 'red'
          : core.direction === 'reduction' ? 'green' : 'default';
        // Процента нет, если в ранней сессии объём был нулевой.
        const percent = (core.delta_percent === null || core.delta_percent === undefined)
          ? ''
          : ` (${core.delta_percent > 0 ? '+' : ''}${core.delta_percent}%)`;
        return (
          <Tag color={color}>
            {core.delta_cm3 > 0 ? '+' : ''}{core.delta_cm3.toFixed(3)} см³{percent}
          </Tag>
        );
      },
    },
  ];

  const msColumns = [
    {
      title: 'Очагов',
      dataIndex: 'lesion_count',
      key: 'count',
      align: 'right',
      render: val => val ?? '—',
    },
    {
      title: 'Δ объём',
      key: 'delta',
      align: 'right',
      render: (_, record, idx) => {
        if (idx === 0) return '—';
        const pair = diffPairs.find(
          p => p.from_session_id === data[idx - 1].session_id && p.to_session_id === record.session_id
        );
        // When the sessions are not co-registered, the volume comparison spans
        // different anatomy/coverage and is not trustworthy either.
        if (pair && pair.reliable === false) {
          return (
            <Tooltip title="Сессии не ко-регистрированы — сравнение недостоверно">
              <Tag color="warning">⚠</Tag>
            </Tooltip>
          );
        }
        const prev = data[idx - 1].total_volume_cm3;
        const delta = record.total_volume_cm3 - prev;
        const color = delta > 0 ? 'red' : delta < 0 ? 'green' : 'default';
        return <Tag color={color}>{delta > 0 ? '+' : ''}{delta.toFixed(3)}</Tag>;
      },
    },
    {
      title: 'Новые / растущие',
      key: 'diff',
      align: 'center',
      render: (_, record, idx) => {
        if (idx === 0) return '—';
        const prevSessionId = data[idx - 1].session_id;
        const pair = diffPairs.find(
          p => p.from_session_id === prevSessionId && p.to_session_id === record.session_id
        );
        if (!pair) return <span style={{ color: '#bbb' }}>н/д</span>;
        // Guardrail: misaligned sessions would report all lesions as new+resolved.
        // Show an explicit warning instead of misleading clinical counts.
        if (pair.reliable === false) {
          return (
            <Tooltip title={`Сессии не ко-регистрированы (Dice мозга ${pair.coregistration_dice ?? '—'}). `
              + 'Динамика очагов недостоверна — вероятно, разное покрытие скана или сбой регистрации.'}>
              <Tag color="warning">⚠ не ко-регистрировано</Tag>
            </Tooltip>
          );
        }
        if (pair.new_count === 0 && pair.growing_count === 0 && pair.resolved_count === 0) {
          return <Tag color="green">стабильно</Tag>;
        }
        return (
          <Space size={4}>
            {pair.new_count > 0 && <Tag color="red">{pair.new_count} новых</Tag>}
            {pair.growing_count > 0 && <Tag color="orange">{pair.growing_count} растёт</Tag>}
            {pair.resolved_count > 0 && <Tag color="blue">{pair.resolved_count} исчезло</Tag>}
            {renderBorderline(pair)}
          </Space>
        );
      },
    },
  ];

  const columns = [...commonColumns, ...(isGbm ? gbmColumns : msColumns)];

  return (
    <Table
      columns={columns}
      dataSource={data.map((p, i) => ({ ...p, key: i }))}
      pagination={false}
      size="small"
      bordered
    />
  );
};

export default LongitudinalTimeline;
