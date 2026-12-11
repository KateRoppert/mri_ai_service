/**
 * «Серии и модальности» — состав всех исследований прогона и сопоставление
 * серий с присвоенными модальностями.
 *
 * Одна модалка вместо двух уровней: слева навигатор по сессиям,
 * сгруппированный по срочности, справа таблица серий выбранной сессии.
 * Группы идут в том порядке, в каком врачу надо на них смотреть: сначала
 * неполные, потом с альтернативами, и только потом благополучные — чтобы не
 * выискивать проблемные вручную среди пятисот.
 *
 * Правило «почему сессия требует внимания» живёт на сервере (review_reason),
 * здесь оно только раскладывается по группам.
 */
import { useEffect, useMemo, useState } from 'react';
import {
  Alert, Badge, Button, Collapse, Divider, Empty, Input, Modal, Popconfirm,
  Space, Spin, Tag, Typography, message,
} from 'antd';
import { ReloadOutlined, SyncOutlined, SearchOutlined } from '@ant-design/icons';
import {
  getIncompletePatients, requeuePipelineRun, cancelQueuedRequeue,
} from '../services/api';
import SeriesModalitiesPane from './SeriesModalitiesPane';

const { Text } = Typography;

// Порядок групп — это и есть порядок внимания врача.
const GROUPS = [
  { key: 'incomplete', label: 'Неполные', color: 'orange', urgent: true,
    hint: 'Не хватает обязательных модальностей' },
  { key: 'alternatives', label: 'С альтернативами', color: 'blue', urgent: true,
    hint: 'Набор полный, но есть серии-кандидаты вне набора' },
  { key: 'reviewed', label: 'Стали полными', color: 'green', urgent: false,
    hint: 'Исправлены вручную — подтверждение показывается один раз' },
  { key: 'clean', label: 'Остальные', color: 'default', urgent: false,
    hint: 'Решать нечего: набор полный, альтернатив нет' },
  { key: 'resolved', label: 'Решения приняты', color: 'default', urgent: false,
    hint: 'Отброшенные и объединённые — журнал решений' },
];

const groupOf = (session) => {
  switch (session.review_reason) {
    case 'incomplete': return 'incomplete';
    case 'alternatives': return 'alternatives';
    case 'reviewed': return 'reviewed';
    case 'discarded':
    case 'merged': return 'resolved';
    default: return 'clean';
  }
};

const sessionKey = (s) => `${s.patient_id}_${s.session_id}`;

const SeriesModalities = ({ runId, visible, onClose, canRequeue = true, onRequeued }) => {
  const [loading, setLoading] = useState(false);
  const [sessions, setSessions] = useState([]);
  const [error, setError] = useState(null);
  const [selectedKey, setSelectedKey] = useState(null);
  const [search, setSearch] = useState('');
  const [requeuing, setRequeuing] = useState(false);
  // Приходит с сервера, а не держится в этой вкладке: иначе врач,
  // обновивший страницу, не узнал бы, что запуск уже стоит в очереди.
  const [queued, setQueued] = useState(false);
  // Занятость пути знает сервер: canRequeue выводится из статуса этого
  // прогона и для остановленного тоже ложен, хотя путь свободен.
  const [pathBusy, setPathBusy] = useState(!canRequeue);
  const [cancelling, setCancelling] = useState(false);

  useEffect(() => {
    if (visible && runId) {
      fetchSessions();
    }
  }, [visible, runId]); // eslint-disable-line react-hooks/exhaustive-deps

  const fetchSessions = async () => {
    setLoading(true);
    setError(null);
    try {
      // scope=all: ПМИ требует видеть присвоенную модальность по каждой
      // серии, а не только у проблемных пациентов.
      const data = await getIncompletePatients(runId, { scope: 'all' });
      setSessions(data.sessions || []);
      setQueued(data.queued_requeue === true);
      setPathBusy(data.path_busy === true);
    } catch (err) {
      console.error('Ошибка загрузки состава исследований:', err);
      setError('Не удалось загрузить состав исследований');
    } finally {
      setLoading(false);
    }
  };

  const handleCancelQueued = async () => {
    setCancelling(true);
    try {
      const result = await cancelQueuedRequeue(runId);
      setQueued(false);
      message.success(
        result.cancelled ? 'Запуск снят с очереди' : 'В очереди ничего не было',
      );
    } catch (err) {
      console.error('Ошибка снятия с очереди:', err);
      message.error('Не удалось снять запуск с очереди');
    } finally {
      setCancelling(false);
    }
  };

  const handleRequeue = async () => {
    setRequeuing(true);
    try {
      const result = await requeuePipelineRun(runId);
      if (result.queued) {
        // Путь занят — запуск встал в очередь. Модалку не закрываем: врач
        // должен увидеть, что произошло, и иметь возможность отменить.
        setQueued(true);
        message.info(
          'Запуск поставлен в очередь — начнётся после завершения текущего.', 6,
        );
        return;
      }
      message.success(
        `Обработка перезапущена (run_id: ${result.run_id.substring(0, 8)}...). `
        + 'Отслеживайте прогресс во вкладке «История запусков».',
      );
      onClose();
      if (onRequeued) {
        onRequeued(result);
      }
    } catch (err) {
      console.error('Ошибка перезапуска:', err);
      const detail = err.response?.data?.detail;
      if (err.response?.status === 409 && detail) {
        message.error(detail);
      } else {
        message.error('Не удалось перезапустить обработку');
      }
    } finally {
      setRequeuing(false);
    }
  };

  const grouped = useMemo(() => {
    const needle = search.trim().toLowerCase();
    const matches = (s) => !needle
      || (s.patient_id || '').toLowerCase().includes(needle)
      || (s.original_id || '').toLowerCase().includes(needle)
      || (s.session_id || '').toLowerCase().includes(needle);

    const buckets = {};
    GROUPS.forEach((g) => { buckets[g.key] = []; });
    [...sessions]
      .sort((a, b) => (a.patient_id || '').localeCompare(b.patient_id || '')
        || (a.session_id || '').localeCompare(b.session_id || ''))
      .filter(matches)
      .forEach((s) => { buckets[groupOf(s)].push(s); });
    return buckets;
  }, [sessions, search]);

  // Очередь внимания: неполные, затем с альтернативами. По ней ходит кнопка
  // «следующая требующая внимания».
  const attentionQueue = useMemo(
    () => GROUPS.filter((g) => g.urgent).flatMap((g) => grouped[g.key] || []),
    [grouped],
  );

  // Открываемся сразу на том, что требует внимания, — иначе врач начинал бы
  // с благополучной сессии и сам искал проблемную.
  useEffect(() => {
    if (!sessions.length) {
      setSelectedKey(null);
      return;
    }
    const stillThere = sessions.some((s) => sessionKey(s) === selectedKey);
    if (stillThere) return;
    const first = attentionQueue[0] || sessions[0];
    setSelectedKey(first ? sessionKey(first) : null);
  }, [sessions]); // eslint-disable-line react-hooks/exhaustive-deps

  const selected = sessions.find((s) => sessionKey(s) === selectedKey) || null;

  const goToNextAttention = () => {
    if (!attentionQueue.length) return;
    const idx = attentionQueue.findIndex((s) => sessionKey(s) === selectedKey);
    const next = attentionQueue[(idx + 1) % attentionQueue.length];
    setSelectedKey(sessionKey(next));
  };

  const renderSessionRow = (s) => {
    const key = sessionKey(s);
    const isSelected = key === selectedKey;
    return (
      <div
        key={key}
        onClick={() => setSelectedKey(key)}
        style={{
          padding: '6px 8px',
          cursor: 'pointer',
          borderRadius: 4,
          background: isSelected ? '#e6f4ff' : 'transparent',
          borderLeft: isSelected ? '3px solid #1677ff' : '3px solid transparent',
        }}
      >
        <div style={{ fontWeight: isSelected ? 600 : 400 }}>
          {s.patient_id} <Text type="secondary">/ {s.session_id}</Text>
        </div>
        <Text type="secondary" style={{ fontSize: 12 }}>
          {s.original_id || '—'}
          {s.missing && s.missing.length > 0 && ` · нет: ${s.missing.join(', ')}`}
        </Text>
      </div>
    );
  };

  const collapseItems = GROUPS.map((g) => {
    const list = grouped[g.key] || [];
    return {
      key: g.key,
      label: (
        <Space size={6}>
          <Text strong={g.urgent}>{g.label}</Text>
          <Badge count={list.length} showZero
                 color={list.length ? g.color : '#d9d9d9'} />
        </Space>
      ),
      extra: null,
      children: list.length === 0
        ? <Text type="secondary" style={{ fontSize: 12 }}>{g.hint}</Text>
        : <div>{list.map(renderSessionRow)}</div>,
    };
  });

  return (
    <Modal
      title="Серии и модальности"
      open={visible}
      onCancel={onClose}
      width={1250}
      footer={null}
    >
      {queued && (
        <Alert
          type="info"
          showIcon
          style={{ marginBottom: 12 }}
          message="Запуск в очереди"
          description="Начнётся автоматически, когда завершится текущая обработка."
          action={
            <Button size="small" loading={cancelling} onClick={handleCancelQueued}>
              Отменить
            </Button>
          }
        />
      )}

      <Space style={{ marginBottom: 12 }} wrap>
        {/* Кнопка доступна всегда. Пока путь занят, запуск встаёт в очередь —
            врачу незачем возвращаться позже и вспоминать, что он хотел. */}
        <Popconfirm
          title={pathBusy
            ? 'Сейчас идёт обработка. Поставить запуск в очередь — начнётся после её завершения?'
            : 'Перезапустить обработку? Уже обработанные пациенты будут пропущены.'}
          onConfirm={handleRequeue}
          okText="Да"
          cancelText="Нет"
        >
          <Button type="primary" icon={<SyncOutlined />} loading={requeuing}>
            {pathBusy ? 'Поставить в очередь' : 'Запустить обработку'}
          </Button>
        </Popconfirm>
        <Button icon={<ReloadOutlined />} onClick={fetchSessions}>
          Обновить
        </Button>
        <Button onClick={goToNextAttention} disabled={attentionQueue.length === 0}>
          Следующая требующая внимания ({attentionQueue.length})
        </Button>
      </Space>

      {error && (
        <Alert type="error" description={error} showIcon style={{ marginBottom: 12 }} />
      )}

      {loading ? (
        <div style={{ textAlign: 'center', padding: '40px 0' }}>
          <Spin size="large" />
        </div>
      ) : (
        <div style={{ display: 'flex', gap: 16, alignItems: 'flex-start' }}>
          <div style={{ width: 300, flexShrink: 0 }}>
            <Input
              size="small"
              allowClear
              prefix={<SearchOutlined />}
              placeholder="Поиск: sub-123, исходный ID, ses-001"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              style={{ marginBottom: 8 }}
            />
            <div style={{ maxHeight: 560, overflowY: 'auto' }}>
              <Collapse
                size="small"
                items={collapseItems}
                defaultActiveKey={['incomplete', 'alternatives']}
              />
            </div>
          </div>

          <Divider type="vertical" style={{ height: 560, margin: 0 }} />

          <div style={{ flex: 1, minWidth: 0 }}>
            {sessions.length === 0 ? (
              <Empty description="Нет обработанных исследований в этом прогоне" />
            ) : (
              <SeriesModalitiesPane
                runId={runId}
                session={selected}
                sessions={sessions}
                onActionComplete={fetchSessions}
              />
            )}
          </div>
        </div>
      )}
    </Modal>
  );
};

export default SeriesModalities;
