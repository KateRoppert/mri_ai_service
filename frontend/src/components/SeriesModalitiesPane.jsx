/**
 * Правая панель «Серии и модальности»: одна таблица на все серии сессии.
 *
 * ПМИ, таблица 4, шаг 3 требует увидеть присвоенный тип последовательности
 * по КАЖДОЙ серии. Поэтому таблица ориентирована на серии, а не на слоты
 * модальностей: одна строка — одна серия, видно что ей присвоено. Пустые
 * слоты (которых не хватает) показаны в заголовке, потому что серии за ними
 * нет и строки тоже быть не может.
 *
 * Логика назначения перенесена из IncompletePatientDetail без изменений:
 * черновик модальность -> путь, одна серия не занимает две модальности,
 * на диск ничего не уходит до «Сохранить».
 */
import { useEffect, useState } from 'react';
import {
  Alert, Button, Divider, Popconfirm, Select, Space, Table, Tag, Tooltip,
  Typography, message,
} from 'antd';
import { DeleteOutlined } from '@ant-design/icons';
import { saveAssignment, discardSession, mergeSessions } from '../services/api';

const { Text } = Typography;

/** Этап 01 пишет имя как «ProtocolName | SeriesDescription». Когда обе
 *  половины совпадают, вторая только отнимает ширину у строки. */
const seriesName = (description) => {
  if (!description) return '';
  const parts = description.split('|').map((s) => s.trim()).filter(Boolean);
  if (parts.length === 2 && parts[0] === parts[1]) return parts[0];
  return description;
};

const REASON_LABELS = {
  unrecognized: 'алгоритм не распознал',
  lost_deduplication: 'алгоритм распознал, но выбрал другую копию',
  replaced_by_manual_relabel: 'заменена вручную ранее',
  from_other_session: 'перенесена из другой сессии пациента',
  cleared_by_doctor: 'снята врачом',
  currently_selected: 'сейчас выбрана для другой модальности',
};

// Как эти последовательности названы в ПМИ. Комиссия сверяет с протоколом
// дословно, а не переводит t2fl в T2-FLAIR в голове.
const PROTOCOL_NAMES = {
  t1: 'T1w',
  t1c: 'T1c',
  t2: 'T2w',
  t2fl: 'T2-FLAIR',
};

/** Черновик набора по тому, что пришло с сервера. */
const draftFromSession = (session) => {
  const draft = {};
  (session?.selected || []).forEach((s) => { draft[s.modality] = s.original_path; });
  return draft;
};

const SeriesModalitiesPane = ({ runId, session, sessions = [], onActionComplete }) => {
  // Черновик: модальность -> original_path. На диск ничего не уходит,
  // пока не нажата «Сохранить», так что решение можно переиграть.
  const [draft, setDraft] = useState({});
  const [saving, setSaving] = useState(false);
  const [discarding, setDiscarding] = useState(false);
  const [donorSessionId, setDonorSessionId] = useState(undefined);
  const [merging, setMerging] = useState(false);

  useEffect(() => {
    setDraft(draftFromSession(session));
    setDonorSessionId(undefined);
  }, [session]);

  if (!session) {
    return (
      <div style={{ padding: 40, textAlign: 'center', color: '#999' }}>
        Выберите исследование слева
      </div>
    );
  }

  const isReadOnly = session.status === 'discarded' || session.status === 'merged';
  const required = session.required || [];

  const initialDraft = draftFromSession(session);
  const isDirty = () => {
    const keys = new Set([...Object.keys(initialDraft), ...Object.keys(draft)]);
    return [...keys].some((k) => initialDraft[k] !== draft[k]);
  };

  const assign = (modality, path) => setDraft((prev) => {
    const next = { ...prev };
    // Одна серия не может занимать две модальности: освобождаем прежнюю.
    Object.keys(next).forEach((m) => { if (next[m] === path) delete next[m]; });
    next[modality] = path;
    return next;
  });

  const clearModality = (modality) => setDraft((prev) => {
    const next = { ...prev };
    delete next[modality];
    return next;
  });

  const handleSave = async () => {
    setSaving(true);
    try {
      const result = await saveAssignment(
        runId, session.patient_id, session.session_id, draft,
      );
      message.success(
        result.needs_reprocess
          ? 'Сохранено. Пациент будет переобработан при следующем запуске.'
          : 'Сохранено.',
      );
      if (result.kappa_warning) {
        // info, не warning: замена в Kappa предусмотрена и под контролем
        // оператора, так что это следующий шаг, а не проблема.
        message.info(result.kappa_warning, 8);
      }
      onActionComplete();
    } catch (err) {
      console.error('Ошибка сохранения набора:', err);
      message.error(err.response?.data?.detail || 'Не удалось сохранить набор');
    } finally {
      setSaving(false);
    }
  };

  const handleDiscard = async () => {
    setDiscarding(true);
    try {
      await discardSession(runId, session.patient_id, session.session_id);
      message.success('Сессия отброшена');
      onActionComplete();
    } catch (err) {
      console.error('Ошибка:', err);
      message.error('Не удалось отбросить сессию');
    } finally {
      setDiscarding(false);
    }
  };

  const handleMerge = async () => {
    if (!donorSessionId) {
      message.error('Выберите сессию для объединения');
      return;
    }
    setMerging(true);
    try {
      const result = await mergeSessions(
        runId, session.patient_id, session.session_id, donorSessionId);
      message.success(
        `Серии из ${donorSessionId} добавлены как альтернативы (${result.pulled_series})`);
      setDonorSessionId(undefined);
      onActionComplete();
    } catch (err) {
      console.error('Ошибка объединения:', err);
      message.error(err.response?.data?.detail || 'Не удалось объединить сессии');
    } finally {
      setMerging(false);
    }
  };

  const otherSessions = sessions.filter(
    (s) => s.patient_id === session.patient_id
      && s.session_id !== session.session_id
      && s.status !== 'merged'
      && s.status !== 'discarded',
  );

  // --- строки таблицы: одна серия = одна строка -----------------------------
  //
  // Серии приходят из двух источников: all_series (что выбрал алгоритм) и
  // excluded_series (альтернативы и нераспознанные). Присвоенная модальность
  // берётся из ЧЕРНОВИКА, а не из ответа сервера, иначе таблица не
  // отражала бы несохранённые правки врача.
  const pathToModality = {};
  Object.entries(draft).forEach(([modality, path]) => { pathToModality[path] = modality; });

  const byPath = new Map();
  (session.all_series || []).forEach((s) => {
    byPath.set(s.original_path, {
      original_path: s.original_path,
      series_description: s.series_description,
      slice_count: s.slice_count,
      detected_modality: s.modality,
      reason: null,
    });
  });
  (session.excluded_series || []).forEach((e) => {
    if (!byPath.has(e.original_path)) {
      byPath.set(e.original_path, {
        original_path: e.original_path,
        series_description: e.series_description,
        slice_count: e.slice_count,
        detected_modality: e.detected_modality,
        reason: e.reason,
      });
    }
  });

  const KIND_ORDER = { assigned: 0, alternative: 1, unrecognized: 2 };
  const rows = [...byPath.values()]
    .map((entry) => {
      const assigned = pathToModality[entry.original_path] || null;
      const kind = assigned
        ? 'assigned'
        : (entry.detected_modality ? 'alternative' : 'unrecognized');
      return { ...entry, assigned, kind, key: entry.original_path };
    })
    .sort((a, b) => {
      if (KIND_ORDER[a.kind] !== KIND_ORDER[b.kind]) {
        return KIND_ORDER[a.kind] - KIND_ORDER[b.kind];
      }
      if (a.assigned && b.assigned) {
        return required.indexOf(a.assigned) - required.indexOf(b.assigned);
      }
      return (a.series_description || '').localeCompare(b.series_description || '');
    });

  const missing = required.filter((m) => !draft[m]);

  const columns = [
    {
      title: 'Серия (имя из протокола DICOM)',
      dataIndex: 'series_description',
      key: 'series',
      // Имена серий длинные и переносятся по символам, если не дать ширину.
      width: 320,
      render: (val, row) => (
        <Space size={4} wrap={false}>
          <Text>{seriesName(val) || <Text type="secondary">без описания</Text>}</Text>
          {row.kind === 'unrecognized' && <Tag color="warning">не распознана</Tag>}
        </Space>
      ),
    },
    {
      title: 'Срезов',
      dataIndex: 'slice_count',
      key: 'slices',
      align: 'right',
      width: 90,
    },
    {
      title: 'Присвоенная модальность',
      key: 'assigned',
      width: 170,
      render: (_, row) => {
        if (row.assigned) {
          return (
            <Space size={4}>
              <Tag color="green">{row.assigned}</Tag>
              <Text type="secondary">{PROTOCOL_NAMES[row.assigned] || ''}</Text>
            </Space>
          );
        }
        if (row.detected_modality) {
          return (
            <Tooltip title="Алгоритм распознал тип, но в набор эта серия не вошла">
              <Tag color="blue">похоже на {row.detected_modality}</Tag>
            </Tooltip>
          );
        }
        return <Text type="secondary">—</Text>;
      },
    },
    {
      title: 'Состояние',
      key: 'state',
      width: 200,
      render: (_, row) => {
        if (row.assigned) return <Text type="secondary">в наборе</Text>;
        return (
          <Text type="secondary" style={{ fontSize: 12 }}>
            {REASON_LABELS[row.reason] || row.reason || 'не в наборе'}
          </Text>
        );
      },
    },
    {
      title: 'Действие',
      key: 'action',
      width: 230,
      render: (_, row) => {
        if (isReadOnly) return null;
        if (row.assigned) {
          return (
            <Button size="small" onClick={() => clearModality(row.assigned)}>
              Снять
            </Button>
          );
        }
        return (
          <Select
            size="small"
            style={{ width: 210 }}
            placeholder="Назначить модальность"
            value={undefined}
            onChange={(modality) => assign(modality, row.original_path)}
            options={required.map((m) => ({
              value: m,
              label: draft[m] ? `${m} — заменить` : `${m} — свободна`,
            }))}
          />
        );
      },
    },
  ];

  const statusBanner = () => {
    if (session.status === 'discarded') {
      return <Alert type="info" showIcon
                    message="Сессия отброшена — показано для справки, действия недоступны" />;
    }
    if (session.status === 'merged') {
      return <Alert type="info" showIcon
                    message={`Сессия объединена в ${session.merged_into_session_id}`} />;
    }
    if (missing.length > 0) {
      return (
        <Alert
          type="warning"
          showIcon
          message="Набор неполный"
          description={`Не хватает модальностей: ${missing
            .map((m) => `${m} (${PROTOCOL_NAMES[m] || m})`).join(', ')}`}
        />
      );
    }
    return (
      <Alert type="success" showIcon
             message="Набор полный — все обязательные модальности присвоены" />
    );
  };

  return (
    <Space direction="vertical" size="middle" style={{ width: '100%' }}>
      <div>
        <Text strong style={{ fontSize: 15 }}>
          {session.patient_id} · {session.session_id}
        </Text>
        <Text type="secondary" style={{ marginLeft: 8 }}>
          исходный ID: {session.original_id || '—'} · дата: {session.date || '—'}
        </Text>
      </div>

      {statusBanner()}

      <Table
        columns={columns}
        dataSource={rows}
        size="small"
        bordered
        pagination={false}
        locale={{ emptyText: 'Серий не найдено' }}
      />

      {!isReadOnly && (
        <Space>
          <Button type="primary" disabled={!isDirty()} loading={saving}
                  onClick={handleSave}>
            Сохранить
          </Button>
          <Button disabled={!isDirty()} onClick={() => setDraft(initialDraft)}>
            Отменить правки
          </Button>
        </Space>
      )}

      {!isReadOnly && (otherSessions.length > 0) && (
        <>
          <Divider style={{ margin: '4px 0' }} />
          <Space>
            <Text strong>Объединить с другой сессией пациента:</Text>
            <Select
              size="small"
              style={{ width: 220 }}
              placeholder="Выберите сессию"
              value={donorSessionId}
              onChange={setDonorSessionId}
              options={otherSessions.map((s) => ({
                label: `${s.session_id} (${s.date})`,
                value: s.session_id,
              }))}
            />
            <Popconfirm
              title="Перенести серии выбранной сессии сюда как альтернативы?"
              onConfirm={handleMerge}
              okText="Да"
              cancelText="Нет"
            >
              <Button size="small" loading={merging} disabled={!donorSessionId}>
                Объединить
              </Button>
            </Popconfirm>
          </Space>
        </>
      )}

      {!isReadOnly && (
        <>
          <Divider style={{ margin: '4px 0' }} />
          <Popconfirm
            title="Отбросить сессию? Данные не удаляются, но она уйдёт из очереди."
            onConfirm={handleDiscard}
            okText="Да"
            cancelText="Нет"
          >
            <Button danger size="small" icon={<DeleteOutlined />} loading={discarding}>
              Отбросить сессию
            </Button>
          </Popconfirm>
        </>
      )}
    </Space>
  );
};

export default SeriesModalitiesPane;
