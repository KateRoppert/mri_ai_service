/**
 * Компонент для отображения истории запусков pipeline
 */
import { useState, useEffect, useRef } from 'react';
import { Table, Tag, Space, Button, Select, Card, message, Modal, List, Tooltip, Alert, Popconfirm } from 'antd';
import { 
  EyeOutlined, 
  FileTextOutlined,
  ReloadOutlined,
  CheckCircleOutlined,
  CloseCircleOutlined,
  SyncOutlined,
  MedicineBoxOutlined,
  PauseCircleOutlined,
  DeleteOutlined,
} from '@ant-design/icons';
import {
  getPipelineHistory,
  retryKappaUpload,
  replaceKappaEntity,
  getKappaDeliverySummary,
  deleteRuns,
} from '../services/api';
import { confirmAndResume } from '../utils/resumeRun';
import { formatDateTime, serverDateValue } from '../utils/datetime';

/**
 * Отпечаток сводки. Пока числа те же — плашку закрыли осознанно; как только
 * появился ещё один непоехавший прогон, она возвращается.
 */
const summaryKey = (s) => `${s?.needs_attention ?? 0}:${s?.pending ?? 0}`;

/**
 * Идёт прямо сейчас — такую запись удалить нельзя: процесс ещё пишет в неё.
 * Это единственный отказ, и он технический. Всё остальное, включая
 * недоставленное в Kappa, решает оператор: статус он видит в строке.
 */
const isInFlight = (run) => run?.status === 'running' || run?.status === 'pending';

/** Числится недоставленным в Kappa — не запрет, но об этом предупреждаем. */
const isUndelivered = (run) =>
  run?.kappa_upload?.status === 'pending' ||
  run?.kappa_upload?.status === 'needs_attention';

import DeidentificationCheck from './DeidentificationCheck';

const PipelineHistory = ({ onShowVisualization, onShowQualityReport, onShowClinicalReport, onShowIncompletePatients, onShowPipelineLosses, onRunResumed }) => {
  const [loading, setLoading] = useState(false);
  const [history, setHistory] = useState([]);
  const [total, setTotal] = useState(0);
  const [currentPage, setCurrentPage] = useState(1);
  const [pageSize] = useState(20);
  const [statusFilter, setStatusFilter] = useState('all');
  const [deliverySummary, setDeliverySummary] = useState(null);
  const [deliveryDetail, setDeliveryDetail] = useState(null);
  const [retrying, setRetrying] = useState(false);
  const [selectedKeys, setSelectedKeys] = useState([]);
  const [deleting, setDeleting] = useState(false);
  const [replacing, setReplacing] = useState(null);
  // Закрытие сводной плашки. Ключ — сами числа, а не флаг: иначе плашка,
  // закрытая один раз, не вернулась бы при новой проблеме, и оператор
  // перестал бы узнавать о непоехавших прогонах вообще.
  const [dismissedSummary, setDismissedSummary] = useState(() => {
    try {
      return localStorage.getItem('kappa_summary_dismissed') || '';
    } catch {
      return '';
    }
  });

  /**
   * Загружаем историю при монтировании и при изменении фильтров
   */
  useEffect(() => {
    fetchHistory();
  }, [currentPage, statusFilter]); // eslint-disable-line react-hooks/exhaustive-deps

  // Track "is anything running" in a ref so the poll interval can read the
  // latest value without being torn down and recreated on every history update.
  const hasRunningRef = useRef(false);
  const hasPendingDeliveryRef = useRef(false);
  useEffect(() => {
    hasRunningRef.current = history.some(run => run.status === 'running');
    hasPendingDeliveryRef.current = history.some(
      (run) => run.kappa_upload?.status === 'pending',
    );
  }, [history]);

  // One stable 5s interval per page/filter. It refetches only while something is
  // actually running (read via the ref). Previously `history` was in the deps,
  // so every fetch recreated the interval; combined with runs stuck in 'running'
  // that never resolved, this polled the backend without end.
  useEffect(() => {
    const interval = setInterval(() => {
      if (hasRunningRef.current || hasPendingDeliveryRef.current) {
        fetchHistory({ silent: true });
      }
    }, 2000);
    return () => clearInterval(interval);
  }, [currentPage, statusFilter]); // eslint-disable-line react-hooks/exhaustive-deps

  /**
   * Заменить версию пациента в Kappa результатами переобработки.
   * Идемпотентно: при частичном успехе действие можно повторить.
   */
  const handleReplace = async (blocked) => {
    const [patient, session] = (blocked.session || '').split('_');
    setReplacing(blocked.session);
    try {
      const r = await replaceKappaEntity(deliveryDetail.run_id, patient, session);
      if (r.failed?.length) {
        message.warning(
          `Заменено ${r.patched}, но не удалось: ${r.failed.join(', ')}. `
          + 'Можно повторить — замена идемпотентна.', 8,
        );
      } else if (r.delete_job === 'running') {
        message.warning(
          `Заменено файлов: ${r.patched}. Удаление лишних ещё идёт в Kappa — `
          + 'проверьте сущность через минуту.', 8,
        );
      } else {
        message.success(
          `Заменено файлов: ${r.patched}, добавлено ${r.added}, `
          + `удалено ${r.deleted}`,
        );
      }
      setDeliveryDetail(null);
      fetchHistory();
    } catch (e) {
      console.error('Ошибка замены в Kappa:', e);
      message.error(e?.response?.data?.detail || 'Не удалось заменить в Kappa');
    } finally {
      setReplacing(null);
    }
  };

  /**
   * Получить историю запусков
   */
  const fetchHistory = async (opts = {}) => {
    const silent = opts.silent === true;
    if (!silent) setLoading(true);

    try {
      const offset = (currentPage - 1) * pageSize;
      const data = await getPipelineHistory(pageSize, offset);

      let filteredRuns = data.runs || [];
      if (statusFilter !== 'all') {
        filteredRuns = filteredRuns.filter(run => run.status === statusFilter);
      }

      setHistory(filteredRuns);
      setTotal(statusFilter === 'all' ? data.total : filteredRuns.length);

      // Counts every run, not just this page — the whole point is the run
      // that failed days ago and has scrolled out of sight. A failing
      // summary must never take the history list down with it.
      try {
        setDeliverySummary(await getKappaDeliverySummary());
      } catch (summaryErr) {
        console.warn('Сводка по выгрузке недоступна:', summaryErr);
      }
    } catch (err) {
      console.error('Ошибка загрузки истории:', err);
      if (!silent) message.error('Не удалось загрузить историю запусков');
    } finally {
      if (!silent) setLoading(false);
    }
  };

  /**
   * Получить конфигурацию для отображения статуса
   */
  const getStatusConfig = (status) => {
    switch (status) {
      case 'completed':
        return {
          color: 'success',
          icon: <CheckCircleOutlined />,
          text: 'Завершён',
        };
      case 'running':
        return {
          color: 'processing',
          icon: <SyncOutlined spin />,
          text: 'Выполняется',
        };
      case 'failed':
        return {
          color: 'error',
          icon: <CloseCircleOutlined />,
          text: 'Ошибка',
        };
      case 'stopped':
        return {
          color: 'orange',
          icon: <PauseCircleOutlined />,
          text: 'Остановлен',
        };
      case 'pending':
      default:
        return {
          color: 'default',
          icon: <SyncOutlined />,
          text: 'Ожидание',
        };
    }
  };

  /**
   * Возобновить остановленный запуск. При 409 с differences — диалог
   * выбора: продолжить на сохранённых настройках или отменить.
   */
  const handleResume = async (runId) => {
    // Resuming creates a NEW run; onRunResumed lets the app switch to it so
    // the pipeline tab stops showing the stopped one.
    await confirmAndResume(runId, {
      onResumed: (result) => {
        fetchHistory();
        onRunResumed?.(result);
      },
    });
  };

  /**
   * Форматирование даты. Бэкенд отдаёт UTC без смещения, поэтому разбор и
   * показ — через общий помощник: см. `utils/datetime.js`.
   */
  const formatDate = (dateString) => formatDateTime(dateString);

  /**
    * Форматировать длительность из секунд
    */
  const formatDuration = (durationSeconds) => {
  if (!durationSeconds) return '-';

  const minutes = Math.floor(durationSeconds / 60);
  const seconds = durationSeconds % 60;

  return `${minutes}м ${seconds}с`;
  };

  /** Сессии, потерянные при обработке: входят в счёт, в Kappa не грузятся. */
  const notProcessed = (d) => d.not_processed || [];

  /** Человеческая подпись к состоянию выгрузки в Kappa. */
  const deliveryLabel = (d) => {
    const have = `${d.delivered ?? 0} из ${d.total ?? 0}`;
    // total = 0 до первой удачной попытки значит «ещё не считали», а не
    // «отправлять нечего». Показывать «0 из 0» — врать оператору, будто
    // работы нет, тогда как её просто ещё не пересчитали.
    const counted = (d.total ?? 0) > 0;
    if (d.status === 'done') {
      const lost = notProcessed(d).length;
      if (lost > 0) {
        return `Kappa ${d.delivered}/${d.total} · ${lost} ${lost === 1 ? 'не обработана' : 'не обработаны'}`;
      }
      return `Kappa ${d.delivered}/${d.total}`;
    }
    if (d.status === 'needs_attention') {
      if (!counted) return 'нужна проверка';
      return d.reason === 'stuck'
        ? `${have} · не удаётся выгрузить`
        : `${have} · нужна проверка`;
    }
    if (d.reason === 'no_session') {
      return counted
        ? `${have} в Kappa · нужен вход в Kappa`
        : 'ожидает выгрузки · нужен вход в Kappa';
    }
    if (d.reason === 'network') {
      return counted
        ? `${have} в Kappa · досылка, когда сервис будет доступен`
        : 'ожидает выгрузки · Kappa недоступна';
    }
    if (!counted) return 'ожидает выгрузки';
    if ((d.delivered ?? 0) < (d.total ?? 0)) {
      return `${have} в Kappa · загружается`;
    }
    return `${have} · досылается`;
  };

  const deliveryHint = (d) => {
    if (d.status === 'done') {
      return notProcessed(d).length > 0
        ? 'Все обработанные сессии есть в Kappa. Остальные не дошли до конца '
          + 'обработки и не загружались — причины в «Потерянных пациентах».'
        : 'Все сессии этого запуска есть в Kappa';
    }
    if (d.reason === 'no_session') {
      return 'Нет входа в Kappa. Данные уйдут, как только вход будет выполнен.';
    }
    if (d.reason === 'network') {
      return 'Уже загруженные сессии на месте. Остальные уйдут сами, когда Kappa снова ответит.';
    }
    if (d.status === 'pending') {
      return (d.total ?? 0) > 0
        ? 'Часть сессий уже в Kappa, остальные загружаются сейчас.'
        : 'Счётчик появится после первой попытки выгрузки.';
    }
    return 'Показать подробности выгрузки';
  };

  /**
   * Колонки таблицы
   */
  /**
   * Удалить переданные записи и разобрать ответ.
   *
   * Отказ по отдельной строке не делает вызов неуспешным, поэтому читаем
   * `refused`, а не только код ответа: при очистке истории нормально, что
   * один прогон идёт прямо сейчас, а остальные удалились.
   */
  const runDelete = async (runIds) => {
    if (runIds.length === 0) return;
    setDeleting(true);
    try {
      const result = await deleteRuns(runIds);
      const removed = (result.deleted || []).length;
      const refused = result.refused || [];
      if (removed > 0) {
        message.success(`Удалено записей: ${removed}`);
      }
      if (refused.length > 0) {
        message.warning(
          `Пропущено: ${refused.length} — выполняются прямо сейчас`,
        );
      }
      setSelectedKeys([]);
      await fetchHistory();
    } catch (error) {
      message.error(
        `Не удалось удалить: ${error.response?.data?.detail || error.message}`,
      );
    } finally {
      setDeleting(false);
    }
  };

  /**
   * «Очистить историю» — обо всех записях, а не только о текущей странице и
   * не только о выбранном фильтре. Поэтому сначала запрашиваем полный
   * список, а подтверждение называет точные числа: сколько уйдёт, сколько
   * пропустится и сколько из уходящих числятся недоставленными в Kappa.
   * Иначе оператор нажимает «очистить» в одном смысле, а получает другой.
   */
  const handleClearAll = async () => {
    setDeleting(true);
    let all = [];
    try {
      const data = await getPipelineHistory(10000, 0);
      all = data.runs || [];
    } catch (error) {
      message.error(`Не удалось получить список: ${error.message}`);
      setDeleting(false);
      return;
    }
    setDeleting(false);

    const deletable = all.filter((run) => !isInFlight(run));
    const busy = all.length - deletable.length;
    const undelivered = deletable.filter(isUndelivered).length;

    if (deletable.length === 0) {
      message.info('Удалять нечего: все записи выполняются прямо сейчас');
      return;
    }

    Modal.confirm({
      title: 'Очистить историю запусков?',
      okText: `Удалить ${deletable.length}`,
      okButtonProps: { danger: true },
      cancelText: 'Отмена',
      width: 520,
      content: (
        <Space direction="vertical" size={8}>
          <span>Будет удалено записей: <b>{deletable.length}</b>.</span>
          {busy > 0 && (
            <span>Пропущено как выполняющиеся: <b>{busy}</b>.</span>
          )}
          {undelivered > 0 && (
            <Alert
              type="warning"
              showIcon
              message={`Из них ещё не выгружены в Kappa: ${undelivered}`}
              description="Записи уйдут вместе с невыполненной выгрузкой."
            />
          )}
          <span style={{ color: '#888' }}>
            Результаты на диске остаются — удаляются только записи истории.
          </span>
        </Space>
      ),
      onOk: () => runDelete(deletable.map((run) => run.run_id)),
    });
  };

  const rowSelection = {
    selectedRowKeys: selectedKeys,
    onChange: setSelectedKeys,
    // Галочка неактивна там, где удаление невозможно: правило видно ДО
    // действия, а не прилетает ошибкой после.
    getCheckboxProps: (record) => ({ disabled: isInFlight(record) }),
    columnWidth: 36,
  };

  const selectedRuns = history.filter((run) => selectedKeys.includes(run.run_id));
  const selectedUndelivered = selectedRuns.filter(isUndelivered).length;

  const columns = [
    {
      title: 'Дата запуска',
      dataIndex: 'created_at',
      key: 'created_at',
      // Идентификатор под датой: отдельная колонка ID забирала ширину,
      // на которой не помещалась колонка действий.
      width: 124,
      render: (date, record) => (
        <div>
          <div style={{ whiteSpace: 'nowrap' }}>{formatDate(date)}</div>
          <div
            style={{ fontFamily: 'monospace', fontSize: 11, color: '#8c8c8c', lineHeight: 1.2 }}
            title={record.run_id}
          >
            {record.run_id.substring(0, 8)}...
          </div>
        </div>
      ),
      sorter: (a, b) => serverDateValue(a.created_at) - serverDateValue(b.created_at),
    },
    {
      title: 'Статус',
      dataIndex: 'status',
      key: 'status',
      width: 92,
      render: (status) => {
        const config = getStatusConfig(status);
        return (
          <Tag color={config.color} icon={config.icon}>
            {config.text}
          </Tag>
        );
      },
    },
    {
      title: (
        <span style={{ display: 'inline-block', lineHeight: 1.2, whiteSpace: 'normal' }}>
          Входные<br />данные
        </span>
      ),
      dataIndex: 'input_path',
      key: 'input_path',
      render: (path) => (
        <span
          style={{
            fontSize: 12,
            display: 'block',
            overflow: 'hidden',
            textOverflow: 'ellipsis',
            whiteSpace: 'nowrap',
          }}
          title={path}
        >
          {path}
        </span>
      ),
      width: 88,
    },
    {
      title: 'Качество',
      key: 'quality',
      width: 96,
      render: (_, record) => {
        if (!record.quality_score) return '-';
        
        const score = record.quality_score;
        let color = 'default';
        if (score >= 80) color = 'success';
        else if (score >= 60) color = 'warning';
        else color = 'error';
        
        return (
          <Tag color={color}>
            {score.toFixed(1)}
          </Tag>
        );
      },
      sorter: (a, b) => (a.quality_score || 0) - (b.quality_score || 0),
    },
    {
      title: 'Kappa',
      key: 'kappa_upload',
      // Было 280px — на узком окне тег «Kappa 1/1» не нуждается в такой
      // ширине, а действия из-за неё уезжали за край.
      width: 108,
      render: (_, record) => {
        const d = record.kappa_upload;
        if (!d) return <span style={{ color: '#bbb' }}>—</span>;
        const color = d.status === 'done'
          ? (notProcessed(d).length > 0 ? 'warning' : 'success')
          : d.status === 'needs_attention' ? 'error' : 'processing';
        return (
          <Tooltip title={deliveryHint(d)}>
            <Tag
              color={color}
              style={{ cursor: 'pointer', marginInlineEnd: 0 }}
              onClick={() => setDeliveryDetail(record)}
            >
              {deliveryLabel(d)}
            </Tag>
          </Tooltip>
        );
      },
    },
    {
      title: 'Длительность',
      key: 'duration',
      width: 116,
      render: (_, record) => formatDuration(record.duration_seconds),
    },
    {
      title: 'Действия',
      key: 'actions',
      // Самая широкая колонка: подписи кнопок должны читаться целиком.
      width: 250,
      render: (_, record) => (
        <Space direction="vertical" size={2} style={{ display: 'flex' }}>
          {record.status === 'stopped' && (
            <Button size="small" onClick={() => handleResume(record.run_id)}>
              Возобновить
            </Button>
          )}
          {record.current_stage >= 1 && (
            /* Деперсонализация проверяема сразу после этапа приёма данных —
               ждать конца всего прогона не нужно (ПМИ, таблица 3). */
            <DeidentificationCheck runId={record.run_id} />
          )}
          {record.status === 'completed' && record.current_stage >= 3
            && record.lesion_type !== 'tuberculosis' && (
            <Button
              type="link"
              size="small"
              icon={<FileTextOutlined />}
              onClick={() => onShowQualityReport(record.run_id)}
            >
              Отчёт качества
            </Button>
          )}
          {record.status === 'completed' && record.current_stage >= 7
            && record.lesion_type !== 'tuberculosis' && (
            <Button
              type="link"
              size="small"
              icon={<MedicineBoxOutlined />}
              onClick={() => onShowClinicalReport(record.run_id, record.lesion_type || 'glioblastoma')}
            >
              Клинический отчёт
            </Button>
          )}
          {record.status === 'completed'
            && (record.current_stage >= 6 || record.lesion_type === 'tuberculosis') && (
            <Button
              type="primary"
              size="small"
              icon={<EyeOutlined />}
              onClick={() => onShowVisualization(record.run_id, record.lesion_type || 'glioblastoma')}
            >
              {record.lesion_type === 'tuberculosis' ? 'Снимок' : '3D'}
            </Button>
          )}
          {record.current_stage >= 1 && record.status !== 'pending' && (
            <Button
              type="link"
              size="small"
              onClick={() => onShowIncompletePatients(record.run_id, record.status)}
            >
              Серии и модальности
            </Button>
          )}
          {record.current_stage >= 1 && record.status !== 'pending' && (
            <Button
              type="link"
              size="small"
              onClick={() => onShowPipelineLosses(record.run_id)}
            >
              Потерянные пациенты
            </Button>
          )}
        </Space>
      ),
    },
  ];

  return (
    <>
    {deliverySummary
      && (deliverySummary.pending > 0 || deliverySummary.needs_attention > 0)
      && summaryKey(deliverySummary) !== dismissedSummary && (
      <Alert
        type={deliverySummary.needs_attention > 0 ? 'error' : 'warning'}
        showIcon
        closable
        onClose={() => {
          const key = summaryKey(deliverySummary);
          setDismissedSummary(key);
          try {
            localStorage.setItem('kappa_summary_dismissed', key);
          } catch {
            // Приватный режим или заблокированное хранилище: плашка
            // закроется до перезагрузки, и это нормально.
          }
        }}
        style={{ marginBottom: 16 }}
        message={
          deliverySummary.needs_attention > 0
            ? `Требуют внимания: ${deliverySummary.needs_attention}`
            : `Ожидают выгрузки в Kappa: ${deliverySummary.pending}`
        }
        description={
          deliverySummary.needs_attention > 0
            ? (
              `Автоматический повтор не поможет для ${deliverySummary.needs_attention} `
              + `${deliverySummary.needs_attention === 1 ? 'запуска' : 'запусков'}`
              + (deliverySummary.pending > 0
                ? `; ещё ${deliverySummary.pending} досылается автоматически.`
                : '.')
              + ' Найдите их по тегу в колонке «Kappa» — они могут быть на других страницах.'
            )
            : 'Данные не потеряны — досылка идёт сама. Прогоны могут быть на других страницах истории.'
        }
      />
    )}
    <Card 
      title="История запусков"
      extra={
        <Space>
          <Select
            value={statusFilter}
            onChange={setStatusFilter}
            style={{ width: 150 }}
            options={[
              { label: 'Все статусы', value: 'all' },
              { label: 'Завершённые', value: 'completed' },
              { label: 'Выполняются', value: 'running' },
              { label: 'С ошибками', value: 'failed' },
            ]}
          />
          <Popconfirm
            title={`Удалить записей: ${selectedKeys.length}?`}
            description={
              <div style={{ maxWidth: 320 }}>
                {selectedUndelivered > 0 && (
                  <div style={{ marginBottom: 4 }}>
                    Из них не выгружены в Kappa: <b>{selectedUndelivered}</b>.
                  </div>
                )}
                Результаты на диске остаются — уйдут только записи истории.
              </div>
            }
            okText="Удалить"
            okButtonProps={{ danger: true }}
            cancelText="Отмена"
            disabled={selectedKeys.length === 0}
            onConfirm={() => runDelete(selectedKeys)}
          >
            <Button
              danger
              icon={<DeleteOutlined />}
              disabled={selectedKeys.length === 0}
              loading={deleting}
            >
              Удалить выбранные{selectedKeys.length > 0 ? ` (${selectedKeys.length})` : ''}
            </Button>
          </Popconfirm>
          <Button
            danger
            icon={<DeleteOutlined />}
            onClick={handleClearAll}
            loading={deleting}
          >
            Очистить историю
          </Button>
          <Button
            icon={<ReloadOutlined />}
            onClick={fetchHistory}
            loading={loading}
          >
            Обновить
          </Button>
        </Space>
      }
    >
      <Table
        columns={columns}
        dataSource={history}
        rowKey="run_id"
        tableLayout="fixed"
        size="small"
        rowSelection={rowSelection}
        loading={loading}
        pagination={{
          current: currentPage,
          pageSize: pageSize,
          total: total,
          onChange: setCurrentPage,
          showSizeChanger: false,
          showTotal: (total) => `Всего запусков: ${total}`,
        }}
      />
    </Card>
      <Modal
        open={!!deliveryDetail}
        onCancel={() => setDeliveryDetail(null)}
        title="Выгрузка в Kappa"
        footer={[
          <Button key="close" onClick={() => setDeliveryDetail(null)}>
            Закрыть
          </Button>,
          <Button
            key="retry"
            type="primary"
            loading={retrying}
            onClick={async () => {
              setRetrying(true);
              try {
                await retryKappaUpload(deliveryDetail.run_id);
                message.success('Повтор выполнен');
                setDeliveryDetail(null);
                fetchHistory();
              } catch (e) {
                message.error(
                  e?.response?.data?.detail || 'Не удалось повторить выгрузку',
                );
              } finally {
                setRetrying(false);
              }
            }}
          >
            Повторить сейчас
          </Button>,
        ]}
      >
        {deliveryDetail?.kappa_upload && (
          <>
            <p>
              {deliveryHint(deliveryDetail.kappa_upload)}
              {' '}
              {(deliveryDetail.kappa_upload.total ?? 0) > 0
                ? ` Сейчас в Kappa ${deliveryDetail.kappa_upload.delivered} из `
                  + `${deliveryDetail.kappa_upload.total}.`
                : ' Сколько сессий войдёт в выгрузку, станет известно после'
                  + ' первой попытки.'}
              {deliveryDetail.kappa_upload.next_attempt_at
                && deliveryDetail.kappa_upload.reason === 'network' && (
                <> Повтор:{' '}
                  {formatDateTime(deliveryDetail.kappa_upload.next_attempt_at)}.
                </>
              )}
            </p>
            {(deliveryDetail.kappa_upload.blocked || []).length > 0 && (
              <List
                size="small"
                header="Требуют внимания"
                dataSource={deliveryDetail.kappa_upload.blocked}
                renderItem={(b) => (
                  <List.Item
                    actions={b.reason === 'supersedes_kappa' ? [
                      <Popconfirm
                        key="replace"
                        title="Заменить версию в Kappa?"
                        description={(
                          <div style={{ maxWidth: 360 }}>
                            Файлы пациента будут перезаписаны результатами
                            новой обработки. Прежняя версия не сохранится.
                            {b.expert_masks > 0 && (
                              <div style={{ marginTop: 8 }}>
                                У пациента есть экспертные маски
                                {` (${b.expert_masks})`}. Они останутся, но
                                нарисованы по прежним данным.
                              </div>
                            )}
                          </div>
                        )}
                        okText="Заменить"
                        cancelText="Отмена"
                        onConfirm={() => handleReplace(b)}
                      >
                        <Button size="small" danger
                                loading={replacing === b.session}>
                          Заменить в Kappa
                        </Button>
                      </Popconfirm>,
                    ] : []}
                  >
                    <strong>{b.session}</strong>: {b.message || b.reason}
                  </List.Item>
                )}
              />
            )}
            {notProcessed(deliveryDetail.kappa_upload).length > 0 && (
              <List
                size="small"
                header="Не обработаны — в Kappa не загружались"
                dataSource={notProcessed(deliveryDetail.kappa_upload)}
                renderItem={(s) => (
                  <List.Item>
                    <strong>{s.session}</strong>: {s.message}
                  </List.Item>
                )}
                footer={onShowPipelineLosses && (
                  <Button
                    type="link"
                    style={{ padding: 0 }}
                    onClick={() => onShowPipelineLosses(deliveryDetail.run_id)}
                  >
                    На каком этапе и почему — «Потерянные пациенты»
                  </Button>
                )}
              />
            )}
          </>
        )}
      </Modal>
    </>
  );
};

export default PipelineHistory;