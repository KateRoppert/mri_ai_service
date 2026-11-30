/**
 * Компонент для мониторинга выполнения pipeline
 */
import { useEffect, useRef, useState } from 'react';
import { Card, Progress, Space, Tag, Button, Divider, Alert, Modal, message } from 'antd';
import { 
  SyncOutlined, 
  CheckCircleOutlined, 
  CloseCircleOutlined,
  ReloadOutlined,
  StopOutlined,
} from '@ant-design/icons';
import StageProgress from './StageProgress';
import QualityReport from './QualityReport';
import ValidationErrorsAlert from './ValidationErrorsAlert';
import DeidentificationCheck from './DeidentificationCheck';
import IncompleteSetsAlert from './IncompleteSetsAlert';
import { getStageStatistics } from '../services/api';
import NIfTIViewer from './NIfTIViewer';
import ClinicalReport from './ClinicalReport';
import SeriesModalities from './SeriesModalities';
import wsService from '../services/websocket';
import { confirmAndResume } from '../utils/resumeRun';
import { getPipelineStatus, getEntitiesForRun, stopPipelineRun } from '../services/api';

const ProgressMonitor = ({ runId, onComplete, lesionType = 'glioblastoma', onRequeued, onSwitchToHistory, pendingLogin = null }) => {
  const [pipelineStatus, setPipelineStatus] = useState(null);
  const [stages, setStages] = useState({});
  const [overallProgress, setOverallProgress] = useState(0);
  const [currentStage, setCurrentStage] = useState(0);
  const [status, setStatus] = useState('running');
  const [error, setError] = useState(null);
  const [stopping, setStopping] = useState(false);
  const [resuming, setResuming] = useState(false);
  const [showQualityReport, setShowQualityReport] = useState(false);
  const [showVisualization, setShowVisualization] = useState(false);
  const [showClinicalReport, setShowClinicalReport] = useState(false);
  const [showIncompletePatients, setShowIncompletePatients] = useState(false);
  const [validationRef, setValidationRef] = useState(null);
  const [parentRunId, setParentRunId] = useState(null);
  const [kappaDeferred, setKappaDeferred] = useState(null);
  // Итоги этапов: сколько сессий вошло и сколько вышло полными. Числа
  // пишет валидатор внутри каждого этапа, в его *_incomplete_data.json,
  // поэтому обновляются они по мере завершения этапов.
  const [stageStats, setStageStats] = useState({});
  // WS callbacks close over a stale render; refs keep terminal-state guards correct.
  const statusRef = useRef('running');
  const terminalNotifiedRef = useRef(false);

  /**
   * Подключение к WebSocket при монтировании компонента
   */
  useEffect(() => {
    statusRef.current = 'running';
    terminalNotifiedRef.current = false;

    // Belt and braces alongside the key= in App.jsx: reset everything a
    // previous run left behind. A stale 'stopped' here hides the Stop
    // button, and stale stages show the old run's progress bars.
    setStatus('running');
    setStages({});
    setStageStats({});
    setOverallProgress(0);
    setCurrentStage(0);
    setError(null);
    setStopping(false);
    setResuming(false);
    setParentRunId(null);
    setKappaDeferred(null);

    // Сначала получаем текущий статус через REST API
    fetchInitialStatus();

    // Ждём 500мс перед подключением к WebSocket
    // (даём backend время запустить мониторинг)
    const connectTimeout = setTimeout(() => {
        wsService.connect(
        runId,
        handleWebSocketMessage,
        (error) => {
            // Не показываем ошибку если pipeline уже в терминальном статусе
            if (
              statusRef.current !== 'completed' &&
              statusRef.current !== 'failed' &&
              statusRef.current !== 'stopped'
            ) {
            handleWebSocketError(error);
            }
        }
        );
    }, 500);

    // Отключаемся при размонтировании
    return () => {
        clearTimeout(connectTimeout);
        wsService.disconnect();
    };
    }, [runId]);

  /**
   * Получить начальный статус через REST API
   */
  const fetchInitialStatus = async () => {
    try {
      const data = await getPipelineStatus(runId);
      updateStatus(data);
      setParentRunId(data.parent_run_id || null);
    } catch (error) {
      // Не показываем ошибку — WebSocket подхватит обновления
      console.warn('Начальный запрос статуса не удался, ожидаем WebSocket:', error);
    }
  };

  /**
   * Обработчик сообщений от WebSocket
   */
  const refreshStageStats = async () => {
    if (!runId) return;
    try {
      const data = await getStageStatistics(runId);
      const byNumber = {};
      (data.stages || []).forEach((s) => { byNumber[s.stage_number] = s; });
      setStageStats(byNumber);
    } catch {
      // Счётчик — дополнение к прогрессу, а не его условие: отчёта может
      // ещё не быть, и молчать здесь правильнее, чем мешать мониторингу.
    }
  };

  const handleWebSocketMessage = (data) => {
    if (data.type === 'progress_update' || data.type === 'status') {
      updateStatus(data);
      // Этап мог только что закончиться — тогда появился и его отчёт.
      refreshStageStats();
    } else if (data.type === 'kappa_upload_deferred') {
      const reason = data.detail?.reason;
      if (
        data.status === 'needs_attention'
        || reason === 'network'
        || reason === 'no_session'
      ) {
        setKappaDeferred(data);
      }
    } else if (data.type === 'kappa_upload_complete') {
      setKappaDeferred(null);
    }
  };

  /**
   * Обработчик ошибок WebSocket
   */
  const handleWebSocketError = (error) => {
    console.error('WebSocket ошибка:', error);
    setError('Потеряно соединение с сервером');
  };

  /**
   * Открыть 3D визуализацию
   */
  const handleShowVisualization = async () => {
    try {
      const result = await getEntitiesForRun(runId);
      if (result.entities && result.entities.length > 0) {
        const e = result.entities[0];
        // Keep all_entities so the viewer can correct the entity when the
        // user switches patients/sessions in a multi-patient run.
        setValidationRef({
          entity_id: e.entity_id,
          dataset_id: e.dataset_id,
          all_entities: result.entities,
        });
      }
    } catch (err) {
      console.error('Ошибка загрузки entity для валидации:', err);
    }
    setShowVisualization(true);
  };

  /**
   * Закрыть 3D визуализацию
   */
  const handleCloseVisualization = () => {
    setShowVisualization(false);
  };

  const handleShowClinicalReport = () => setShowClinicalReport(true);
  const handleCloseClinicalReport = () => setShowClinicalReport(false);

  const handleShowIncompletePatients = () => {
    setShowIncompletePatients(true);
  };

  /**
   * Обновить состояние на основе данных от backend
   */
  const updateStatus = (data) => {
    const incoming = data.status;

    // Stale progress ticks must not revive a deliberate stop.
    if (
      statusRef.current === 'stopped' &&
      (incoming === 'running' || incoming === 'pending')
    ) {
      return;
    }

    if (incoming != null) {
      statusRef.current = incoming;
      setStatus(incoming);
    }

    // WS type:status may omit progress fields — keep last known values.
    if (data.overall_progress != null) {
      setOverallProgress(data.overall_progress);
    }
    if (data.current_stage != null) {
      setCurrentStage(data.current_stage);
    } else if (data.stopped_at_stage != null) {
      setCurrentStage(data.stopped_at_stage);
    }

    if (data.stages) {
      setStages(data.stages);
    }

    // A stop arrives as a bare status change: the last progress tick still
    // described the interrupted stage as "running", and nothing else will
    // correct it. Left alone the UI keeps a spinner and a half-filled bar
    // on a stage that is no longer executing.
    if (incoming === 'stopped') {
      setStages((prev) => {
        const corrected = {};
        for (const [key, stage] of Object.entries(prev || {})) {
          // Only the stage that was actually executing is "interrupted";
          // stages that never started stay "pending", which reads honestly.
          corrected[key] =
            stage && stage.status === 'running'
              ? { ...stage, status: 'stopped' }
              : stage;
        }
        return corrected;
      });
    }

    // Terminal statuses unlock «Новая обработка» via App.onComplete.
    if (
      incoming === 'completed' ||
      incoming === 'failed' ||
      incoming === 'stopped'
    ) {
      if (onComplete && !terminalNotifiedRef.current) {
        terminalNotifiedRef.current = true;
        onComplete({
          ...data,
          run_id: data.run_id || runId,
          status: incoming,
        });
      }
    }
  };

  /**
   * Открыть модальное окно с отчётом о качестве
   */
  const handleShowQualityReport = () => {
    setShowQualityReport(true);
  };

  /**
   * Закрыть модальное окно с отчётом
   */
  const handleCloseQualityReport = () => {
    setShowQualityReport(false);
  };

  /**
   * Остановить выполняющийся запуск (с подтверждением)
   */
  const handleStop = () => {
    Modal.confirm({
      title: 'Остановить обработку?',
      // The action is irreversible and may land an hour into a run, so the
      // dialog states what survives and what is lost rather than asking a
      // bare yes/no.
      content: (
        <div>
          <p>Уже обработанные пациенты сохранятся, их результаты останутся доступны.</p>
          <p>Текущий этап будет прерван — эти пациенты обработаются заново при возобновлении.</p>
        </div>
      ),
      okText: 'Остановить',
      okButtonProps: { danger: true },
      cancelText: 'Отмена',
      onOk: async () => {
        setStopping(true);
        try {
          const result = await stopPipelineRun(runId);
          message.success(
            `Обработка остановлена на этапе ${result.stopped_at_stage ?? '—'}`
          );
          updateStatus({
            ...result,
            run_id: result.run_id || runId,
            status: 'stopped',
          });
        } catch (error) {
          message.error(
            error.response?.data?.detail || 'Не удалось остановить обработку'
          );
        } finally {
          setStopping(false);
        }
      },
    });
  };

  /**
   * Возобновить остановленный запуск прямо отсюда — ходить за этим в
   * историю запусков неудобно, раз остановка была сделана на этом экране.
   */
  const handleResume = async () => {
    setResuming(true);
    try {
      await confirmAndResume(runId, {
        onResumed: (result) => {
          // Resume starts a NEW run; the app switches this view to it.
          onRequeued?.(result);
        },
      });
    } finally {
      setResuming(false);
    }
  };

  /**
   * Определяем общий статус
   */
  const getOverallStatus = () => {
    switch (status) {
      case 'completed':
        return {
          color: 'success',
          icon: <CheckCircleOutlined />,
          text: 'Обработка завершена',
        };
      case 'failed':
        return {
          color: 'error',
          icon: <CloseCircleOutlined />,
          text: 'Ошибка выполнения',
        };
      case 'stopped':
        return {
          color: 'default',
          icon: <StopOutlined />,
          text: 'Обработка остановлена',
        };
      case 'running':
      case 'pending':
        return {
          color: 'processing',
          icon: <SyncOutlined spin />,
          text: 'Выполняется обработка',
        };
      default:
        return {
          color: 'processing',
          icon: <SyncOutlined spin />,
          text: 'Выполняется обработка',
        };
    }
  };

  const overallStatus = getOverallStatus();

  // Сигнал к перезапросу плашек: отчёты этапа 01 появляются в момент его
  // завершения. Привязка к статусу, а не к каждому обновлению прогресса,
  // чтобы не слать по два запроса на каждый тик.
  const stageOneSignal = `${stages[1]?.status || ''}:${stageStats[1]?.complete_sessions ?? ''}`;

  return (
    <Card
      title={
        <Space>
          {overallStatus.icon}
          <span>{overallStatus.text}</span>
        </Space>
      }
      extra={
        <Tag color={overallStatus.color}>
          ID: {runId.substring(0, 8)}...
        </Tag>
      }
    >
      {/* Отклонённые входные файлы: плашки нет, если отклонять было нечего. */}
      <ValidationErrorsAlert runId={runId} reloadKey={stageOneSignal} />

      {/* Недостаточность модальностей (ПМИ, таблица 7). Плашки нет, если
          неполных наборов не было. */}
      <IncompleteSetsAlert
        runId={runId}
        reloadKey={stageOneSignal}
        stageOneStats={stageStats[1]}
        onOpenDetails={handleShowIncompletePatients}
      />

      {/* Проверка деперсонализации — по нажатию, см. DeidentificationCheck. */}
      <div style={{ marginBottom: 16 }}>
        <DeidentificationCheck runId={runId} />
      </div>

      {parentRunId && (
        <Alert
          type="info"
          showIcon
          message={`Это повторный запуск после ручной правки (исходный запуск: ${parentRunId.substring(0, 8)}...)`}
          action={
            <Button size="small" onClick={onSwitchToHistory}>
              Перейти к истории
            </Button>
          }
          style={{ marginBottom: 16 }}
        />
      )}

      {kappaDeferred && (
        <Alert
          type={kappaDeferred.status === 'needs_attention' ? 'error' : 'warning'}
          showIcon
          style={{ marginBottom: 16 }}
          message={
            kappaDeferred.status === 'needs_attention'
              ? 'Выгрузка в Kappa требует внимания'
              : 'Результаты пока не ушли в Kappa'
          }
          description={
            kappaDeferred.status === 'needs_attention'
              ? 'Автоматический повтор не поможет — подробности в колонке Kappa в истории запусков.'
              : kappaDeferred.detail?.reason === 'no_session'
                // Вход может быть не «просрочен», а ещё не выполнен: оператор
                // ввёл данные при недоступной Kappa, и вход стоит в очереди.
                // Советовать «войдите заново» в этом случае — сбивать с толку.
                ? (pendingLogin
                  ? `Войдём в Kappa под «${pendingLogin}» автоматически — результаты уйдут следом.`
                  : 'Нет входа в Kappa. Данные уйдут, как только вы войдёте.')
                : (
                  (kappaDeferred.detail?.delivered != null
                    && kappaDeferred.detail?.total)
                    ? `${kappaDeferred.detail.delivered} из ${kappaDeferred.detail.total} уже в Kappa. Остальные уйдут сами, когда сервис снова ответит.`
                    : 'Сервис недоступен. Досылка выполняется автоматически, данные не потеряны.'
                )
          }
        />
      )}

      {/* Общий прогресс */}
      <div style={{ marginBottom: 24 }}>
        <div style={{ marginBottom: 8, display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <strong>Общий прогресс:</strong>
          {(status === 'running' || status === 'pending') && (
            <Button danger onClick={handleStop} loading={stopping}>
              Остановить
            </Button>
          )}
        </div>
        <Progress
          percent={Math.round(overallProgress)}
          status={
            status === 'completed' ? 'success' :
            status === 'failed' ? 'exception' :
            status === 'stopped' ? 'normal' :
            'active'
          }
          strokeColor={status === 'stopped' ? '#faad14' : undefined}
          size={['default', 12]}
        />
      </div>

      {/* Что произошло и что делать дальше — иначе остановленный запуск
          выглядит просто как застывший прогресс. */}
      {status === 'stopped' && (
        <Alert
          type="warning"
          showIcon
          icon={<StopOutlined />}
          message="Обработка остановлена"
          description={
            <>
              <div>
                Результаты пациентов, обработанных до остановки, сохранены и
                доступны в истории запусков.
              </div>
              <div style={{ marginTop: 4 }}>
                Запуск можно возобновить с этого места — уже обработанные
                пациенты повторно считаться не будут. Те, чья обработка
                прервалась на середине, будут посчитаны заново.
              </div>
            </>
          }
          action={
            <Space direction="vertical" size={8}>
              <Button
                type="primary"
                size="small"
                onClick={handleResume}
                loading={resuming}
              >
                Возобновить
              </Button>
              {onSwitchToHistory && (
                <Button size="small" onClick={onSwitchToHistory}>
                  К истории запусков
                </Button>
              )}
            </Space>
          }
          style={{ marginBottom: 16 }}
        />
      )}

      {/* Ошибка (если есть) */}
      {error && (
        <Alert
          title="Ошибка"
          description={error}
          type="error"
          showIcon
          closable
          style={{ marginBottom: 16 }}
        />
      )}

      <Divider>Этапы обработки</Divider>

      {/* Список этапов */}
      {Object.keys(stages).length > 0 ? (
        Object.values(stages).map((stageData, index) => (
            <StageProgress
            key={stageData.stage_number}
            displayNumber={index + 1}
            stageNumber={stageData.stage_number}
            stageName={
              lesionType === 'tuberculosis' && stageData.stage_number === 5
                ? 'Классификация'
                : stageData.stage_name
            }
            status={stageData.status}
            progress={Math.round(stageData.progress)}
            onShowQualityReport={stageData.stage_number === 3 ? handleShowQualityReport : null}
            onShowVisualization={
              stageData.stage_number === 6
              || (lesionType === 'tuberculosis' && stageData.stage_number === 5)
                ? handleShowVisualization
                : null
            }
            onShowClinicalReport={
              lesionType !== 'tuberculosis'
              && (stageData.stage_number === 6 || stageData.stage_number === 7)
                ? handleShowClinicalReport
                : null
            }
            onShowIncompletePatients={stageData.stage_number === 1 ? handleShowIncompletePatients : null}
            stats={stageStats[stageData.stage_number]}
            />
        ))
        ) : (
        <p style={{ textAlign: 'center', color: '#999' }}>
            Ожидание запуска этапов...
        </p>
        )}

      {/* Кнопка обновления (если соединение потеряно) */}
      {error && (
        <Button
          icon={<ReloadOutlined />}
          onClick={fetchInitialStatus}
          block
          style={{ marginTop: 16 }}
        >
          Обновить статус
        </Button>
      )}
      
      {/* Модальное окно отчёта о качестве */}
      <QualityReport
        runId={runId}
        visible={showQualityReport}
        onClose={handleCloseQualityReport}
      />
      {/* Модальное окно 3D визуализации.
          Монтируется только пока открыто — как в истории (App.jsx). Кнопка
          появляется до этапа 08 и до загрузки в Kappa, которая пишет реестр
          пациентов для динамики; смонтированный навсегда отчёт загрузил бы
          данные один раз и так и остался бы без динамики между сессиями. */}
      {showVisualization && (
        <NIfTIViewer
          runId={runId}
          visible={showVisualization}
          onClose={handleCloseVisualization}
          validationRef={validationRef}
          lesionType={lesionType}
          onValidationRefChange={(ref) => setValidationRef((prev) => ({ ...prev, ...ref }))}
        />
      )}
      {showClinicalReport && (
        <ClinicalReport
          runId={runId}
          visible={showClinicalReport}
          onClose={handleCloseClinicalReport}
          lesionType={lesionType}
        />
      )}
      <SeriesModalities
        runId={runId}
        visible={showIncompletePatients}
        onClose={() => setShowIncompletePatients(false)}
        canRequeue={status === 'completed' || status === 'failed'}
        onRequeued={onRequeued}
      />
    </Card>
  );
};

export default ProgressMonitor;