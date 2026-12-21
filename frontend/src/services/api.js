/**
 * API клиент для взаимодействия с backend
 */
import axios from 'axios';

// Базовый URL для API (прокси настроен в vite.config.js)
const API_BASE_URL = '/api';

// Создаём axios instance с настройками
const apiClient = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
});

/**
 * Запуск pipeline
 */
export const startPipeline = async (inputPath, outputPath, useDefaultOutput = false, lesionType = null) => {
  const kappaSessionId = localStorage.getItem('kappa_session_id');
  const response = await apiClient.post('/pipeline/start', {
    input_path: inputPath,
    output_path: outputPath,
    use_default_output: useDefaultOutput,
    kappa_session_id: kappaSessionId,
    lesion_type: lesionType,
  });
  return response.data;
};

/** Папки машины, на которой выполняется сервис. Пустой path — корни. */
export const listDirectories = async (path = '') => {
  const response = await apiClient.get('/fs/directories', { params: { path } });
  return response.data;
};

/**
 * Получить статус выполнения pipeline
 */
export const getPipelineStatus = async (runId) => {
  const response = await apiClient.get(`/pipeline/status/${runId}`);
  return response.data;
};

/**
 * Получить историю запусков
 */
export const getPipelineHistory = async (limit = 50, offset = 0) => {
  const response = await apiClient.get('/pipeline/history', {
    params: { limit, offset },
  });
  return response.data;
};

/**
 * Получить отчёт о качестве
 */
export const getQualityReport = async (runId) => {
  const response = await apiClient.get(`/quality-report/${runId}`);
  return response.data;
};

/**
 * Получить отчёты об объёмах опухоли
 */
export const getVolumeReports = async (runId) => {
  const response = await apiClient.get(`/volume-reports/${runId}`);
  return response.data;
};

export const getLobarReports = async (runId) => {
  const response = await apiClient.get(`/lobar-reports/${runId}`);
  return response.data;
};

export const getMgmtReports = async (runId) => {
  const response = await apiClient.get(`/mgmt-report/${runId}`);
  return { ...response.data, pending: response.status === 202 };
};

/**
 * Запустить исследовательский расчёт MGMT для одной сессии.
 * Готовый отчёт возвращается сразу, без повторного счёта.
 */
export const runMgmtReport = async (runId, patientId, sessionId) => {
  const response = await apiClient.post(`/mgmt-report/${runId}/${patientId}/${sessionId}`);
  return response.data;
};

/**
 * Локализация очагов МС по McDonald-зонам (periventricular/juxtacortical/infratentorial)
 */
export const getMcdonaldReports = async (runId) => {
  const response = await apiClient.get(`/mcdonald-reports/${runId}`);
  return response.data;
};

/**
 * Статистика очагов МС (количество, объёмы)
 */
export const getLesionStatsReports = async (runId) => {
  const response = await apiClient.get(`/lesion-stats/${runId}`);
  return response.data;
};

/**
 * Маппинг BIDS-идентификатора на реального пациента (sub-001 → P000915).
 * Только для клинического UI; в экспертном режиме Каппы не используется.
 */
export const getPatientMap = async (runId) => {
  const response = await apiClient.get(`/run/${runId}/patient-map`);
  return response.data;
};

/**
 * Лонгитюдная динамика пациента по типу поражения.
 *
 * runId (опционально) — даёт бэкенду датасет запуска, чтобы "sub-001"
 * резолвился внутри правильного аккаунта, а не по всей базе (см.
 * docs/superpowers/specs/2026-09-21-bids-numbering-per-dataset-design.md).
 */
export const getLongitudinalReport = async (patientId, lesionType = 'multiple_sclerosis', runId = null) => {
  const response = await apiClient.get(`/longitudinal/${patientId}`, {
    params: { lesion_type: lesionType, ...(runId ? { run_id: runId } : {}) },
  });
  return response.data;
};

/**
 * Детекция новых/растущих/разрешившихся очагов между сессиями (МС)
 */
export const getLongitudinalDiff = async (patientId, lesionType = 'multiple_sclerosis', runId = null) => {
  const response = await apiClient.get(`/longitudinal/${patientId}/diff`, {
    params: { lesion_type: lesionType, ...(runId ? { run_id: runId } : {}) },
  });
  return response.data;
};

/**
 * Сколько сессий вошло в каждый этап и сколько вышло полными (ПМИ, таблица 5).
 * Числа берутся из отчётов, которые этапы уже пишут, а не считаются заново.
 */
export const getStageStatistics = async (runId) => {
  const response = await apiClient.get(`/stage-statistics/${runId}`);
  return response.data;
};

/**
 * Проверка деперсонализации сформированного исследования (ПМИ, таблица 3).
 * Сканирует дерево заново по запросу; список атрибутов у сканера свой,
 * по DICOM PS3.15, а не из конфига анонимизации.
 */
export const getDeidentificationCheck = async (runId, { sample = false } = {}) => {
  const response = await apiClient.get(`/deidentification/${runId}`, {
    params: { sample, with_source: true },
  });
  return response.data;
};

/**
 * Входные файлы, отклонённые как некорректные (этап 01, ПМИ таблица 19).
 * 404 означает, что отчёта нет: этап ещё не завершён или прогон старше проверки.
 */
export const getValidationErrors = async (runId) => {
  const response = await apiClient.get(`/validation-errors/${runId}`);
  return response.data;
};

/**
 * Количественная оценка динамики объёма поражения между сессиями (ГБМ).
 * У глиобластомы очаг один, поэтому мерой изменения служит объём по
 * клиническим классам, а не сопоставление отдельных очагов, как у МС.
 */
// Сколько вкладок динамики показывать. Интерфейс обязан знать это ДО запроса
// траекторий: иначе выключение режима сравнения убирало бы только подпись,
// оставляя врачу две расходящиеся вкладки без объяснения.
export const getMsTrackingConfig = async () => {
  const response = await apiClient.get('/ms-tracking-config');
  return response.data;
};

// Сквозные траектории очагов РС: строка на очаг, а не на пару сессий.
// Второй метод динамики рядом с getLongitudinalDiff, который остаётся как был.
export const getLesionTracks = async (patientId, lesionType = 'multiple_sclerosis', runId = null) => {
  const response = await apiClient.get(`/longitudinal/${patientId}/tracks`, {
    params: { lesion_type: lesionType, ...(runId ? { run_id: runId } : {}) },
  });
  return response.data;
};

export const getLongitudinalVolumeDiff = async (patientId, lesionType = 'glioblastoma', runId = null) => {
  const response = await apiClient.get(`/longitudinal/${patientId}/volume-diff`, {
    params: { lesion_type: lesionType, ...(runId ? { run_id: runId } : {}) },
  });
  return response.data;
};

/**
 * Получить список доступных NIfTI файлов для визуализации
 */
export const getNIfTIFiles = async (runId) => {
  const response = await apiClient.get(`/nifti-files/${runId}`);
  return response.data;
};

/**
 * Получить URL для NIfTI файла
 * Эта функция просто возвращает URL, сам файл загружается niivue
 */
export const getNIfTIFileUrl = (url) => {
  // Преобразуем относительный URL в полный
  return `http://localhost:8000${url}`;
};

/**
 * Получить URL лобарного атласа
 */
export const getLobarAtlasUrl = (runId, style = 'outline', filename = null) => {
  const params = new URLSearchParams({ style, ...(filename ? { filename } : {}) });
  return getNIfTIFileUrl(`/api/lobar-atlas/${encodeURIComponent(runId)}?${params}`);
};

export const getLobarPalette = async () => {
  const response = await apiClient.get('/lobar-atlas/palette');
  return response.data;
};

export const getLesionByLobeUrl = (runId, subjectId, sessionId, maskFilename) => {
  const params = new URLSearchParams({
    subject_id: subjectId,
    session_id: sessionId,
    ...(maskFilename ? { mask_filename: maskFilename } : {}),
  });
  return getNIfTIFileUrl(`/api/lesion-by-lobe/${encodeURIComponent(runId)}?${params}`);
};

/**
 * Получить список типов поражений
 */
export const getLesionTypes = async () => {
  const kappaSessionId = localStorage.getItem('kappa_session_id');
  const response = await apiClient.get('/kappa/lesion-types', {
    params: { kappa_session_id: kappaSessionId },
  });
  return response.data;
};

/**
 * Активная модель сегментации и семантика её классов.
 * Нужна для подписей легенды: разные модели по-разному делят классы
 * (например, region-модель не отделяет некроз от неусиливающейся части).
 */
export const getActiveSegmentationModel = async (lesionType = 'glioblastoma') => {
  const response = await apiClient.get(
    `/segmentation/active-model?lesion_type=${encodeURIComponent(lesionType)}`
  );
  return response.data;
};

/**
 * Получить список сущностей датасета валидации
 */
export const getValidationEntities = async (datasetId) => {
  const sessionId = localStorage.getItem('kappa_session_id');
  const response = await apiClient.get(`/kappa/entities/${datasetId}`, {
    params: { session_id: sessionId },
  });
  return response.data;
};

/**
 * Получить URL файла из хранилища валидации (для NiiVue)
 */
export const getValidationFileUrl = (datasetId, fileId) => {
  const sessionId = localStorage.getItem('kappa_session_id');
  return `http://localhost:8000/api/kappa/file/${datasetId}/${fileId}?session_id=${sessionId}`;
};

/**
 * Отправить действие валидации (confirm/reject/revoke)
 */
export const validationAction = async (datasetId, entityId, action, comment = null) => {
  const sessionId = localStorage.getItem('kappa_session_id');
  const response = await apiClient.post('/validation/action', {
    entity_id: entityId,
    dataset_id: datasetId,
    session_id: sessionId,
    action,
    comment,
  });
  return response.data;
};

/**
 * Получить текущее состояние валидации сущности
 */
export const getEntityValidation = async (entityId) => {
  const sessionId = localStorage.getItem('kappa_session_id');
  const response = await apiClient.get(`/validation/entity/${entityId}`, {
    params: { session_id: sessionId },
  });
  return response.data;
};

/**
 * Получить сущности Каппы для запуска пайплайна
 */
export const getEntitiesForRun = async (runId) => {
  const response = await apiClient.get(`/validation/entities-for-run/${runId}`);
  return response.data;
};

/**
 * Проверить доступность Slicer Agent
 * Сначала пробуем напрямую (localhost:8001), потом через бэкенд-прокси
 */
export const checkSlicerAgent = async () => {
  // Попытка 1: напрямую к агенту (когда всё на одной машине)
  try {
    const direct = await fetch('http://localhost:8001/health', { mode: 'cors' });
    if (direct.ok) {
      const data = await direct.json();
      return { ...data, connection: 'direct' };
    }
  } catch {
    // Агент не доступен напрямую
  }

  // Попытка 2: через бэкенд-прокси (когда бэкенд в Docker)
  try {
    const response = await apiClient.get('/slicer/status');
    return { ...response.data, connection: 'proxy' };
  } catch {
    return { status: 'unavailable', slicer_found: false };
  }
};

/**
 * Открыть данные пациента в 3D Slicer с локального run (вкладка запуска)
 */
export const openInSlicer = async (runId, selectedMaskVersion = null, entityId = null) => {
  const sessionId = localStorage.getItem('kappa_session_id');
  let url = `/slicer/open/${runId}?session_id=${sessionId}`;
  if (selectedMaskVersion) {
    url += `&selected_mask_version=${selectedMaskVersion}`;
  }
  if (entityId) {
    url += `&entity_id=${encodeURIComponent(entityId)}`;
  }
  const response = await apiClient.post(url);
  return response.data;
};

/**
 * Открыть Slicer из файлов Kappa (вкладка валидации / отдельное развёртывание эксперта)
 */
export const openInSlicerFromKappa = async (entityId, datasetId, maskVersion = null) => {
  const sessionId = localStorage.getItem('kappa_session_id');
  let url = `/slicer/open-from-kappa/${encodeURIComponent(entityId)}?session_id=${sessionId}&dataset_id=${datasetId}`;
  if (maskVersion != null) {
    url += `&mask_version=${maskVersion}`;
  }
  const response = await apiClient.post(url);
  return response.data;
};

/**
 * Получить run_id по entity_id (для вкладки Валидации)
 */
export const getEntityRunInfo = async (entityId) => {
  const response = await apiClient.get(`/validation/entity-run-info/${entityId}`);
  return response.data;
};

/**
 * Список сессий текущего запуска, требующих внимания врача
 * scope='all' — все сессии прогона с присвоенными модальностями по
 * каждой серии (ПМИ, таблица 4); без scope — только требующие внимания.
 */
export const getIncompletePatients = async (runId, { scope } = {}) => {
  const response = await apiClient.get(`/incomplete-patients/${runId}`, {
    params: scope ? { scope } : undefined,
  });
  return response.data;
};

/**
 * Агрегированный отчёт о пациентах, потерянных на любом этапе пайплайна
 */
export const getPipelineLosses = async (runId) => {
  const response = await apiClient.get(`/pipeline-runs/${runId}/losses`);
  return response.data;
};

/**
 * Вручную назначить (или заменить) модальность для серии из excluded_series
 */
export const relabelSeries = async (runId, patientId, sessionId, originalPath, modality) => {
  const response = await apiClient.post(
    `/incomplete-patients/${runId}/${patientId}/${sessionId}/relabel`,
    { original_path: originalPath, modality }
  );
  return response.data;
};

/**
 * Сохранить итоговый набор модальностей сессии целиком.
 * assignments: { t1: '<original_path>', t2: '<original_path>', ... }
 */
export const saveAssignment = async (runId, patientId, sessionId, assignments) => {
  const response = await apiClient.put(
    `/incomplete-patients/${runId}/${patientId}/${sessionId}/assignment`,
    { assignments },
  );
  return response.data;
};

/**
 * Отбросить сессию — пометить как намеренно исключённую из очереди review
 */
export const discardSession = async (runId, patientId, sessionId) => {
  const response = await apiClient.post(
    `/incomplete-patients/${runId}/${patientId}/${sessionId}/discard`
  );
  return response.data;
};

/**
 * Объединить сессию-донора с основной (целевой) сессией пациента —
 * переносит серии донора в excluded_series основной как кандидатов
 */
export const mergeSessions = async (runId, patientId, primarySessionId, donorSessionId) => {
  const response = await apiClient.post(
    `/incomplete-patients/${runId}/${patientId}/merge`,
    { primary_session_id: primarySessionId, donor_session_id: donorSessionId }
  );
  return response.data;
};

/**
 * Перезапустить pipeline на тех же путях (skip_existing обработает только новое).
 *
 * Сессия Kappa обязательна для выгрузки: без неё бэкенд не создаёт загрузчик,
 * и прогон завершается, не попав в Kappa.
 */
export const requeuePipelineRun = async (runId) => {
  const response = await apiClient.post(`/pipeline-runs/${runId}/requeue`, {
    kappa_session_id: localStorage.getItem('kappa_session_id'),
    // Путь может быть занят идущим прогоном — тогда запуск надо поставить
    // в очередь, а не получить отказ. Возобновление остановленного прогона
    // ходит в этот же эндпоинт и такого не просит.
    queue_if_busy: true,
  });
  return response.data;
};

/**
 * Снять отложенный запуск с очереди.
 */
export const cancelQueuedRequeue = async (runId) => {
  const response = await apiClient.delete(`/pipeline-runs/${runId}/requeue`);
  return response.data;
};

/**
 * Возобновить остановленный запуск. Если настройки изменились с момента
 * остановки, бэкенд отвечает 409 со списком различий — их показывают
 * пользователю, и он выбирает, продолжать ли на сохранённых настройках.
 */
export const resumePipelineRun = async (runId, useSnapshot = false) => {
  const response = await apiClient.post(`/pipeline-runs/${runId}/requeue`, {
    use_snapshot: useSnapshot,
    kappa_session_id: localStorage.getItem('kappa_session_id'),
  });
  return response.data;
};

/**
 * Повторить выгрузку результатов запуска в Kappa вручную.
 */
export const retryKappaUpload = async (runId) => {
  const response = await apiClient.post(
    `/kappa/retry-upload/${runId}`,
    null,
    { params: { session_id: localStorage.getItem('kappa_session_id') } },
  );
  return response.data;
};

/**
 * Заменить содержимое сущности пациента в Kappa результатами переобработки.
 */
export const replaceKappaEntity = async (runId, patientId, sessionId) => {
  const response = await apiClient.post(
    `/kappa/replace-entity/${runId}/${patientId}/${sessionId}`,
    null,
    { params: { kappa_session_id: localStorage.getItem('kappa_session_id') } },
  );
  return response.data;
};

/**
 * Отвечает ли Kappa прямо сейчас.
 */
export const getKappaHealth = async () => {
  const response = await apiClient.get('/kappa/health');
  return response.data;
};

/**
 * Проверить сохранённую сессию Kappa.
 */
export const getKappaMe = async (sessionId) => {
  const response = await apiClient.get('/kappa/me', {
    params: { session_id: sessionId },
  });
  return response.data;
};

/**
 * Сколько запусков ещё не доехали до Kappa.
 */
export const getKappaDeliverySummary = async () => {
  const response = await apiClient.get('/kappa/delivery/summary');
  return response.data;
};

/**
 * Остановить выполняющийся запуск. Возвращает сводку: сколько пациентов
 * успели обработаться и на каком этапе прервались.
 */
export const stopPipelineRun = async (runId) => {
  const response = await apiClient.post(`/pipeline-runs/${runId}/stop`);
  return response.data;
};

/**
 * Удалить записи истории запусков.
 *
 * Список, а не один идентификатор, даже когда удаляется одна строка: так
 * «удалить выбранные» и «очистить историю» идут одной веткой, а очистка не
 * превращается в сотни запросов.
 *
 * Удаляется только запись — файлы результатов на диске остаются.
 *
 * Возвращает {deleted: [...], refused: [{run_id, reason}]}. Отказ по одной
 * строке не делает неуспешным весь вызов, поэтому разбирать надо ответ, а не
 * только код HTTP.
 */
export const deleteRuns = async (runIds) => {
  const response = await apiClient.post('/pipeline-runs/delete', {
    run_ids: runIds,
  });
  return response.data;
};

/**
 * Скачать zip-пакет для 3D Slicer
 */
export const getSlicerPackageUrl = (runId) => {
  const sessionId = localStorage.getItem('kappa_session_id');
  return `http://localhost:8000/api/validation/download-package/${runId}?session_id=${sessionId}`;
};

/**
 * Загрузить отредактированную маску эксперта
 */
export const uploadMask = (entityId, datasetId, runId, file) => {
  return new Promise((resolve, reject) => {
    const sessionId = localStorage.getItem('kappa_session_id');
    const formData = new FormData();
    formData.append('entity_id', entityId);
    formData.append('dataset_id', String(datasetId));
    formData.append('session_id', sessionId);
    formData.append('run_id', runId);
    formData.append('file', file, file.name);

    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/validation/upload-mask');
    xhr.timeout = 120000;

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText));
        } catch {
          resolve({ success: true, message: xhr.responseText });
        }
      } else {
        try {
          reject({ response: { data: JSON.parse(xhr.responseText) } });
        } catch {
          reject({ response: { data: { detail: `Ошибка ${xhr.status}` } } });
        }
      }
    };

    xhr.onerror = () => reject({ response: { data: { detail: 'Сетевая ошибка' } } });
    xhr.ontimeout = () => reject({ response: { data: { detail: 'Таймаут загрузки' } } });

    xhr.send(formData);
  });
};

/**
 * Получить историю версий масок
 */
export const getMaskVersions = async (entityId) => {
  const sessionId = localStorage.getItem('kappa_session_id');
  const response = await apiClient.get(`/validation/mask-versions/${entityId}`, {
    params: { session_id: sessionId },
  });
  return response.data;
};

/**
 * Синхронизировать версии масок с Каппой (удалить осиротевшие записи)
 */
export const syncMasks = async (entityId) => {
  const sessionId = localStorage.getItem('kappa_session_id');
  const response = await apiClient.post(`/validation/sync-masks/${entityId}`, null, {
    params: { session_id: sessionId },
  });
  return response.data;
};

/**
 * Получить URL файла маски конкретной версии (для NiiVue)
 */
export const getMaskFileUrl = (entityId, version) => {
  const sessionId = localStorage.getItem('kappa_session_id');
  return `http://localhost:8000/api/validation/mask-file/${entityId}/${version}?session_id=${sessionId}`;
};

export default {
  startPipeline,
  getPipelineStatus,
  getPipelineHistory,
  getQualityReport,
  getVolumeReports,
  getLobarReports,
  getMgmtReports,
  runMgmtReport,
  getMcdonaldReports,
  getLesionStatsReports,
  getLongitudinalReport,
  getLongitudinalDiff,
  getLesionTracks,
  getMsTrackingConfig,
  getNIfTIFiles,
  getNIfTIFileUrl,
  getLesionTypes,
  getActiveSegmentationModel,
  getValidationEntities,
  getValidationFileUrl,
  validationAction,
  getEntityValidation,
  getEntitiesForRun,
  checkSlicerAgent,
  openInSlicer,
  openInSlicerFromKappa,
  getEntityRunInfo,
  getIncompletePatients,
  getPipelineLosses,
  relabelSeries,
  saveAssignment,
  discardSession,
  mergeSessions,
  requeuePipelineRun,
  cancelQueuedRequeue,
  resumePipelineRun,
  retryKappaUpload,
  replaceKappaEntity,
  getKappaDeliverySummary,
  getKappaHealth,
  getKappaMe,
  stopPipelineRun,
  getSlicerPackageUrl,
  uploadMask,
  getMaskVersions,
  getMaskFileUrl,
  syncMasks,
};