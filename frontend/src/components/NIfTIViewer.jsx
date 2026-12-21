/**
 * Компонент для 3D визуализации NIfTI файлов с niivue
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import { Modal, Select, Spin, Alert, Space, Button, Slider, Divider, Tag, Popover, Radio, Checkbox, Tooltip, message } from 'antd';
import { 
  EyeOutlined, 
  EyeInvisibleOutlined,
  RotateLeftOutlined,
  RotateRightOutlined,
  QuestionCircleOutlined,
  EnvironmentOutlined 
} from '@ant-design/icons';
import { Niivue, NVImage } from '@niivue/niivue';
import {
  affectedLobeIndices, canFilterByAffected, lobeColormap, seedLobeSelection,
  toggleLobe,
} from '../utils/lobeOverlay';
import { getNIfTIFiles, getNIfTIFileUrl, getLobarAtlasUrl, getLobarPalette, getLesionByLobeUrl, getEntityRunInfo, getActiveSegmentationModel, getPipelineStatus } from '../services/api';
import { replaceViewerVolumes } from '../services/viewerVolumes';
import ValidationActions from './ValidationActions';
import ClinicalReportContent from './ClinicalReportContent';
import MgmtStatus from './MgmtStatus';
import useMgmtStatus from '../hooks/useMgmtStatus';
import TbVerdict from './TbVerdict';

/**
 * Создаём кастомную цветовую карту для multi-class сегментации
 * Label 0: прозрачный (фон)
 * Label 1: зелёный (NCR - некротическое ядро)
 * Label 2: жёлтый (ED - отёк)
 * Label 3: жёлтый (NET - неусиливающаяся опухоль)
 * Label 4: красный (ET - усиливающаяся опухоль)
 */
const createSegmentationColormap = () => {
  // Создаём массивы RGBA для каждого label (0-4)
  const colors = {
    R: [0,   0,   255, 255, 255],    // 0: черный, 1: зеленый, 2: желтый, 3: желтый, 4: красный
    G: [0,   255, 255, 255, 0],      // 0: черный, 1: зеленый, 2: желтый, 3: желтый, 4: красный
    B: [0,   0,   0,   0,   0],      // 0: черный, 1: зеленый, 2: желтый, 3: желтый, 4: красный
    A: [0,   255, 255, 255, 255],    // 0: прозрачный, остальные непрозрачные
  };

  return colors;
};

// Binary colormap for MS: 0=transparent background, 1=red lesion.
// Red, not green: MS lesions are a few voxels across and green on grey MRI
// was hard to spot. GBM keeps its own palette (createSegmentationColormap).
const createMsColormap = () => ({
  R: [0, 255],
  G: [0, 0],
  B: [0, 0],
  A: [0, 255],
});

function colorLobes(volume, palette, options) {
  // Discrete LUT: even when a lobe is absent, its index keeps its own colour.
  volume.setColormapLabel(lobeColormap(palette, options));
}

function presentLobes(volume, palette) {
  const present = new Set();
  for (const value of volume.img) {
    if (value) present.add(value);
  }
  return palette.filter(({ index }) => present.has(index));
}

async function loadLobarVolume({ url, ...options }) {
  const response = await fetch(url);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === 'string' ? body.detail : `HTTP ${response.status}`);
  }
  return NVImage.loadFromUrl({ ...options, url: await response.arrayBuffer() });
}

/**
 * Группа элементов панели с подписью: чем они управляют.
 *
 * Без подписи «Скрыть» и «Сброс» не отвечают на вопрос «что именно».
 * `hint` объясняет, почему группа выключена, — иначе мёртвая кнопка молчит.
 */
function ToolGroup({ title, hint = '', children }) {
  return (
    <Space orientation="vertical" size={4}>
      <Tooltip title={hint}>
        <span style={{ fontSize: 12, color: '#999', cursor: hint ? 'help' : 'default' }}>
          {title}
        </span>
      </Tooltip>
      <Space wrap size={8} align="center">{children}</Space>
    </Space>
  );
}

function LobeLegend({ entries, selected = new Set(), onToggle = null }) {
  // Свотчи НАСЫЩЕННЫЕ, хотя на снимке заливка бледная: именно они несут
  // опознание доли, потому что бледные оттенки между собой неразличимы.
  // Бледная заливка — тот же оттенок, так что связь читается.
  return (
    <Space wrap size={[12, 4]} style={{ fontSize: 13 }} aria-label="Легенда долей">
      {entries.map(({ index, name_ru, color }) => {
        const active = selected.has(index);
        return (
          <Space
            key={index}
            size={5}
            role={onToggle ? 'checkbox' : undefined}
            aria-checked={onToggle ? active : undefined}
            tabIndex={onToggle ? 0 : undefined}
            onClick={onToggle ? () => onToggle(index) : undefined}
            onKeyDown={onToggle
              ? (e) => { if (e.key === 'Enter' || e.key === ' ') onToggle(index); }
              : undefined}
            style={{
              cursor: onToggle ? 'pointer' : 'default',
              // Легенда показывает ровно то, что нарисовано: погасшая доля
              // на снимке отсутствует. Выбор теперь всегда осмыслен — его
              // засевает флажок «только затронутые», — поэтому и погасить
              // можно без оговорок.
              opacity: active ? 1 : 0.45,
            }}
          >
            <span aria-hidden style={{ width: 12, height: 12, display: 'block',
              backgroundColor: color, border: active ? '2px solid #333' : '1px solid rgba(0,0,0,0.1)',
              borderRadius: 2 }} />
            <span style={{ fontWeight: active ? 600 : 400 }}>{name_ru}</span>
          </Space>
        );
      })}
    </Space>
  );
}

function lobeAtPointer(nv, volume, event) {
  const canvas = event.currentTarget;
  const rect = canvas.getBoundingClientRect();
  const frac = nv.canvasPos2frac([
    (event.clientX - rect.left) * canvas.width / rect.width,
    (event.clientY - rect.top) * canvas.height / rect.height,
  ]);
  if (!frac.every((v) => v >= 0 && v <= 1)) return 0;
  const voxel = volume.mm2vox(nv.frac2mm(frac, 0, true));
  if (!voxel.every((v, axis) => v >= 0 && v < volume.dimsRAS[axis + 1])) return 0;
  return volume.getValue(...voxel);
}

// Default niivue render scale — 3D volume tile kept in proportion with slices.
const DEFAULT_VIEW_SCALE = 1.5;

// Canonical modality order for display/sorting (not alphabetical).
const MODALITY_ORDER = { T1: 0, T1C: 1, T2: 2, T2FL: 3 };

// Special mask label, not a lobe and not part of the server's lobe palette.
const OUTSIDE_ATLAS = { index: 7, key: 'outside', name_ru: 'Вне зон атласа', color: '#b5b5b5' };

// Sort files by patient, then session (chronological — ses-001 is earliest),
// then canonical modality order. Used so viewers and reports are consistent.
const sortNiftiFiles = (arr) =>
  [...arr].sort((a, b) => {
    const p = (a.patient_id || '').localeCompare(b.patient_id || '');
    if (p !== 0) return p;
    const s = (a.session_id || '').localeCompare(b.session_id || '');
    if (s !== 0) return s;
    return (MODALITY_ORDER[a.modality] ?? 99) - (MODALITY_ORDER[b.modality] ?? 99);
  });

// Build a full, unambiguous label: patient / session / modality.
// Skips empty parts so validation (session folded into patient_id) stays clean.
const fileLabel = (f) =>
  [f.patient_id, f.session_id, f.modality].filter(Boolean).join(' / ');

function verdictsForFile(classification, file) {
  if (!classification) return null;
  const items = Array.isArray(classification) ? classification : [classification];
  if (!file?.filename) return items;
  const matched = items.filter((item) =>
    String(item.source_file || '').endsWith(file.filename));
  return matched.length ? matched : items;
}

const NIfTIViewer = ({ runId, visible, onClose, customFiles = null, validationRef = null, lesionType = 'glioblastoma', kappaReport = null, onValidationRefChange = null }) => {
  const isClassification = lesionType === 'tuberculosis';
  const canvasRef = useRef(null);
  const nvRef = useRef(null);
  const sceneRequestRef = useRef(0);
  const lobarLayerRef = useRef(null);
  const lobarRequestRef = useRef(0);
  // Ref to the currently selected file — niivue callbacks close over the init
  // render, so they must read the latest value via a ref rather than state.
  const selectedFileRef = useRef(null);
  // True only while the displayed mask is the per-lesion LABELED mask (MS, atlas
  // space). Hover lookup is valid only then — the native/binary mask has no labels.
  const labeledMaskActiveRef = useRef(false);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [files, setFiles] = useState([]);
  const [selectedFile, setSelectedFile] = useState(null);
  const [maskOpacity, setMaskOpacity] = useState(0.5);
  const [showMask, setShowMask] = useState(true);
  const [lobarLayer, setLobarLayer] = useState(null);
  const [lobarBusy, setLobarBusy] = useState(false);
  const [atlasOpacity, setAtlasOpacity] = useState(0.6);
  const [hoverLobeIndex, setHoverLobeIndex] = useState(0);
  // Меньше одновременных категорий — единственное, что реально помогает
  // читаемости, поэтому незатронутые доли по умолчанию не рисуются.
  const [onlyAffectedLobes, setOnlyAffectedLobes] = useState(true);
  // Доли, выбранные кликом в легенде. Пусто — показываются все (с учётом
  // флажка «только затронутые»).
  const [selectedLobes, setSelectedLobes] = useState(() => new Set());
  const [viewMode, setViewMode] = useState('atlas'); // 'atlas' or 'native'
  const [entityRun, setEntityRun] = useState(null);
  const [activeMaskLabel, setActiveMaskLabel] = useState(null); // для отображения выбранной версии
  // Tooltip: per-lesion volume shown when cursor hovers a labeled voxel (MS only)
  const [hoverVolume, setHoverVolume] = useState(null); // { cm3: number } | null
  // Class semantics of the segmentation model currently loaded in the service.
  // Labels are canonical, but what a label *contains* is model-specific — the
  // region model merges necrosis with non-enhancing tumour into label 1.
  const [modelClasses, setModelClasses] = useState(null);
  const [classification, setClassification] = useState(null);
  const entityId = validationRef?.entity_id;
  const resolvedRunId = runId || (entityRun?.entityId === entityId ? entityRun?.runId : null);
  const atlasRunId = resolvedRunId;
  const canShowLobes = Boolean(atlasRunId && selectedFile && viewMode === 'atlas' && !isClassification);
  // MGMT — только для глиобластомы и только по локальному прогону: на отчёте
  // из Каппы входов (снимки этапа 05, маска этапа 06) нет, и сноска внизу
  // отчёта там не появилась бы, то есть звёздочке не к чему было бы вести.
  //
  // Состояние живёт здесь, а не в двух кнопках по отдельности: кнопка в
  // панели и кнопка в блоке сессии обязаны показывать одно и то же.
  const mgmtStatus = useMgmtStatus(
    !isClassification && lesionType === 'glioblastoma' && !kappaReport ? resolvedRunId : null,
  );
  const mgmtSession = mgmtStatus.enabled && selectedFile?.patient_id && selectedFile?.session_id
    ? { patient: selectedFile.patient_id, session: selectedFile.session_id }
    : null;
  // Правленая версия маски: отчёт считается по канонической маске этапа 06,
  // то есть ответ относился бы не к тому, что сейчас на экране.
  const mgmtDisabledReason = activeMaskLabel ? 'Доступно для исходной маски сессии' : null;
  const showAtlas = lobarLayer?.kind === 'outline';
  const lesionByLobe = lobarLayer?.kind === 'lesion';
  const hoveredLobe = lobarLayer?.entries.find(({ index }) => index === hoverLobeIndex);
  const localLobe = selectedFile?.lobar_report?.lobes?.[hoveredLobe?.key];
  const kappaLobarReport = kappaReport?.lobar_report;
  const kappaLobe = kappaLobarReport?.lobes?.[hoveredLobe?.key];
  const matchingLocalLobe = lobarLayer?.matchingReport?.lobes?.[hoveredLobe?.key];
  const kappaGridVerified = kappaLobarReport?.atlas_grid_checked === true
    || (matchingLocalLobe && kappaLobe?.cm3 === matchingLocalLobe.total_volume_cm3
      && kappaLobe?.percent === matchingLocalLobe.percent_of_lesion);
  const hoverLobeVolume = kappaReport ? (kappaGridVerified ? kappaLobe?.cm3 : null) : localLobe?.total_volume_cm3;
  const hoverLobePercent = kappaReport ? (kappaGridVerified ? kappaLobe?.percent : null) : localLobe?.percent_of_lesion;
  const reportIsTumorCore = (kappaReport ? kappaLobarReport : selectedFile?.lobar_report)
    ?.lesion_basis === 'tumor_core';
  const invalidateViewerRequests = useCallback(() => {
    sceneRequestRef.current++;
    lobarRequestRef.current++;
  }, []);

  // Ask the service what its active model's classes mean, so the legend
  // describes the model that actually produced the mask on screen.
  useEffect(() => {
    if (!visible || lesionType === 'multiple_sclerosis' || isClassification) return;
    getActiveSegmentationModel(lesionType)
      .then((info) => setModelClasses(info?.active_model || null))
      .catch(() => setModelClasses(null)); // legend falls back to defaults
  }, [visible, lesionType, isClassification]);

  useEffect(() => {
    if (!visible || !isClassification || !runId) return;
    getPipelineStatus(runId)
      .then((data) => setClassification(data.classification || null))
      .catch(() => setClassification(null));
  }, [visible, isClassification, runId]);

  /**
   * Резолвим runId: если передан напрямую — используем,
   * иначе запрашиваем по entity_id из patient_registry
   */
  useEffect(() => {
    if (runId || !visible || !entityId) return undefined;
    let cancelled = false;
    getEntityRunInfo(entityId)
      .then((info) => {
        if (!cancelled) setEntityRun({ entityId, runId: info.run_id || null });
      })
      .catch((err) => {
        console.warn('Не удалось получить run_id по entity_id:', err);
        if (!cancelled) setEntityRun({ entityId, runId: null });
      });
    return () => { cancelled = true; };
  }, [runId, visible, entityId]);


  /**
   * Загружаем список файлов при открытии модального окна
   */
  useEffect(() => {
    if (visible && (runId || customFiles)) {
      fetchFiles();
    }
    return invalidateViewerRequests;
  }, [visible, runId, customFiles, invalidateViewerRequests]);

  // The canvas mounts only after the file list arrives (~150 ms), so NiiVue is
  // created from the canvas ref rather than a one-shot timer. Idempotent per canvas.
  const ensureNiivue = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (nvRef.current && nvRef.current.canvas === canvas) return;
    try {
      console.log('Инициализация Niivue...');

      // Создаём экземпляр Niivue
      const nv = new Niivue({
        backColor: [0, 0, 0, 1],
        show3Dcrosshair: true,
        crosshairWidth: 1,
        logging: false,  // ← Убрать warnings
      });
      
      nvRef.current = nv;

      // Per-lesion hover tooltip: read the labeled voxel under the cursor
      // and look up its volume in the per-session map.
      nv.onLocationChange = (location) => {
        const file = selectedFileRef.current;
        const byLabel = file?.lesion_volumes_by_label;
        // Only valid when the labeled mask is the one on screen.
        if (!labeledMaskActiveRef.current || !byLabel) {
          setHoverVolume(null);
          return;
        }
        // Read the MASK volume's value by name (robust to an atlas overlay
        // being added as a third volume, which would shift "last").
        const values = location?.values || [];
        const maskVal = values.find((v) => v.name === file.mask_filename);
        const labelVal = maskVal ? Math.round(maskVal.value) : 0;
        if (labelVal > 0 && byLabel[String(labelVal)] != null) {
          setHoverVolume({ cm3: byLabel[String(labelVal)] });
        } else {
          setHoverVolume(null);
        }
      };

      nv.attachToCanvas(canvas);

      console.log('Niivue инициализирован успешно');
    } catch (err) {
      console.error('Ошибка инициализации Niivue:', err);
      setError(`Ошибка инициализации 3D визуализации: ${err.message}`);
    }
  }, []);

  const setCanvas = useCallback((node) => {
    canvasRef.current = node;
    ensureNiivue();
  }, [ensureNiivue]);

  // ValidationActions destroys NiiVue on close while the canvas stays mounted.
  useEffect(() => {
    if (visible) ensureNiivue();
  }, [visible, ensureNiivue]);

  /**
   * Загружаем список доступных файлов
   */
  const fetchFiles = async () => {
    const request = ++sceneRequestRef.current;
    lobarRequestRef.current++;
    lobarLayerRef.current = null;
    labeledMaskActiveRef.current = false;
    setLobarLayer(null);
    setLobarBusy(false);
    setHoverLobeIndex(0);
    setHoverVolume(null);
    setActiveMaskLabel(null);
    setSelectedFile(null);
    selectedFileRef.current = null;
    setFiles([]);
    setLoading(true);
    setError(null);
    
    try {
      // Если customFiles переданы, используем их вместо fetch
      let filesData;
      if (customFiles && customFiles.length > 0) {
        filesData = customFiles;
      } else {
        const data = await getNIfTIFiles(runId);
        filesData = data.files || [];
      }
      if (request !== sceneRequestRef.current) return;
      filesData = sortNiftiFiles(filesData);
      setFiles(filesData);
      if (!filesData.length) return;
      
      // Ждём пока Niivue инициализируется
      const maxAttempts = 10;
      let attempts = 0;
      
      while ((!canvasRef.current || nvRef.current?.canvas !== canvasRef.current) &&
          attempts < maxAttempts && request === sceneRequestRef.current) {
        await new Promise(resolve => setTimeout(resolve, 100));
        attempts++;
      }
      
      if (request !== sceneRequestRef.current) return;
      if (!canvasRef.current || nvRef.current?.canvas !== canvasRef.current) {
        setError('Не удалось инициализировать 3D визуализацию');
        return;
      }
      
      // Автоматически загружаем первый файл
      await loadNIfTI(filesData[0], 'atlas', request);
    } catch (err) {
      if (request === sceneRequestRef.current) {
        console.error('Ошибка загрузки списка файлов:', err);
        setError('Не удалось загрузить список файлов для визуализации');
      }
    } finally {
      if (request === sceneRequestRef.current) setLoading(false);
    }
  };

  /**
   * Загружаем NIfTI файлы в niivue
   */
  const loadNIfTI = async (file, mode = viewMode, request = ++sceneRequestRef.current) => {
    const nv = nvRef.current;
    lobarRequestRef.current++;
    setLobarBusy(false);
    if (!nv) {
      setError('Niivue не инициализирован');
      return false;
    }

    const isCurrent = () => request === sceneRequestRef.current && nv === nvRef.current;
    setLoading(true);
    setError(null);

    try {
      const absoluteUrl = (url) => url.startsWith('http') ? url : getNIfTIFileUrl(url);
      const isMS = lesionType === 'multiple_sclerosis';
      const useNative = mode === 'native' && file.native_image_url && file.native_mask_url;
      const useLabeled = isMS && !!file.mask_labels_url && mode !== 'native';
      const options = [{
        url: absoluteUrl(useNative ? file.native_image_url : file.image_url),
        name: file.filename,
        colormap: 'gray',
        opacity: 1,
      }];
      if (!isClassification) {
        nv.addColormap('seg_custom', isMS ? createMsColormap() : createSegmentationColormap());
        const maskUrl = useNative ? file.native_mask_url
          : useLabeled ? file.mask_labels_url : file.mask_url;
        options.push({
          url: absoluteUrl(maskUrl),
          name: file.mask_filename,
          colormap: 'seg_custom',
          opacity: showMask ? maskOpacity : 0,
          cal_min: 0,
          cal_max: isMS ? 1 : 4,
        });
      }
      const committed = await replaceViewerVolumes(
        nv, options,
        (option) => NVImage.loadFromUrl({ ...option, trustCalMinMax: nv.opts.trustCalMinMax }),
        isCurrent,
      );
      if (!committed || !isCurrent()) return false;

      selectedFileRef.current = file;
      setSelectedFile(file);
      setViewMode(mode);
      lobarLayerRef.current = null;
      labeledMaskActiveRef.current = useLabeled;
      setHoverVolume(null);
      setActiveMaskLabel(null);
      setLobarLayer(null);
      setHoverLobeIndex(0);
      nv.setSliceType(isClassification ? nv.sliceTypeAxial : nv.sliceTypeMultiplanar);
      if (!isClassification) {
        nv.opts.multiplanarLayout = 2;
        nv.opts.multiplanarPadPixels = 2;
        nv.opts.crosshairGap = 2;
        nv.opts.multiplanarForceRender = true;
        nv.opts.isRadiologicalConvention = false;
      }
      nv.setScale(DEFAULT_VIEW_SCALE);
      nv.drawScene();
      return true;
    } catch (err) {
      if (isCurrent()) {
        console.error('Ошибка загрузки NIfTI:', err);
        setError(`Не удалось загрузить изображение: ${err.message}`);
      }
      return false;
    } finally {
      if (isCurrent()) setLoading(false);
    }
  };

  /**
   * Изменение выбранного файла
   */
  const handleFileChange = async (value) => {
    const file = files.find(f => f.filename === value);
    if (file && await loadNIfTI(file, viewMode === 'native' && file.native_image_url && file.native_mask_url
      ? 'native' : 'atlas')) {
      // For multi-patient runs the validationRef (entity_id for Slicer) must
      // track the selected patient. If the parent provided a callback and the
      // validationRef carries all_entities, resolve the correct entity.
      if (onValidationRefChange && validationRef?.all_entities) {
        const subject = file.patient_id; // e.g. "sub-003"
        const match = validationRef.all_entities.find(
          (e) => e.bids_id && (e.bids_id === subject || e.bids_id.startsWith(subject + '_'))
        );
        if (match) {
          onValidationRefChange({ entity_id: match.entity_id, dataset_id: match.dataset_id });
        }
      }
    }
  };

  /**
   * Переключение между atlas и native пространством
   */
  const handleViewModeChange = (e) => {
    const mode = e.target.value;
    if (selectedFile) {
      loadNIfTI(selectedFile, mode);
    }
  };

  /**
   * Переключение видимости маски
   */
  const toggleMask = () => {
    if (!nvRef.current || !nvRef.current.volumes || nvRef.current.volumes.length < 2) {
      return;
    }
    
    const newOpacity = showMask ? 0 : maskOpacity;
    // Индекс берётся из самой сцены: раскладка томов не должна быть
    // записана во втором месте — именно так уже ломался этот компонент.
    nvRef.current.setOpacity(maskVolumeIndex(), newOpacity);
    setShowMask(!showMask);
  };

  /**
   * Изменение прозрачности маски
   */
  const handleOpacityChange = (value) => {
    setMaskOpacity(value);
    
    if (nvRef.current && nvRef.current.volumes && nvRef.current.volumes.length >= 2 && showMask) {
      nvRef.current.setOpacity(maskVolumeIndex(), value);
    }
  };

  /** Где в сцене лежит маска: спрашиваем сцену, а не угадываем по режиму. */
  const maskVolumeIndex = () => {
    const nv = nvRef.current;
    const layer = lobarLayerRef.current;
    if (!nv) return 1;
    const overlay = layer?.kind === 'outline' ? layer.volume : null;
    const index = nv.volumes.findIndex((volume) => volume !== nv.volumes[0]
      && volume !== overlay);
    return index === -1 ? 1 : index;
  };

  const removeLobarLayer = (invalidate = true) => {
    const nv = nvRef.current;
    const layer = lobarLayerRef.current;
    if (invalidate) {
      lobarRequestRef.current++;
      setLobarBusy(false);
    }
    if (nv && layer) {
      nv.removeVolume(layer.volume);
      if (layer.originalMask) {
        layer.originalMask.opacity = showMask ? maskOpacity : 0;
        nv.addVolume(layer.originalMask);
        labeledMaskActiveRef.current = layer.wasLabeled;
      }
    }
    lobarLayerRef.current = null;
    setLobarLayer(null);
    setHoverLobeIndex(0);
    setSelectedLobes(new Set());
  };

  const toggleLobarLayer = async (kind) => {
    const nv = nvRef.current;
    if (!nv || !canShowLobes || loading || lobarBusy) return;
    if (lobarLayerRef.current?.kind === kind) {
      removeLobarLayer();
      return;
    }

    const request = ++lobarRequestRef.current;
    const isOutline = kind === 'outline';
    const file = selectedFile;
    setLobarBusy(true);
    try {
      const [lobes, volume, lookup, matchingReport] = await Promise.all([
        getLobarPalette(),
        loadLobarVolume({
          url: isOutline
            ? getLobarAtlasUrl(atlasRunId, 'fill', file.filename)
            : getLesionByLobeUrl(atlasRunId, file.patient_id, file.session_id, file.mask_filename),
          name: isOutline ? 'lobar_atlas_outline.nii.gz' : 'lesion_by_lobe.nii.gz',
          opacity: isOutline ? atlasOpacity : (showMask ? maskOpacity : 0),
        }),
        // Отображаемый том теперь залит, поэтому отдельный том для чтения
        // доли под курсором не нужен: читаем прямо из него.
        null,
        // Legacy Kappa records did not carry grid metadata. Only show their
        // numbers when they agree with the locally verified report for this mask.
        isOutline && kappaLobarReport && kappaLobarReport.atlas_grid_checked !== true
          ? getNIfTIFiles(atlasRunId).then(({ files: runFiles }) => runFiles.find((candidate) =>
              candidate.patient_id === file.patient_id && candidate.session_id === file.session_id
              && candidate.mask_filename === file.mask_filename)?.lobar_report).catch(() => null)
          : null,
      ]);
      if (request !== lobarRequestRef.current || nv !== nvRef.current) return;
      const palette = isOutline ? lobes : [...lobes, OUTSIDE_ATLAS];
      // Отчёт приходит из двух мест: локальный прогон кладёт его в файл,
      // экспертный просмотрщик (путь ПМИ) — в запись Каппы. Брать только
      // первый значило оставлять затронутость неизвестной на всём пути
      // Каппы и на каждом прогоне РС, где лобарного отчёта нет вовсе.
      const report = file.lobar_report || kappaLobarReport || null;
      const affected = isOutline ? affectedLobeIndices(report, lobes) : null;
      colorLobes(volume, palette, isOutline
        ? { tint: true, visibleIndices: onlyAffectedLobes ? affected : null }
        : {});
      if (lobarLayerRef.current) removeLobarLayer(false);

      // В ref — объекты сцены NiiVue, в состоянии — то, что рисует интерфейс.
      // `affected` живёт только в состоянии: две копии одного знания неизбежно
      // разойдутся, и именно так флажок «только затронутые» и сломался.
      const layer = { kind, volume, lookup: lookup || volume, palette };
      if (!isOutline) {
        layer.originalMask = nv.volumes[1];
        layer.wasLabeled = labeledMaskActiveRef.current;
        labeledMaskActiveRef.current = false;
        setHoverVolume(null);
        nv.removeVolume(layer.originalMask);
      }
      nv.addVolume(volume);
      if (isOutline) {
        nv.setVolume(volume, 1); // The original segmentation is drawn above the outline.
      }
      lobarLayerRef.current = layer;
      // `affected` обязано лежать и в состоянии, а не только в ref: засев
      // выбора идёт от состояния, и без этого поля он молча показывал все
      // доли — флажок «только затронутые» не работал.
      const entries = presentLobes(volume, palette);
      setLobarLayer({ kind, entries, matchingReport, affected });
      // Засев здесь, а не в эффекте по смене флажка: ручное снятие доли
      // снимает флажок, и эффект тут же пересобрал бы набор, затерев правку.
      if (isOutline) {
        setSelectedLobes(seedLobeSelection({ entries, affected }, onlyAffectedLobes));
      }
    } catch (err) {
      if (request === lobarRequestRef.current) {
        console.error('Ошибка загрузки долей:', err);
        const label = isOutline ? 'Не удалось загрузить лобарный атлас' : 'Не удалось раскрасить поражение по долям';
        message.error(`${label}: ${err.message}`);
      }
    } finally {
      if (request === lobarRequestRef.current) setLobarBusy(false);
    }
  };

  const handleAtlasOpacity = (value) => {
    setAtlasOpacity(value);
    const nv = nvRef.current;
    const layer = lobarLayerRef.current;
    if (nv && layer?.kind === 'outline') {
      nv.setOpacity(nv.volumes.indexOf(layer.volume), value);
    }
  };

  // Подсветка и фильтр затронутых долей — обе про то, какие метки каким
  // цветом; перекрашиваем одной таблицей, не перезагружая том.
  useEffect(() => {
    const nv = nvRef.current;
    const layer = lobarLayerRef.current;
    if (!nv || layer?.kind !== 'outline') return;
    colorLobes(layer.volume, layer.palette, {
      tint: true,
      visibleIndices: selectedLobes,
    });
    nv.updateGLVolume();
  }, [selectedLobes, lobarLayer]);

  // Флажок утверждает «показаны ровно затронутые доли». Как только выбор от
  // этого набора отступил, утверждение перестало быть правдой, и флажок
  // обязан сняться — иначе интерфейс говорит о себе неверно.
  const handleToggleLobe = (index) => {
    const seed = seedLobeSelection(lobarLayer, true);
    const { selection, matchesSeed } = toggleLobe(selectedLobes, index, seed);
    setSelectedLobes(selection);
    setOnlyAffectedLobes(matchesSeed);
  };

  const handleOnlyAffected = (checked) => {
    setOnlyAffectedLobes(checked);
    setSelectedLobes(seedLobeSelection(lobarLayer, checked));
  };

  const handleLobeHover = (event) => {
    const lookup = lobarLayerRef.current?.lookup;
    // В режиме «поражение по долям» ползунок прозрачности долей отключён,
    // поэтому оставленный в нуле он навсегда гасил бы подсказку без видимой
    // причины. Гасим только там, где ползунком можно воспользоваться.
    if (lookup && nvRef.current && (lesionByLobe || atlasOpacity > 0)) {
      setHoverLobeIndex(lobeAtPointer(nvRef.current, lookup, event));
    }
  };

  /**
   * Сброс вида
   */
  const resetView = () => {
    const nv = nvRef.current;
    if (!nv) return;
    // Full reset to the initial state: layout, zoom, and the slice/crosshair
    // position. The user may have scrolled slices (wheel) or clicked to move
    // the crosshair — recentre it (slices follow the crosshair).
    nv.setSliceType(nv.sliceTypeMultiplanar);
    nv.setScale(DEFAULT_VIEW_SCALE);
    if (nv.scene) {
      nv.scene.crosshairPos = [0.5, 0.5, 0.5]; // fractional volume centre
    }
    nv.drawScene();
  };

  /**
   * Загрузить конкретную версию маски (по URL из mask_service)
   * Заменяет текущий overlay (volume index 1) на новую маску.
   */
  const loadMaskVersion = async (versionInfo) => {
    if (!nvRef.current || !versionInfo?.maskUrl) return;

    const nv = nvRef.current;
    const request = ++sceneRequestRef.current;
    const isCurrent = () => request === sceneRequestRef.current && nv === nvRef.current;
    lobarRequestRef.current++;
    setLobarBusy(false);
    setLoading(true);
    setError(null);

    try {
      // Создаём colormap: binary red for MS, multi-class for GBM
      const segColormap = lesionType === 'multiple_sclerosis'
        ? createMsColormap()
        : createSegmentationColormap();
      nv.addColormap('seg_custom', segColormap);

      // Добавляем новую маску
      const newMask = await NVImage.loadFromUrl({
        url: versionInfo.maskUrl,
        name: versionInfo.file_name || `mask_v${versionInfo.version}.nii.gz`,
        colormap: 'seg_custom',
        opacity: maskOpacity,
        cal_min: 0,
        cal_max: lesionType === 'multiple_sclerosis' ? 1 : 4,
      });

      if (!isCurrent()) return;
      removeLobarLayer();
      labeledMaskActiveRef.current = false;
      setHoverVolume(null);
      if (nv.volumes.length >= 2) nv.removeVolumeByIndex(1);
      nv.addVolume(newMask);
      nv.drawScene();
      setShowMask(true);

      // Верификация: читаем статистику загруженной маски
      let statsLabel = '';
      if (nv.volumes && nv.volumes.length >= 2) {
        const maskVol = nv.volumes[nv.volumes.length - 1];
        if (maskVol && maskVol.img) {
          const data = maskVol.img;
          let nonZero = 0;
          const classCounts = {};
          for (let i = 0; i < data.length; i++) {
            if (data[i] > 0) {
              nonZero++;
              classCounts[data[i]] = (classCounts[data[i]] || 0) + 1;
            }
          }
          const classStr = Object.entries(classCounts)
            .map(([k, v]) => `c${k}:${v}`)
            .join(' ');
          statsLabel = ` | ${nonZero} вокс. [${classStr}]`;
        }
      }

      setActiveMaskLabel(`v${versionInfo.version} (${versionInfo.source === 'ai' ? 'ИИ' : 'Эксперт'})${statsLabel}`);
      message.success(`Маска переключена на версию ${versionInfo.version}`);
    } catch (err) {
      if (isCurrent()) {
        console.error('Ошибка загрузки версии маски:', err);
        setError(`Ошибка загрузки маски: ${err.message}`);
      }
    } finally {
      if (isCurrent()) setLoading(false);
    }
  };

  return (
    <Modal
      title={
        <Space>
          <EyeOutlined />
          <span>3D Визуализация результатов сегментации</span>
        </Space>
      }
      open={visible}
      onCancel={() => {
        sceneRequestRef.current++;
        removeLobarLayer();
        onClose();
      }}
      width="95%"
      footer={null}
      style={{ top: 10 }}
    >
      {loading && files.length === 0 && (
        <div style={{ textAlign: 'center', padding: '40px 0' }}>
          <Spin size="large" />
          <p style={{ marginTop: 16 }}>Загрузка визуализации...</p>
        </div>
      )}

      {error && (
        <Alert
          title="Ошибка"
          description={error}
          type="error"
          showIcon
          style={{ marginBottom: 16 }}
        />
      )}

      {files.length > 0 && (
        <>
          {/* Панель управления.

              Сгруппирована по смыслу: чем управляет кнопка, написано прямо
              над ней. «Скрыть» без подписи — скрыть что? «Сброс» — сброс
              чего? Подпись отвечает на это дешевле, чем подсказка.

              Раньше здесь был Row из колонок, две из которых делили
              `flex="auto"`. Такая разметка делит ширину между колонками, и
              любой добавленный элемент её перетягивает: слайдер прозрачности
              уезжал к правому краю, а кнопки сваливались на вторую строку.
              Space ширину не делит — укладывает группы подряд и переносит
              целиком ту, что не поместилась. */}
          <div style={{ marginBottom: 8 }}>
            <Space
              wrap
              align="start"
              size={[20, 12]}
              split={<Divider type="vertical" style={{ height: 44, margin: 0 }} />}
            >
              <ToolGroup title="Снимок">
                <Select
                  value={selectedFile?.filename}
                  onChange={handleFileChange}
                  disabled={loading}
                  size="small"
                  style={{ width: 230 }}
                  options={files.map((f) => ({ label: fileLabel(f), value: f.filename }))}
                />
                {!isClassification && (
                  <Radio.Group
                    value={viewMode}
                    onChange={handleViewModeChange}
                    disabled={loading}
                    size="small"
                    optionType="button"
                    buttonStyle="solid"
                  >
                    <Radio.Button value="atlas">Атлас</Radio.Button>
                    <Radio.Button
                      value="native"
                      disabled={!selectedFile?.native_mask_url || !selectedFile?.native_image_url}
                    >
                      Нативное
                    </Radio.Button>
                  </Radio.Group>
                )}
              </ToolGroup>

              {!isClassification && (
                <ToolGroup title="Маска поражения">
                  <Button
                    size="small"
                    icon={showMask ? <EyeInvisibleOutlined /> : <EyeOutlined />}
                    disabled={loading || lobarBusy}
                    onClick={toggleMask}
                  >
                    {showMask ? 'Скрыть' : 'Показать'}
                  </Button>
                  <Slider
                    ariaLabelForHandle="Прозрачность маски"
                    min={0}
                    max={1}
                    step={0.1}
                    value={maskOpacity}
                    onChange={handleOpacityChange}
                    disabled={loading || !showMask || lobarBusy}
                    style={{ width: 96, margin: '0 4px' }}
                    tooltip={{ formatter: (value) => `Прозрачность ${Math.round(value * 100)} %` }}
                  />
                  {activeMaskLabel && (
                    <Tag color="blue" style={{ marginInlineEnd: 0 }}>{activeMaskLabel}</Tag>
                  )}
                </ToolGroup>
              )}

              {!isClassification && (
                <ToolGroup
                  title="Доли мозга"
                  hint={canShowLobes ? '' : 'Доступно в пространстве атласа для выбранного снимка'}
                >
                  <Button
                    size="small"
                    icon={<EnvironmentOutlined />}
                    onClick={() => toggleLobarLayer('outline')}
                    disabled={!canShowLobes || loading}
                    loading={lobarBusy}
                    type={showAtlas ? 'primary' : 'default'}
                  >
                    {showAtlas ? 'Скрыть доли' : 'Показать доли'}
                  </Button>
                  {/* Обёртка в span обязательна: заблокированная кнопка не
                      отдаёт события мыши, и подсказка на ней не всплыла бы. */}
                  <Tooltip title={activeMaskLabel ? 'Доступно для исходной маски сессии' : ''}>
                    <span>
                      <Button
                        size="small"
                        type={lesionByLobe ? 'primary' : 'default'}
                        aria-pressed={lesionByLobe}
                        disabled={!canShowLobes || loading || lobarBusy || Boolean(activeMaskLabel)}
                        onClick={() => toggleLobarLayer('lesion')}
                      >
                        Поражение по долям
                      </Button>
                    </span>
                  </Tooltip>
                </ToolGroup>
              )}

              {mgmtStatus.enabled && (
                <ToolGroup title="Анализ">
                  <MgmtStatus
                    report={mgmtSession && mgmtStatus.reportFor(mgmtSession.patient, mgmtSession.session)}
                    job={mgmtSession && mgmtStatus.jobFor(mgmtSession.patient, mgmtSession.session)}
                    onRun={() => mgmtSession && mgmtStatus.run(mgmtSession.patient, mgmtSession.session)}
                    disabledReason={mgmtSession ? mgmtDisabledReason : 'Снимок ещё загружается'}
                  />
                </ToolGroup>
              )}

              <ToolGroup title="Вид">
                <Button size="small" icon={<RotateLeftOutlined />} onClick={resetView}>
                  Сброс
                </Button>
              </ToolGroup>
            </Space>
          </div>

          {/* Вторая строка — только когда доли действительно нарисованы.
              Раньше она висела всегда с намертво выключенным слайдером. */}
          {lobarLayer && (
            <Space wrap size={16} style={{ marginBottom: 8 }}>
              {showAtlas && (
                <>
                  <div style={{ width: 180 }}>
                    <span style={{ fontSize: 12, color: '#666' }}>Прозрачность долей:</span>
                    <Slider ariaLabelForHandle="Прозрачность долей" min={0} max={1} step={0.1}
                      value={atlasOpacity} onChange={handleAtlasOpacity} disabled={loading || lobarBusy} />
                  </div>
                  <Space wrap size={[12, 4]}>
                    <Tooltip title={canFilterByAffected(lobarLayer) ? '' :
                      'Для этого снимка нет отчёта о локализации, поэтому какие '
                      + 'доли затронуты — неизвестно. Показаны все.'}>
                      <Checkbox
                        checked={canFilterByAffected(lobarLayer) && onlyAffectedLobes}
                        disabled={!canFilterByAffected(lobarLayer)}
                        onChange={(e) => handleOnlyAffected(e.target.checked)}
                      >
                        Только затронутые
                      </Checkbox>
                    </Tooltip>
                    <LobeLegend
                      entries={lobarLayer.entries}
                      selected={selectedLobes}
                      onToggle={handleToggleLobe}
                    />
                  </Space>
                </>
              )}
              {lesionByLobe && showMask && (
                // В этом режиме нарисованы ВСЕ доли, и легенда обязана это
                // показывать. По умолчанию выбор пуст, и все строки
                // отрисовались бы погашенными — то есть ровно наоборот.
                <LobeLegend
                  entries={lobarLayer.entries}
                  selected={new Set(lobarLayer.entries.map(({ index }) => index))}
                />
              )}
              {lesionByLobe && lesionType === 'glioblastoma' && (
                <span style={{ fontSize: 12, color: '#666' }}>
                  Раскрашена вся маска, включая отёк.
                  {reportIsTumorCore && ' Проценты в отчёте — для ядра опухоли.'}
                </span>
              )}
            </Space>
          )}

          {isClassification && (
            <TbVerdict classification={verdictsForFile(classification, selectedFile)} />
          )}

          {/* Canvas для niivue */}
          <div style={{
            position: 'relative',  // needed so the hover tooltip badge is positioned inside
            border: '1px solid #d9d9d9',
            borderRadius: 4,
            overflow: 'hidden',
            background: '#000',
            marginBottom: 8,
            width: '100%',
            height: '85vh',
          }}>
            <canvas
              ref={setCanvas}
              onMouseMove={handleLobeHover}
              onMouseLeave={() => setHoverLobeIndex(0)}
              onWheel={() => setHoverLobeIndex(0)}
              style={{
                width: '100%',
                height: '100%',  // 100% от родительского div
                display: 'block',
                visibility: selectedFile ? 'visible' : 'hidden',
              }}
            />
            {/* Per-lesion volume tooltip — appears when cursor hovers an MS lesion */}
            {hoverVolume && (
              <div style={{
                position: 'absolute', top: 8, right: 8, zIndex: 5,
                background: 'rgba(0,0,0,0.75)', color: '#fff',
                padding: '4px 10px', borderRadius: 4, fontSize: 13,
                pointerEvents: 'none',
              }}>
                Очаг: {hoverVolume.cm3.toFixed(3)} см³
              </div>
            )}
            {hoveredLobe && (lesionByLobe || atlasOpacity > 0) && (
              <div role="status" style={{
                position: 'absolute', top: hoverVolume ? 40 : 8, right: 8, zIndex: 5,
                background: 'rgba(0,0,0,0.75)', color: '#fff',
                padding: '4px 10px', borderRadius: 4, fontSize: 13,
                pointerEvents: 'none',
              }}>
                {hoveredLobe.name_ru}
                {!activeMaskLabel && hoverLobePercent > 0 && Number.isFinite(hoverLobeVolume)
                  && `: ${hoverLobeVolume.toFixed(3)} см³ (${hoverLobePercent.toFixed(1)}%)`}
              </div>
            )}
          </div>

          {/* Панель валидации */}
          {validationRef && !isClassification && (
            <div style={{
              display: 'flex',
              justifyContent: 'flex-end',
              padding: '8px 0',
              borderTop: '1px solid #f0f0f0',
              marginTop: 8,
            }}>
              <ValidationActions
                entityId={validationRef.entity_id}
                datasetId={validationRef.dataset_id}
                runId={resolvedRunId}
                onCloseViewer={() => {
                  // Уничтожаем Niivue instance для освобождения HTTP-соединений
                  if (nvRef.current) {
                    try {
                      nvRef.current.closeDrawing();
                      nvRef.current = null;
                    } catch (e) {
                      console.warn('Niivue cleanup error:', e);
                      nvRef.current = null;
                    }
                  }
                  onClose();
                }}
                onMaskUploaded={() => {
                  // Автообновление: перезагружаем текущий файл чтобы показать новую маску
                  if (selectedFile) {
                    loadNIfTI(selectedFile);
                  }
                }}
                onMaskVersionSelect={loadMaskVersion}
              />
            </div>
          )}

          {/* Инструкция - показывается при наведении на иконку */}
          <div style={{ marginTop: 8, display: 'flex', alignItems: 'center', gap: 8 }}>
            <Popover
              content={
                <div style={{ maxWidth: 400 }}>
                  <strong>Управление:</strong>
                  <ul style={{ marginTop: 8, marginBottom: 0, paddingLeft: 20 }}>
                    <li>ЛКМ + перетаскивание - панорамирование</li>
                    <li>ПКМ + перетаскивание - изменение контрастности/яркости</li>
                    <li>Колесо мыши - навигация по срезам</li>
                    <li>Двойной клик - центрирование на точке</li>
                  </ul>
                </div>
              }
              title="Управление визуализацией"
              trigger="hover"
            >
              <Button 
                type="text" 
                icon={<QuestionCircleOutlined />}
                style={{ color: '#1890ff' }}
              >
                Как управлять?
              </Button>
            </Popover>
            {/* Легенда цветов сегментации — зависит от типа поражения, а для
                глио ещё и от активной модели: region-модель не разделяет некроз
                и неусиливающуюся часть, они попадают в один (зелёный) класс,
                поэтому жёлтый у неё — только отёк. */}
            {!isClassification && !lesionByLobe && <Space size="large" style={{ fontSize: 13 }}>
              {(lesionType === 'multiple_sclerosis'
                ? [
                    { color: 'rgb(255, 0, 0)', label: 'Очаги РС' },
                  ]
                : modelClasses?.merged_ncr_net
                ? [
                    { color: 'rgb(0, 255, 0)', label: 'Некроз + неусиливающаяся опухоль (NCR/NET)' },
                    { color: 'rgb(255, 255, 0)', label: 'Отёк (ED)' },
                    { color: 'rgb(255, 0, 0)', label: 'Усиливающаяся опухоль (ET)' },
                  ]
                : [
                    { color: 'rgb(0, 255, 0)', label: 'Некротическое ядро (NCR)' },
                    { color: 'rgb(255, 255, 0)', label: 'Отёк + неусиливающаяся опухоль (ED/NET)' },
                    { color: 'rgb(255, 0, 0)', label: 'Усиливающаяся опухоль (ET)' },
                  ]
              ).map((item) => (
                <Space size="small" key={item.label}>
                  <div style={{
                    width: 16,
                    height: 16,
                    background: item.color,
                    border: '1px solid #ccc',
                    borderRadius: 2,
                  }} />
                  <span>{item.label}</span>
                </Space>
              ))}
            </Space>}
          </div>

          {/* Клинический отчёт — встроен под визуализацией. Один компонент,
              один стиль. В валидации источник — Каппа (kappaReport →
              kappaEntityInfo), в запуске/истории — локальные файлы по runId. */}
          {!isClassification && (kappaReport || resolvedRunId) && (
            <div style={{
              marginTop: 24,
              padding: '16px 0',
              borderTop: '2px solid #f0f0f0',
            }}>
              <ClinicalReportContent
                runId={resolvedRunId}
                autoLoad={true}
                lesionType={lesionType}
                kappaEntityInfo={kappaReport}
                selectedPatientId={kappaReport ? undefined : selectedFile?.patient_id}
                mgmt={mgmtStatus}
              />
            </div>
          )}
        </>
      )}
    </Modal>
  );
};

export default NIfTIViewer;