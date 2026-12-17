/**
 * Содержимое клинического отчёта — переиспользуемый компонент.
 * Используется внутри модального окна ClinicalReport и встроенным под визуализацией.
 *
 * Секция 1: Основные объёмы (CE+, CE−, суммарный, отёк)
 * Секция 2: Детализация по классам сегментации
 * Секция 3: Анатомическая локализация по долям мозга
 */
import { useEffect, useState } from 'react';
import { Table, Space, Spin, Alert, Tag, Tooltip, Row, Col, Statistic, Divider, Collapse, Tabs } from 'antd';
import { MedicineBoxOutlined, ExperimentOutlined, EnvironmentOutlined } from '@ant-design/icons';
import { getVolumeReports, getLobarReports, getMgmtReports, getLesionStatsReports, getMcdonaldReports, getPatientMap, getMsTrackingConfig, getLobarPalette } from '../services/api';
import { formatMgmtReport } from '../utils/mgmtReport';
import LongitudinalTimeline from './LongitudinalTimeline';
import LesionTrajectories from './LesionTrajectories';

const NO_REPORTS = [];
const sessionKey = (report) => `${report.patient_id}/${report.session_id}`;

function MgmtReportBlock({ report }) {
  const display = formatMgmtReport(report);
  if (!display) return null;
  return (
    <Alert
      style={{ marginBottom: 16 }}
      type="warning"
      showIcon
      title="MGMT — исследовательская оценка по МРТ"
      description={(
        <div>
          <div><strong>{display.notice}</strong></div>
          <div>Вероятность метилирования по модели: {display.probability}</div>
          <div>{display.conclusion} (порог {display.threshold}).</div>
          <div>{display.quality}</div>
          {display.deviceNote && <div>{display.deviceNote}</div>}
        </div>
      )}
    />
  );
}

// Sort report blocks by patient, then session (chronological — ses-001
// is earliest). Critical for MS where session order carries meaning.
const sortByPatientSession = (arr) =>
  [...(arr || [])].sort((a, b) => {
    const p = (a.patient_id || '').localeCompare(b.patient_id || '');
    if (p !== 0) return p;
    return (a.session_id || '').localeCompare(b.session_id || '');
  });

// MS lesion size bands (pragmatic; a ~3 mm punctate lesion ≈ 0.014 см³).
const LESION_SIZE_BANDS = [
  { key: 'large',  label: 'крупные ≥0.1 см³',      bg: '#f6ffed', border: '#b7eb8f', color: '#389e0d', test: (v) => v >= 0.1 },
  { key: 'medium', label: 'средние 0.01–0.1 см³',  bg: '#fcffe6', border: '#eaff8f', color: '#7cb305', test: (v) => v >= 0.01 && v < 0.1 },
  { key: 'small',  label: 'точечные <0.01 см³',    bg: '#fafafa', border: '#e8e8e8', color: '#8c8c8c', test: (v) => v < 0.01 },
];

const countLesionBands = (volumes) =>
  LESION_SIZE_BANDS.map((b) => ({ ...b, count: (volumes || []).filter(b.test).length }));

// Group session report blocks by patient, preserving the incoming (already
// sorted) session order. The longitudinal timeline is a per-patient object, so
// it must be rendered once per patient — not once per session, which fired one
// timeline (2 API calls) for every session and stormed the backend.
const groupByPatient = (arr) => {
  const groups = new Map();
  for (const item of arr || []) {
    const pid = item.patient_id || '';
    if (!groups.has(pid)) groups.set(pid, []);
    groups.get(pid).push(item);
  }
  return [...groups.entries()]; // [[patientId, sessions[]], ...]
};

// McDonald zone display metadata (RU labels, colors). spinal_cord is rendered
// separately as an explicit "unsupported" tag, not as a regular zone row.
const MCDONALD_ZONES = [
  { key: 'periventricular',  label: 'Перивентрикулярная',  color: '#1890ff' },
  { key: 'juxtacortical',     label: 'Юкстакортикальная',    color: '#52c41a' },
  { key: 'infratentorial',    label: 'Инфратенториальная',   color: '#fa8c16' },
  { key: 'deep_white_matter', label: 'Глубокое белое вещество', color: '#8c8c8c' },
];

// Glio segmentation class label ↔ name. Shared by the text parser (local
// source) and the Kappa normalizer so both produce identical class objects.
const LABEL_NAMES = {
  1: 'Некротическое ядро (NCR)',
  2: 'Перитуморальный отёк (ED)',
  3: 'Неусиливающаяся опухоль (NET)',
  4: 'Усиливающаяся опухоль (ET)',
};
const NAME_TO_LABEL = { NCR: 1, ED: 2, NET: 3, ET: 4 };

// Split a Kappa bids_id ("sub-001_ses-002") into patient and session ids.
const splitBidsId = (bids) => {
  const s = bids || '';
  const i = s.indexOf('_ses-');
  return i !== -1
    ? { patient_id: s.slice(0, i), session_id: s.slice(i + 1) }
    : { patient_id: s, session_id: '' };
};

// Normalize one Kappa entity's dsEntityInfo into the SAME state shapes the
// local API produces, so the render path is shared (single source of truth
// for presentation). Each array holds 0 or 1 entry (one entity = one session).
const normalizeKappaEntity = (info) => {
  const { patient_id, session_id } = splitBidsId(info.bids_id);

  const lesionStatsReports = info.lesion_stats
    ? [{
        patient_id,
        session_id,
        lesion_count: info.lesion_stats.lesion_count,
        total_volume_cm3: info.lesion_stats.total_volume_cm3,
        mean_lesion_volume_cm3: info.lesion_stats.mean_lesion_volume_cm3,
        lesion_volumes_cm3: info.lesion_stats.lesion_volumes_cm3 || [],
        lesion_volumes_by_label: info.lesion_stats.lesion_volumes_by_label || {},
      }]
    : [];

  const lobarReports = info.lobar_report
    ? [{
        patient_id,
        session_id,
        atlas_name: info.lobar_report.atlas_name,
        total_lesion_volume_cm3: info.lobar_report.total_lesion_cm3,
        lobes: Object.fromEntries(
          Object.entries(info.lobar_report.lobes || {}).map(([id, l]) => [id, {
            name_ru: l.name_ru || id,
            color: l.color,
            total_volume_cm3: l.cm3,
            percent_of_lesion: l.percent,
            classes: {},
          }]),
        ),
      }]
    : [];

  const mcdonaldReports = info.mcdonald_report
    ? [{
        patient_id,
        session_id,
        total_lesion_count: info.mcdonald_report.total_lesion_count,
        zones: info.mcdonald_report.zones || {},
        // Номер очага -> зона. По этому же номеру к очагу привязывается
        // траектория: обе стороны читают карту меток Этапа 08.
        lesion_zones_by_label: info.mcdonald_report.lesion_zones_by_label || {},
      }]
    : [];

  const volumeReports = info.volume_report
    ? [{
        patient_id,
        session_id,
        classes: Object.entries(info.volume_report.classes || {}).map(([name, d]) => {
          const label = NAME_TO_LABEL[name];
          return {
            key: label || name,
            label,
            name: LABEL_NAMES[label] || name,
            voxel_count: d.voxels || 0,
            volume_mm3: (d.cm3 || 0) * 1000,
            volume_cm3: d.cm3 || 0,
          };
        }),
      }]
    : [];

  return { volumeReports, lobarReports, lesionStatsReports, mcdonaldReports };
};

const ClinicalReportContent = ({ runId, autoLoad = false, lesionType = 'glioblastoma', kappaEntityInfo = null, selectedPatientId = null, onPatientsChange = null }) => {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [volumeReports, setVolumeReports] = useState([]);
  const [lobarReports, setLobarReports] = useState([]);
  const [mgmtResult, setMgmtResult] = useState(null);
  const localGbmRun = !kappaEntityInfo && lesionType === 'glioblastoma' ? runId : null;
  const mgmtReports = localGbmRun && mgmtResult?.runId === localGbmRun ? mgmtResult.reports : NO_REPORTS;
  const [lesionStatsReports, setLesionStatsReports] = useState([]);
  const [mcdonaldReports, setMcdonaldReports] = useState([]);
  // Сколько вкладок динамики показывать. Спрашивается у сервера, потому что
  // решение принимается ДО запроса траекторий: гадать по ответу поздно.
  // До ответа считаем, что траекторий нет — безопасное умолчание, при котором
  // врач видит привычную вкладку, а не пустую новую.
  const [trackingConfig, setTrackingConfig] = useState(
    { enabled: false, comparison_mode: false });
  // Живая палитра долей. Цвет ЗАПЕЧЁН в lobar_report.json при его создании,
  // поэтому отчёты, сделанные до смены палитры, несут старые цвета и таблица
  // расходится с просмотрщиком. Цвет — это оформление, а не данные: берём
  // его из того же источника, что и просмотрщик, и для исторических отчётов
  // тоже.
  const [lobePalette, setLobePalette] = useState(null);
  const [loaded, setLoaded] = useState(false);
  // Clinical-only: BIDS subject → real patient id (sub-001 → P000915). Never
  // populated in the Kappa/expert flow, keeping that view anonymous (variant A).
  const [patientMap, setPatientMap] = useState({});

  useEffect(() => {
    let cancelled = false;
    getLobarPalette()
      .then((palette) => { if (!cancelled) setLobePalette(palette); })
      .catch(() => {});   // нет палитры — остаётся цвет из отчёта
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    let cancelled = false;
    getMsTrackingConfig()
      .then((config) => { if (!cancelled) setTrackingConfig(config); })
      // Сервер не ответил — остаёмся на попарной динамике. Показать пустую
      // вкладку траекторий было бы хуже, чем не показать её вовсе.
      .catch(() => { if (!cancelled) setTrackingConfig(
        { enabled: false, comparison_mode: false }); });
    return () => { cancelled = true; };
  }, []);

  // Вкладки блока динамики.
  //
  // Старая таблица («Между сессиями») остаётся как была и считается прежним
  // методом; вторая вкладка — сквозные траектории очагов по методу коллеги.
  // Два метода сопоставляют очаги по-разному и местами расходятся в выводах;
  // расхождение подписано внутри второй вкладки.
  //
  // Траектории только для РС: у глио очаг один, и динамика там измеряется
  // объёмами по клиническим классам, а не сопоставлением отдельных очагов.
  //
  // Зоны McDonald передаются сюда по номеру очага. Соединение возможно только
  // потому, что обе стороны читают одну карту меток Этапа 08 и очаги заново не
  // размечают.
  const dynamicsTabs = (patientId, type) => {
    const timeline = {
      key: 'pairs',
      label: 'Между сессиями',
      children: (
        <LongitudinalTimeline
          patientId={patientId}
          lesionType={type}
          runId={runId}
        />
      ),
    };
    // Траектории только для РС: у глио очаг один.
    if (type !== 'multiple_sclerosis' || !trackingConfig.enabled) return [timeline];

    const zonesBySession = Object.fromEntries(
      mcdonaldReports
        .filter((r) => r.patient_id === patientId)
        .map((r) => [r.session_id, r.lesion_zones_by_label || {}]),
    );

    const trajectories = {
      key: 'tracks',
      label: 'Траектории очагов',
      children: (
        <LesionTrajectories
          patientId={patientId}
          lesionType={type}
          runId={runId}
          zonesBySession={zonesBySession}
        />
      ),
    };

    // Три состояния, и каждое осмысленно:
    //   enabled=false                  — только «Между сессиями» (откат)
    //   enabled, comparison_mode=false — только «Траектории очагов»
    //   enabled, comparison_mode=true  — обе вкладки и подпись о расхождении
    //
    // Выключение режима сравнения ОБЯЗАНО убирать вкладку, а не только
    // подпись: иначе врач остаётся с двумя расходящимися выводами и без
    // единого указания на то, что методы разные.
    return trackingConfig.comparison_mode ? [timeline, trajectories] : [trajectories];
  };

  // При единственной вкладке обёртка не нужна: заголовок над одной панелью
  // ничего не разделяет.
  const renderDynamics = (patientId, type) => {
    const tabs = dynamicsTabs(patientId, type);
    if (tabs.length === 1) return tabs[0].children;
    return <Tabs size="small" items={tabs} />;
  };

  // Kappa source (validation): normalize dsEntityInfo into the same state
  // shapes the local API produces, then the shared render handles it.
  useEffect(() => {
    if (kappaEntityInfo) {
      const { volumeReports: v, lobarReports: l, lesionStatsReports: s, mcdonaldReports: m } =
        normalizeKappaEntity(kappaEntityInfo);
      setVolumeReports(v);
      setLobarReports(l);
      setLesionStatsReports(s);
      setMcdonaldReports(m);
      setLoaded(true);
    }
  }, [kappaEntityInfo]);

  // Reset stale LOCAL data when runId changes. NIfTIViewer stays mounted between
  // pipeline runs (visibility via prop, not conditional render), so this component
  // would keep loaded=true from the previous run and never re-fetch.
  //
  // IMPORTANT: dependency is [runId] only, NOT [kappaEntityInfo].
  // The Kappa effect above also depends on kappaEntityInfo and is declared first.
  // React fires effects in declaration order within the same render. If this reset
  // effect also listed kappaEntityInfo, it would fire AFTER the Kappa effect on
  // every kappaEntityInfo change and silently undo the Kappa data — leaving the
  // validation report blank.
  useEffect(() => {
    if (!kappaEntityInfo) {
      setLoaded(false);
      setVolumeReports([]);
      setLobarReports([]);
      setLesionStatsReports([]);
      setMcdonaldReports([]);
      setPatientMap({});
      setError(null);
    }
  }, [runId]); // eslint-disable-line react-hooks/exhaustive-deps

  // Local source (run/history): fetch report files by runId.
  // The !loaded guard is kept but the reset above ensures it fires on source change.
  useEffect(() => {
    if (!kappaEntityInfo && autoLoad && runId && !loaded) {
      fetchAllData();
    }
  }, [autoLoad, runId, kappaEntityInfo, loaded]);

  useEffect(() => {
    if (!autoLoad || !localGbmRun) return;
    let active = true;
    let timer;
    const fetchMgmt = async () => {
      try {
        const { reports, pending } = await getMgmtReports(localGbmRun);
        if (!active) return;
        setMgmtResult({ runId: localGbmRun, reports: sortByPatientSession(reports).filter(formatMgmtReport) });
        if (pending) timer = setTimeout(fetchMgmt, 5000);
      } catch {
        // Stage 09 is opt-in. The absence of a report is normal.
        if (active) setMgmtResult({ runId: localGbmRun, reports: NO_REPORTS });
      }
    };
    fetchMgmt();
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [autoLoad, localGbmRun]);

  // Expose the de-duplicated patient list to the parent (e.g. ClinicalReport's
  // dropdown), derived from whichever report array is authoritative for this
  // lesion type — no separate fetch needed.
  useEffect(() => {
    if (!onPatientsChange) return;
    const source = lesionType === 'multiple_sclerosis'
      ? lesionStatsReports : [...volumeReports, ...mgmtReports];
    const seen = new Set();
    const patients = [];
    for (const item of source) {
      if (!item.patient_id || seen.has(item.patient_id)) continue;
      seen.add(item.patient_id);
      patients.push({ patient_id: item.patient_id, original_id: patientMap[item.patient_id] ?? null });
    }
    onPatientsChange(patients);
  }, [volumeReports, lesionStatsReports, mgmtReports, patientMap, lesionType, onPatientsChange]);

  const fetchAllData = async () => {
    setLoading(true);
    setError(null);
    try {
      // Real-patient map for the clinical view (best-effort — absence just
      // means we fall back to showing the BIDS id alone).
      getPatientMap(runId)
        .then((res) => setPatientMap(res.patient_map || {}))
        .catch(() => setPatientMap({}));

      const fetches = [
        getVolumeReports(runId).catch(() => ({ reports: [] })),
        getLobarReports(runId).catch(() => ({ reports: [] })),
      ];
      if (lesionType === 'multiple_sclerosis') {
        fetches.push(getLesionStatsReports(runId).catch(() => ({ reports: [] })));
        fetches.push(getMcdonaldReports(runId).catch(() => ({ reports: [] })));
      }
      const results = await Promise.all(fetches);
      setVolumeReports(sortByPatientSession(results[0].reports));
      setLobarReports(results[1].reports || []);
      if (lesionType === 'multiple_sclerosis') {
        setLesionStatsReports(sortByPatientSession(results[2]?.reports));
        setMcdonaldReports(sortByPatientSession(results[3]?.reports));
      }
      setLoaded(true);
    } catch (err) {
      console.error('Ошибка загрузки отчёта:', err);
      setError('Не удалось загрузить данные');
    } finally {
      setLoading(false);
    }
  };

  /**
   * Парсинг текстового отчёта об объёмах
   */
  const parseVolumeReport = (reportText) => {
    const lines = reportText.split('\n');
    const classes = [];

    for (const line of lines) {
      const classMatch = line.match(/^\s+(\d)\.\s+(.+?)\s{2,}(\d+)\s+([\d.]+)\s+([\d.]+)/);
      if (classMatch) {
        const label = parseInt(classMatch[1]);
        classes.push({
          key: label,
          label,
          name: LABEL_NAMES[label] || classMatch[2].trim(),
          voxel_count: parseInt(classMatch[3]),
          volume_mm3: parseFloat(classMatch[4]),
          volume_cm3: parseFloat(classMatch[5]),
        });
      }
    }

    return classes;
  };

  /**
   * Вычисление клинических объёмов из классов
   */
  const computeClinical = (classes) => {
    const get = (label) => classes.find(c => c.label === label) || { volume_cm3: 0, volume_mm3: 0, voxel_count: 0 };
    
    const et = get(4);
    const ncr = get(1);
    const net = get(3);
    const ed = get(2);

    return {
      ce_positive: { ...et, name: 'Контраст-позитивная часть (CE+)' },
      ce_negative: {
        name: 'Контраст-негативная часть (CE−)',
        voxel_count: ncr.voxel_count + net.voxel_count,
        volume_mm3: ncr.volume_mm3 + net.volume_mm3,
        volume_cm3: +(ncr.volume_cm3 + net.volume_cm3).toFixed(4),
      },
      tumor_core: {
        name: 'Суммарный объём опухоли',
        voxel_count: et.voxel_count + ncr.voxel_count + net.voxel_count,
        volume_mm3: et.volume_mm3 + ncr.volume_mm3 + net.volume_mm3,
        volume_cm3: +(et.volume_cm3 + ncr.volume_cm3 + net.volume_cm3).toFixed(4),
      },
      edema: { ...ed, name: 'Перитуморальный отёк' },
    };
  };

  const clinicalColumns = [
    {
      title: 'Показатель',
      dataIndex: 'name',
      key: 'name',
      width: 280,
      render: (text, record) => (
        <Space>
          <div style={{
            width: 12, height: 12, borderRadius: 2,
            backgroundColor: record.color,
            border: '1px solid rgba(0,0,0,0.1)',
          }} />
          <span style={{ fontWeight: record.bold ? 600 : 400 }}>{text}</span>
        </Space>
      ),
    },
    {
      title: 'Объём (см³)',
      dataIndex: 'volume_cm3',
      key: 'cm3',
      width: 120,
      align: 'right',
      render: (val, record) => (
        <span style={{ fontWeight: record.bold ? 600 : 400 }}>{val.toFixed(3)}</span>
      ),
    },
    {
      title: 'Объём (мм³)',
      dataIndex: 'volume_mm3',
      key: 'mm3',
      width: 120,
      align: 'right',
      render: (val) => val.toFixed(2),
    },
    {
      title: 'Воксели',
      dataIndex: 'voxel_count',
      key: 'voxels',
      width: 100,
      align: 'right',
      render: (val) => val.toLocaleString(),
    },
  ];

  const getClinicalTableData = (clinical) => [
    { key: 'ce_pos',   ...clinical.ce_positive, color: '#ff4d4f' },
    { key: 'ce_neg',   ...clinical.ce_negative, color: '#faad14' },
    { key: 'tumor',    ...clinical.tumor_core,   color: '#1890ff', bold: true },
    { key: 'edema',    ...clinical.edema,         color: '#52c41a' },
  ];

  const classColumns = [
    {
      title: 'Класс сегментации',
      dataIndex: 'name',
      key: 'name',
      width: 280,
      render: (text, record) => (
        <Space>
          <div style={{
            width: 12, height: 12, borderRadius: 2,
            backgroundColor: record.color,
            border: '1px solid rgba(0,0,0,0.1)',
          }} />
          <span>{text}</span>
        </Space>
      ),
    },
    {
      title: 'Объём (см³)',
      dataIndex: 'volume_cm3',
      key: 'cm3',
      width: 120,
      align: 'right',
      render: (val) => val.toFixed(4),
    },
    {
      title: 'Объём (мм³)',
      dataIndex: 'volume_mm3',
      key: 'mm3',
      width: 120,
      align: 'right',
      render: (val) => val.toFixed(2),
    },
    {
      title: 'Воксели',
      dataIndex: 'voxel_count',
      key: 'voxels',
      width: 100,
      align: 'right',
      render: (val) => val.toLocaleString(),
    },
  ];

  const classColors = {
    1: '#52c41a',
    2: '#faad14',
    3: '#faad14',
    4: '#ff4d4f',
  };

  const lobarColumns = [
    {
      title: 'Доля мозга',
      dataIndex: 'name_ru',
      key: 'name',
      width: 180,
      render: (text, record) => (
        <Space>
          <div style={{
            width: 12, height: 12, borderRadius: 2,
            backgroundColor: record.color,
            border: '1px solid rgba(0,0,0,0.1)',
          }} />
          <span>{text}</span>
        </Space>
      ),
    },
    {
      title: 'Объём (см³)',
      dataIndex: 'total_volume_cm3',
      key: 'volume',
      width: 110,
      align: 'right',
      render: (val) => val.toFixed(3),
      defaultSortOrder: 'descend',
      sorter: (a, b) => a.total_volume_cm3 - b.total_volume_cm3,
    },
    {
      title: '% поражения',
      dataIndex: 'percent_of_lesion',
      key: 'percent',
      width: 110,
      align: 'right',
      render: (val) => (
        <Tag color={val > 30 ? 'red' : val > 10 ? 'orange' : 'blue'}>
          {val.toFixed(1)}%
        </Tag>
      ),
    },
    {
      title: 'CE+',
      key: 'et',
      width: 80,
      align: 'right',
      render: (_, record) => {
        const cls = record.classes?.['4'];
        return cls ? cls.volume_cm3.toFixed(3) : '—';
      },
    },
    {
      title: 'CE−',
      key: 'ce_neg',
      width: 80,
      align: 'right',
      render: (_, record) => {
        const ncr = record.classes?.['1']?.volume_cm3 || 0;
        const net = record.classes?.['3']?.volume_cm3 || 0;
        const sum = ncr + net;
        return sum > 0 ? sum.toFixed(3) : '—';
      },
    },
    {
      title: 'Отёк',
      key: 'ed',
      width: 80,
      align: 'right',
      render: (_, record) => {
        const cls = record.classes?.['2'];
        return cls ? cls.volume_cm3.toFixed(3) : '—';
      },
    },
  ];

  const getLobarTableData = (report) => {
    if (!report?.lobes) return [];
    const live = new Map((lobePalette || []).map((entry) => [entry.key, entry.color]));
    return Object.entries(report.lobes).map(([key, lobe]) => ({
      key, ...lobe, color: live.get(key) || lobe.color,
    }));
  };

  const mcdonaldColumns = [
    {
      title: 'Зона',
      dataIndex: 'label',
      key: 'label',
      width: 220,
      render: (text, record) => (
        <Space>
          <div style={{
            width: 12, height: 12, borderRadius: 2,
            backgroundColor: record.color,
            border: '1px solid rgba(0,0,0,0.1)',
          }} />
          <span>{text}</span>
        </Space>
      ),
    },
    {
      title: 'Очагов',
      dataIndex: 'lesion_count',
      key: 'count',
      width: 100,
      align: 'right',
    },
    {
      title: 'Объём (см³)',
      dataIndex: 'total_volume_cm3',
      key: 'volume',
      width: 120,
      align: 'right',
      render: (val) => val.toFixed(3),
    },
  ];

  const getMcdonaldTableData = (report) => {
    if (!report?.zones) return [];
    return MCDONALD_ZONES.map(({ key, label, color }) => ({
      key,
      label,
      color,
      lesion_count: report.zones[key]?.lesion_count ?? 0,
      total_volume_cm3: report.zones[key]?.total_volume_cm3 ?? 0,
    }));
  };

  if (loading) {
    return (
      <div style={{ textAlign: 'center', padding: '40px 0' }}>
        <Spin size="large" />
        <p style={{ marginTop: 16 }}>Загрузка отчёта...</p>
      </div>
    );
  }

  if (error) {
    return <Alert description={error} type="error" showIcon style={{ marginBottom: 16 }} />;
  }

  if (!loaded || (lesionType !== 'multiple_sclerosis' && volumeReports.length === 0 && mgmtReports.length === 0)) {
    return null;
  }

  // Scope to the patient selected in NIfTIViewer's series dropdown, when
  // provided. Falsy selectedPatientId (e.g. the standalone ClinicalReport
  // modal, which has no dropdown) leaves the full run unfiltered — same
  // behavior as before this feature.
  const scopedVolumeReports = selectedPatientId
    ? volumeReports.filter((r) => r.patient_id === selectedPatientId)
    : volumeReports;
  const scopedLesionStatsReports = selectedPatientId
    ? lesionStatsReports.filter((r) => r.patient_id === selectedPatientId)
    : lesionStatsReports;

  // ===== MS RENDER PATH =====
  if (lesionType === 'multiple_sclerosis') {
    if (!loaded || lesionStatsReports.length === 0) return null;
    if (selectedPatientId && scopedLesionStatsReports.length === 0) {
      return (
        <Alert
          type="info"
          message="Отчёт для выбранного пациента пока недоступен"
          showIcon
        />
      );
    }
    return (
      <>
        {groupByPatient(scopedLesionStatsReports).map(([patientId, sessions]) => (
          <div key={patientId} style={{ marginBottom: 40 }}>
            {/* Patient header — once per patient. Clinical view shows the real
                patient; Kappa/expert view keeps patientMap empty and stays
                anonymous (variant A). */}
            <div style={{ marginBottom: 16 }}>
              {patientMap[patientId] && (
                <Tag color="blue">{patientMap[patientId]}</Tag>
              )}
              <Tag>{patientId}</Tag>
            </div>

            {sessions.map((stats, idx) => {
              const bands = countLesionBands(stats.lesion_volumes_cm3);
              const perLesionRows = (stats.lesion_volumes_cm3 || []).map((v, i) => ({
                key: i, n: i + 1, cm3: v,
              }));
              return (
                <div key={idx} style={{ marginBottom: 32 }}>
                  <div style={{ marginBottom: 16 }}>
                    <Tag>{stats.session_id}</Tag>
                  </div>

                  {/* Очаговая нагрузка */}
              <Divider orientation="left" style={{ fontSize: 14 }}>
                <Space><MedicineBoxOutlined /> Очаговая нагрузка</Space>
              </Divider>
              <Row gutter={32} style={{ marginBottom: 16 }}>
                <Col>
                  <Statistic title="Количество очагов" value={stats.lesion_count}
                    valueStyle={{ color: '#1890ff' }} />
                </Col>
                <Col>
                  <Statistic title="Суммарный объём поражения" value={stats.total_volume_cm3}
                    precision={3} suffix="см³" valueStyle={{ color: '#52c41a' }} />
                </Col>
                <Col>
                  <Statistic title="Средний объём очага" value={stats.mean_lesion_volume_cm3}
                    precision={3} suffix="см³" />
                </Col>
              </Row>

              {/* Характер поражения */}
              <Divider orientation="left" style={{ fontSize: 14 }}>
                <Space><ExperimentOutlined /> Характер поражения</Space>
              </Divider>
              <Row gutter={12} style={{ marginBottom: 16, maxWidth: 460 }}>
                {bands.map((b) => (
                  <Col span={8} key={b.key}>
                    <div style={{
                      textAlign: 'center', background: b.bg, border: `1px solid ${b.border}`,
                      borderRadius: 6, padding: '10px 4px',
                    }}>
                      <div style={{ fontSize: 22, fontWeight: 700, color: b.color }}>{b.count}</div>
                      <div style={{ fontSize: 11, color: '#888' }}>{b.label}</div>
                    </div>
                  </Col>
                ))}
              </Row>

              {/* Объёмы всех очагов — свёрнуто, для протокола */}
              <Collapse ghost style={{ marginBottom: 8 }} items={[{
                key: 'lesions',
                label: `Объёмы всех очагов (${perLesionRows.length}) — для протокола`,
                children: (
                  <Table
                    columns={[
                      { title: '№', dataIndex: 'n', key: 'n', width: 60 },
                      { title: 'Объём (см³)', dataIndex: 'cm3', key: 'cm3', align: 'right',
                        render: (v) => v.toFixed(4) },
                    ]}
                    dataSource={perLesionRows}
                    pagination={false}
                    size="small"
                    bordered
                    scroll={{ y: 220 }}
                    style={{ maxWidth: 300 }}
                  />
                ),
              }]} />

              {/* Локализация очагов (McDonald) */}
              {(() => {
                const mcdonald = mcdonaldReports.find(
                  mr => mr.patient_id === stats.patient_id && mr.session_id === stats.session_id
                );
                if (!mcdonald) return null;
                return (
                  <>
                    <Divider orientation="left" style={{ fontSize: 14 }}>
                      <Space><EnvironmentOutlined /> Локализация очагов (McDonald)</Space>
                    </Divider>
                    <Table
                      columns={mcdonaldColumns}
                      dataSource={getMcdonaldTableData(mcdonald)}
                      pagination={false}
                      size="small"
                      bordered
                      style={{ marginBottom: 12, maxWidth: 500 }}
                    />
                    <Tag color="default" style={{ marginBottom: 16 }}>
                      Спинной мозг: классификация не поддерживается в этой версии
                    </Tag>
                  </>
                );
              })()}
                </div>
              );
            })}

            {/* Динамика между сессиями — один таймлайн на пациента (не на сессию). */}
            <Divider orientation="left" style={{ fontSize: 14 }}>
              <Space>📈 Динамика между сессиями</Space>
            </Divider>
            {renderDynamics(patientId, 'multiple_sclerosis')}
          </div>
        ))}
      </>
    );
  }

  // ===== GLIO RENDER PATH =====
  const mgmtBySession = new Map(
    mgmtReports.filter((r) => !selectedPatientId || r.patient_id === selectedPatientId)
      .map((r) => [sessionKey(r), r]),
  );
  const volumeSessions = new Set(scopedVolumeReports.map(sessionKey));
  if (selectedPatientId && scopedVolumeReports.length === 0 && mgmtBySession.size === 0) {
    return (
      <Alert
        type="info"
        message="Отчёт для выбранного пациента пока недоступен"
        showIcon
      />
    );
  }
  return (
    <>
      {scopedVolumeReports.map((report, idx) => {
        // Kappa source provides structured classes; local source has report_text.
        const classes = report.classes || parseVolumeReport(report.report_text || '');
        const clinical = computeClinical(classes);
        const lobar = lobarReports.find(
          lr => lr.patient_id === report.patient_id && lr.session_id === report.session_id
        );

        return (
          <div key={idx} style={{ marginBottom: 32 }}>
            <div style={{ marginBottom: 16 }}>
              {patientMap[report.patient_id] && (
                <Tag color="blue">{patientMap[report.patient_id]}</Tag>
              )}
              <Tag>{report.patient_id}</Tag>
              <Tag>{report.session_id}</Tag>
            </div>

            <MgmtReportBlock report={mgmtBySession.get(sessionKey(report))} />

            {/* ===== СЕКЦИЯ 1: Клинические объёмы ===== */}
            <Divider orientation="left" style={{ fontSize: 14 }}>
              <Space><MedicineBoxOutlined /> Объёмы поражения</Space>
            </Divider>

            <Row gutter={32} style={{ marginBottom: 16 }}>
              <Col>
                <Statistic
                  title="Суммарная опухоль"
                  value={clinical.tumor_core.volume_cm3}
                  precision={3}
                  suffix="см³"
                  valueStyle={{ color: '#1890ff' }}
                />
              </Col>
              <Col>
                <Statistic
                  title="CE+ (активная)"
                  value={clinical.ce_positive.volume_cm3}
                  precision={3}
                  suffix="см³"
                  valueStyle={{ color: '#ff4d4f' }}
                />
              </Col>
              <Col>
                <Statistic
                  title="CE− (неактивная)"
                  value={clinical.ce_negative.volume_cm3}
                  precision={3}
                  suffix="см³"
                  valueStyle={{ color: '#faad14' }}
                />
              </Col>
              <Col>
                <Statistic
                  title="Перитуморальный отёк"
                  value={clinical.edema.volume_cm3}
                  precision={3}
                  suffix="см³"
                  valueStyle={{ color: '#52c41a' }}
                />
              </Col>
            </Row>

            <Table
              columns={clinicalColumns}
              dataSource={getClinicalTableData(clinical)}
              pagination={false}
              size="small"
              bordered
              style={{ marginBottom: 24 }}
            />

            {/* ===== СЕКЦИЯ 2: По классам ===== */}
            <Divider orientation="left" style={{ fontSize: 14 }}>
              <Space><ExperimentOutlined /> Детализация по классам</Space>
            </Divider>

            <Table
              columns={classColumns}
              dataSource={classes.map(c => ({ ...c, color: classColors[c.label] || '#ccc' }))}
              pagination={false}
              size="small"
              bordered
              style={{ marginBottom: 24 }}
            />

            {/* ===== СЕКЦИЯ 3: Локализация ===== */}
            {lobar && (
              <>
                <Divider orientation="left" style={{ fontSize: 14 }}>
                  <Space><EnvironmentOutlined /> Анатомическая локализация</Space>
                </Divider>

                <Row gutter={32} style={{ marginBottom: 16 }}>
                  <Col>
                    <Statistic
                      title="Общий объём поражения"
                      value={lobar.total_lesion_volume_cm3}
                      precision={3}
                      suffix="см³"
                    />
                  </Col>
                  <Col>
                    <Statistic
                      title="Затронуто долей"
                      value={Object.keys(lobar.lobes).length}
                      suffix="из 6"
                    />
                  </Col>
                  <Col>
                    <span style={{ color: '#999', fontSize: 12 }}>
                      <Tag color="geekblue">{lobar.atlas_name}</Tag>
                    </span>
                  </Col>
                </Row>

                <Table
                  columns={lobarColumns}
                  dataSource={getLobarTableData(lobar)}
                  pagination={false}
                  size="small"
                  bordered
                  summary={() => {
                    const data = getLobarTableData(lobar);
                    const totalVol = data.reduce((s, r) => s + r.total_volume_cm3, 0);
                    const totalPct = data.reduce((s, r) => s + r.percent_of_lesion, 0);
                    const uncovered = lobar.total_lesion_volume_cm3 - totalVol;
                    return (
                      <>
                        <Table.Summary.Row>
                          <Table.Summary.Cell index={0}>
                            <strong>Итого (в зонах атласа)</strong>
                          </Table.Summary.Cell>
                          <Table.Summary.Cell index={1} align="right">
                            <strong>{totalVol.toFixed(3)}</strong>
                          </Table.Summary.Cell>
                          <Table.Summary.Cell index={2} align="right">
                            <strong>{totalPct.toFixed(1)}%</strong>
                          </Table.Summary.Cell>
                          <Table.Summary.Cell index={3} colSpan={3} />
                        </Table.Summary.Row>
                        {uncovered > 0.001 && (
                          <Table.Summary.Row>
                            <Table.Summary.Cell index={0}>
                              <Tooltip title="Воксели поражения вне кортикальных зон атласа (белое вещество, подкорковые структуры)">
                                <span style={{ color: '#999' }}>Вне зон атласа</span>
                              </Tooltip>
                            </Table.Summary.Cell>
                            <Table.Summary.Cell index={1} align="right">
                              <span style={{ color: '#999' }}>{uncovered.toFixed(3)}</span>
                            </Table.Summary.Cell>
                            <Table.Summary.Cell index={2} align="right">
                              <span style={{ color: '#999' }}>{(100 - totalPct).toFixed(1)}%</span>
                            </Table.Summary.Cell>
                            <Table.Summary.Cell index={3} colSpan={3} />
                          </Table.Summary.Row>
                        )}
                      </>
                    );
                  }}
                />
              </>
            )}

            {/* Примечание */}
            <div style={{
              marginTop: 20,
              padding: '10px 14px',
              background: '#fafafa',
              borderRadius: 4,
              border: '1px solid #f0f0f0',
              fontSize: 12,
              color: '#888',
              lineHeight: 1.6,
            }}>
              Результаты анатомической локализации носят ориентировочный характер.
              Границы долей определены по популяционному атласу Harvard-Oxford
              и могут не учитывать индивидуальные особенности и масс-эффект опухоли.
              CE+ — контраст-позитивная часть опухоли (усиливающаяся при контрастировании, label&nbsp;4).
              CE− — контраст-негативная часть (некротическое ядро + неусиливающаяся опухоль, labels&nbsp;1+3).
            </div>
          </div>
        );
      })}

      {[...mgmtBySession].filter(([key]) => !volumeSessions.has(key)).map(([key, report]) => (
        <div key={key} style={{ marginBottom: 32 }}>
          <div style={{ marginBottom: 16 }}>
            {patientMap[report.patient_id] && <Tag color="blue">{patientMap[report.patient_id]}</Tag>}
            <Tag>{report.patient_id}</Tag>
            <Tag>{report.session_id}</Tag>
          </div>
          <MgmtReportBlock report={report} />
        </div>
      ))}

      {/* Динамика между сессиями (ПМИ, таблица 13). Таймлайн один на
          ПАЦИЕНТА, а не на сессию, поэтому стоит после перебора отчётов, а не
          внутри него. У пациента с одной сессией компонент не рисует ничего —
          сравнивать не с чем.

          Тип поражения передаём настоящий, а не зашитый: у глио динамика
          считается по объёмам целиком (`/volume-diff`), у РС —
          сопоставлением отдельных очагов (`/diff`), и выбор эндпоинта внутри
          компонента зависит от этого значения. В ветке РС выше тип указан
          строкой, здесь берём проп — иначе блока для глио не появилось бы
          вовсе, что и было до правки. */}
      {[...new Set(scopedVolumeReports.map((r) => r.patient_id))].map((patientId) => (
        <div key={`dynamics-${patientId}`} style={{ marginTop: 16 }}>
          <Divider orientation="left" style={{ fontSize: 14 }}>
            <Space>📈 Динамика между сессиями</Space>
          </Divider>
          {renderDynamics(patientId, lesionType)}
        </div>
      ))}
    </>
  );
};

export default ClinicalReportContent;