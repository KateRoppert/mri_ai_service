// @vitest-environment jsdom
/**
 * Просмотрщик монтируется и доходит до панели долей.
 *
 * Заведён после того, как в main уехал компонент с <Tooltip> без импорта:
 * React падал на рендере, дерево размонтировалось, вместо просмотрщика был
 * белый экран. Ни сборка Vite, ни линтер того состава этого не видели.
 *
 * ВАЖНО, КАК УСТРОЕН ЭТОТ ТЕСТ. Падающий JSX сидел за `showAtlas`, поэтому
 * обычный тест «отрендерилось и ладно» прошёл бы мимо: до той ветки он не
 * доходит. Тест обязан НАЖАТЬ «Показать доли» и дождаться панели — только
 * тогда он покрывает ту ошибку.
 *
 * Статически тот же класс закрыт правилом react/jsx-no-undef, и оно сильнее:
 * ловит во всех ветках, не добираясь до них. Этот тест ловит шире — любое
 * падение на пути к панели долей, — но только на пройденном пути.
 */
import { cleanup, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('@niivue/niivue', () => {
  class FakeNiivue {
    constructor() {
      this.volumes = [];
      this.opts = {};
      this.scene = { crosshairPos: [0.5, 0.5, 0.5] };
      this.sliceTypeMultiplanar = 3;
    }

    // Компонент ждёт `nv.canvas === canvasRef.current` и без этого через
    // секунду сдаётся с ошибкой инициализации: сцена не догружается, а
    // выбранного файла не появляется вовсе. Заглушка обязана это повторить.
    attachToCanvas(canvas) { this.canvas = canvas; }
    addColormap() {}
    drawScene() {}
    updateGLVolume() {}
    setSliceType() {}
    setScale() {}
    setOpacity() {}
    closeDrawing() {}
    canvasPos2frac() { return [0.5, 0.5, 0.5]; }
    addVolume(volume) { this.volumes.push(volume); }
    removeVolume(volume) { this.volumes = this.volumes.filter((v) => v !== volume); }
    removeVolumeByIndex(index) { this.volumes.splice(index, 1); }
    setVolume() {}
    async loadVolumes(list) { this.volumes = [...list]; }
  }

  const fakeImage = (name) => ({
    name,
    img: new Int16Array([0, 1, 2]),
    setColormapLabel() {},
    opacity: 1,
  });

  return {
    Niivue: FakeNiivue,
    NVImage: { loadFromUrl: async ({ name }) => fakeImage(name) },
  };
});

// Просмотрщик тянет ClinicalReportContent, тот — свои вызовы API. Поэтому
// перечислять экспорты вручную нельзя: забытый превращается в падение на
// монтировании, то есть тест сообщал бы не о том. Берём настоящий модуль и
// подменяем только нужное — ни один вызов не уходит в сеть, потому что
// axios в jsdom всё равно некуда ходить, а используемые нами замоканы.
vi.mock('../services/api', async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    getNIfTIFiles: vi.fn(),
    getNIfTIFileUrl: (runId, kind, name) => `/api/${runId}/${kind}/${name}`,
    getLobarAtlasUrl: () => '/api/lobar-atlas/run-1',
    getLobarPalette: vi.fn(),
    getLesionByLobeUrl: () => '/api/lesion-by-lobe/run-1',
    getEntityRunInfo: vi.fn(),
    getActiveSegmentationModel: vi.fn(),
    getPipelineStatus: vi.fn(),
    getMsTrackingConfig: vi.fn(),
    getVolumeReports: vi.fn(),
    getLobarReports: vi.fn(),
    getLesionStatsReports: vi.fn(),
    getMcdonaldReports: vi.fn(),
    getPatientMap: vi.fn(),
    getMgmtReports: vi.fn(),
    runMgmtReport: vi.fn(),
  };
});

vi.mock('../services/viewerVolumes', () => ({
  replaceViewerVolumes: vi.fn(async (viewer, names, load) => {
    viewer.volumes = [];
    for (const name of names) viewer.addVolume(await load(name));
    return true;
  }),
}));

const api = await import('../services/api');
const { default: NIfTIViewer } = await import('./NIfTIViewer');

const FILE = {
  filename: 'sub-001_ses-001_t1c.nii.gz',
  patient_id: 'sub-001',
  session_id: 'ses-001',
  modality: 't1c',
  mask_filename: 'sub-001_ses-001_t1c_segmask.nii.gz',
  mask_url: '/api/mask',
  image_url: '/api/image',
  lobar_report: {
    lobes: {
      temporal: { total_volume_cm3: 1.38, percent_of_lesion: 67.3 },
      frontal: { total_volume_cm3: 0, percent_of_lesion: 0 },
    },
  },
};

const PALETTE = [
  { index: 1, key: 'frontal', name_ru: 'Лобная доля', color: '#a93772' },
  { index: 2, key: 'temporal', name_ru: 'Височная доля', color: '#137f1f' },
];

describe('NIfTIViewer: монтирование и панель долей', () => {
  beforeEach(() => {
    api.getNIfTIFiles.mockResolvedValue({ files: [FILE] });
    api.getLobarPalette.mockResolvedValue(PALETTE);
    api.getActiveSegmentationModel.mockResolvedValue(null);
    api.getPipelineStatus.mockResolvedValue({ status: 'completed' });
    api.getEntityRunInfo.mockResolvedValue(null);
    api.getMsTrackingConfig.mockResolvedValue({ enabled: false, comparison_mode: false });
    api.getVolumeReports.mockResolvedValue([]);
    api.getLobarReports.mockResolvedValue([]);
    api.getLesionStatsReports.mockResolvedValue([]);
    api.getMcdonaldReports.mockResolvedValue([]);
    api.getPatientMap.mockResolvedValue({});
    api.getMgmtReports.mockResolvedValue({ reports: [], jobs: {}, pending: false });
    api.runMgmtReport.mockResolvedValue({ state: 'running', report: null });
    // Том атласа компонент тянет глобальным fetch по относительному пути.
    // В jsdom идти некуда, а содержимое всё равно уходит в подставной
    // NVImage — отдаём пустой буфер.
    vi.stubGlobal('fetch', vi.fn(async () => ({
      ok: true,
      arrayBuffer: async () => new ArrayBuffer(8),
      json: async () => ({}),
    })));
  });

  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
    vi.clearAllMocks();
  });

  it('монтируется и показывает снимок без падения', async () => {
    render(<NIfTIViewer visible runId="run-1" lesionType="glioblastoma" />);

    await waitFor(() => expect(api.getNIfTIFiles).toHaveBeenCalled());
    expect(screen.getByText(/Показать доли|Скрыть доли/)).toBeTruthy();
  });

  it('привязывает кнопку MGMT к пациенту и сессии выбранного снимка', async () => {
    render(<NIfTIViewer visible runId="run-1" lesionType="glioblastoma" />);

    // Ждём именно кнопку, а не список файлов: сцена догружается позже, а до
    // неё выбранного снимка нет и привязывать результат не к чему.
    await userEvent.click(await screen.findByRole('button', { name: /MGMT статус/ }));

    expect(api.runMgmtReport).toHaveBeenCalledWith('run-1', 'sub-001', 'ses-001');
  });

  it('не спрашивает состояние MGMT дважды, хотя кнопок две', async () => {
    // Состояние поднято в просмотрщик и передано в отчёт пропом. Второй
    // запрос означал бы два независимых состояния, которые разойдутся.
    render(<NIfTIViewer visible runId="run-1" lesionType="glioblastoma" />);
    await screen.findByRole('button', { name: /MGMT статус/ });

    expect(api.getMgmtReports).toHaveBeenCalledTimes(1);
  });

  it('не предлагает MGMT для рассеянного склероза', async () => {
    render(<NIfTIViewer visible runId="run-1" lesionType="multiple_sclerosis" />);
    await waitFor(() => expect(api.getNIfTIFiles).toHaveBeenCalled());

    expect(screen.queryByRole('button', { name: /MGMT статус/ })).toBeNull();
    expect(api.getMgmtReports).not.toHaveBeenCalled();
  });

  it('раскрывает панель долей по кнопке — путь, на котором дважды уезжал белый экран', async () => {
    render(<NIfTIViewer visible runId="run-1" lesionType="glioblastoma" />);
    // «Поражение по долям» появляется только с выбранным снимком — ждём её
    // как признак догруженной сцены: до этого «Показать доли» заблокирована,
    // и клик по ней ничего бы не открыл.
    await screen.findByRole('button', { name: /Поражение по долям/ });

    await userEvent.click(screen.getByRole('button', { name: /Показать доли/ }));

    expect(await screen.findByText('Только затронутые')).toBeTruthy();
    expect(screen.getByText('Височная доля')).toBeTruthy();
  });

  // ПОЧЕМУ ЭТОТ ТЕСТ ВСЁ-ТАКИ ЗДЕСЬ.
  //
  // Раньше его тут не было: под jsdom с подставным NiiVue сцена не
  // догружалась, «Показать доли» оставалась заблокированной, и довести её до
  // клика оснасткой теста не получалось. Причина оказалась в самой заглушке —
  // `attachToCanvas` не запоминал холст, компонент секунду ждал совпадения
  // `nv.canvas === canvasRef.current` и сдавался с ошибкой инициализации.
  // Одна строка в заглушке — и путь проходится целиком.
  //
  // Тест того стоит: падавший <Tooltip> сидел за `showAtlas`, то есть
  // «отрендерилось и ладно» прошло бы мимо. Статически тот же класс закрыт
  // правилом react/jsx-no-undef, и оно сильнее — ловит во всех ветках, не
  // добираясь до них. Этот проход ловит шире: любое падение на пути к панели
  // долей, включая то, что линтер увидеть не может.
});
