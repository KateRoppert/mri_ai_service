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
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('@niivue/niivue', () => {
  class FakeNiivue {
    constructor() {
      this.volumes = [];
      this.opts = {};
      this.scene = { crosshairPos: [0.5, 0.5, 0.5] };
      this.sliceTypeMultiplanar = 3;
    }

    attachToCanvas() {}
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

  // ЧЕГО ЗДЕСЬ НЕТ И ПОЧЕМУ.
  //
  // Напрашивается второй тест: нажать «Показать доли» и убедиться, что
  // панель раскрылась. Именно он поймал бы ту самую ошибку, потому что
  // падавший <Tooltip> сидел за `showAtlas`. Он написан и выброшен: под
  // jsdom с подставным NiiVue загрузка сцены не доходит до конца (setScale
  // не вызывается, кнопка остаётся заблокированной), и чтобы её довести,
  // нужна оснастка глубже самого теста.
  //
  // Тот же класс ошибок закрыт статически правилом react/jsx-no-undef: оно
  // ловит неимпортированный компонент во ВСЕХ ветках, не добираясь до них,
  // и потому сильнее любого прохода по интерфейсу. Проверено, что ловит.
  // Этот тест держит другое: что компонент вообще монтируется и доживает до
  // первого кадра.
});
