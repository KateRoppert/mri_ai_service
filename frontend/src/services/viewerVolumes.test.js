import { expect, test } from 'vitest';

import { replaceViewerVolumes } from './viewerVolumes.js';

function scene(...volumes) {
  return {
    volumes,
    removeVolume(volume) { this.volumes = this.volumes.filter((v) => v !== volume); },
    addVolume(volume) { this.volumes.push(volume); },
  };
}

test('a late scan cannot change the image/mask pair already committed by a newer load', async () => {
  const viewer = scene('old image', 'old mask', 'old contour');
  let latest = 1;
  let finishDownload;
  const pending = new Promise((resolve) => { finishDownload = resolve; });
  const stale = replaceViewerVolumes(
    viewer, ['A image', 'A mask'], async (name) => {
      await pending;
      return name;
    }, () => latest === 1,
  );
  latest = 2;
  const current = await replaceViewerVolumes(
    viewer, ['B image', 'B mask'], async (name) => name, () => latest === 2,
  );
  finishDownload();
  expect(await stale).toBe(false);
  expect(current).toBe(true);
  expect(viewer.volumes).toEqual(['B image', 'B mask']);
});

test('a failed mask download leaves the preceding self-consistent scene intact', async () => {
  const viewer = scene('old image', 'old mask');
  await expect(replaceViewerVolumes(
    viewer, ['new image', 'new mask'], async (name) => {
      if (name === 'new mask') throw new Error('mask unavailable');
      return name;
    }, () => true,
  )).rejects.toThrow(/mask unavailable/);
  expect(viewer.volumes).toEqual(['old image', 'old mask']);
});
