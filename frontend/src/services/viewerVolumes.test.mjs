import assert from 'node:assert/strict';
import test from 'node:test';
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
  assert.equal(await stale, false);
  assert.equal(current, true);
  assert.deepEqual(viewer.volumes, ['B image', 'B mask']);
});

test('a failed mask download leaves the preceding self-consistent scene intact', async () => {
  const viewer = scene('old image', 'old mask');
  await assert.rejects(replaceViewerVolumes(
    viewer, ['new image', 'new mask'], async (name) => {
      if (name === 'new mask') throw new Error('mask unavailable');
      return name;
    }, () => true,
  ), /mask unavailable/);
  assert.deepEqual(viewer.volumes, ['old image', 'old mask']);
});
