// NiiVue.loadVolumes clears the scene before downloading, then appends the
// downloads when done. Overlapping calls can append two different studies.
export async function replaceViewerVolumes(viewer, options, loadVolume, isCurrent) {
  const volumes = await Promise.all(options.map((option) => loadVolume(option)));
  if (!isCurrent()) return false;
  for (const volume of [...viewer.volumes].reverse()) viewer.removeVolume(volume);
  for (const volume of volumes) viewer.addVolume(volume);
  return true;
}
