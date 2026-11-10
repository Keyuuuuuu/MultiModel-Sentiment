const replay = document.getElementById('f007-full-replay');
const find = id => replay.querySelector('#' + id);
const video = find('f007-video');
const audio = find('f007-full-audio');
const play = find('f007-play');
const playhead = find('f007-full-time');
const evidence = JSON.parse(find('f007-full-evidence').textContent);
const duration = evidence.duration_s;
const modelCrop = evidence.model_crop_s;
const sync = (time, notify) => replay.dispatchEvent(new CustomEvent('f007:full-position', {detail: {time, notify}}));
const requestSave = () => replay.dispatchEvent(new CustomEvent('f007:save-full'));
const clampFull = value => Math.max(0, Math.min(duration, Number.isFinite(value) ? value : 0));
const ready = () => audio.readyState >= 1 && video.readyState >= 2 && !audio.error && !video.error;
let desired = 0;
let videoPlayRequest = 0;
let animation = 0;
let lastPaint = 0;
let scrubPointer = null;
let activeAnchor;
let selectedAnchor;
const anchorButtons = new Map();

function makeMark(track, start, end, kind) {
  const mark = document.createElement('span');
  mark.className = 'f007-track-' + kind;
  mark.style.left = `${start / duration * 100}%`;
  if (end !== null) mark.style.width = `${(end - start) / duration * 100}%`;
  track.append(mark);
}

function describeAnchor(time) {
  const row = evidence.anchors.find(item => time >= item.start_s && time < item.end_s);
  const visible = row ?? selectedAnchor;
  if (visible === activeAnchor && find('f007-anchor-detail').textContent) return;
  activeAnchor = visible;
  anchorButtons.forEach((button, id) => button.setAttribute('aria-pressed', String(visible?.id === id)));
  find('f007-anchor-detail').textContent = visible
    ? `${visible.start_s.toFixed(3)}–${visible.end_s.toFixed(3)} s · ${visible.label} · ${visible.status === 'candidate' ? '候选' : '未能确认'}。${visible.summary_zh}`
    : '选择观察点可查看原片帧和发音标注的对应。';
}

for (const anchor of evidence.anchors) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'btn btn-ghost';
  button.dataset.anchor = anchor.id;
  button.dataset.timeS = String(anchor.seek_s);
  button.dataset.status = anchor.status;
  button.setAttribute('aria-pressed', 'false');
  button.textContent = `${anchor.status === 'candidate' ? '●' : '▰'} ${anchor.label} · ${anchor.seek_s.toFixed(2)} s`;
  button.addEventListener('click', () => {
    if (!ready()) return;
    audio.pause();
    selectedAnchor = anchor;
    seek(anchor.seek_s);
    requestSave();
  });
  find('f007-anchors').append(button);
  anchorButtons.set(anchor.id, button);
  if (anchor.status === 'candidate') makeMark(find('f007-anchor-track'), anchor.seek_s, null, anchor.status);
  else makeMark(find('f007-anchor-track'), anchor.start_s, anchor.end_s, anchor.status);
}
makeMark(find('f007-model-track'), modelCrop[0], modelCrop[1], 'model');

function updateControls() {
  play.disabled = playhead.disabled = !ready();
  const label = audio.paused ? (audio.ended ? '重播原声与画面' : '播放原声与画面') : '暂停';
  if (play.textContent !== label) play.textContent = label;
  const status = !ready() ? '正在加载' : audio.paused ? '完整原声 · 5.4575 s' : '播放中 · 完整原声';
  if (find('f007-player-status').textContent !== status) find('f007-player-status').textContent = status;
}

function seekVideo(time, force = false) {
  if (video.readyState < 1 || video.seeking) return;
  const target = Math.max(0, Math.min(time, video.duration));
  if (Math.abs(video.currentTime - target) > (force ? .0002 : .065)) video.currentTime = target;
}

function paint(time, notify = false) {
  desired = clampFull(time);
  if (scrubPointer === null && Number(playhead.value) !== desired) playhead.value = String(desired);
  find('f007-full-current').textContent = `${desired.toFixed(4)} / ${duration.toFixed(4)} s`;
  find('f007-source-time').textContent = `原片时标 ${(evidence.source_start_s + desired).toFixed(5)} s`;
  describeAnchor(desired);
  sync(desired, notify);
  seekVideo(desired, audio.paused || audio.seeking);
}

function seek(time) {
  const target = clampFull(time);
  audio.currentTime = target;
  paint(target, true);
}

function tick(stamp) {
  if (audio.paused) return;
  if (scrubPointer === null && stamp - lastPaint >= 42) {
    paint(audio.currentTime);
    lastPaint = stamp;
  }
  animation = requestAnimationFrame(tick);
}

async function startVideo() {
  const request = ++videoPlayRequest;
  seekVideo(audio.currentTime, true);
  try {
    await video.play();
    if (request !== videoPlayRequest && audio.paused) video.pause();
  } catch (error) {
    if (request !== videoPlayRequest) return;
    audio.pause();
    find('f007-fault').textContent = '画面播放未能开始。';
  }
  updateControls();
}

play.addEventListener('click', async () => {
  if (!audio.paused) {
    audio.pause();
    return;
  }
  find('f007-fault').textContent = '';
  if (audio.ended || audio.currentTime >= duration) seek(0);
  try {
    await audio.play();
  } catch (error) {
    find('f007-fault').textContent = '原录音播放未能开始。';
  }
});

playhead.addEventListener('input', () => {
  selectedAnchor = undefined;
  seek(Number(playhead.value));
});
function seekAtPointer(event) {
  const rect = playhead.getBoundingClientRect();
  const inset = 8;
  const time = clampFull((event.clientX - rect.left - inset) / Math.max(1, rect.width - 2 * inset) * duration);
  playhead.value = String(time);
  selectedAnchor = undefined;
  seek(time);
}

// Keep pointer scrubbing continuous across native media seeks and plot redraws.
// The range input keeps its native keyboard handling.
playhead.addEventListener('pointerdown', event => {
  if (!event.isPrimary || event.button !== 0 || playhead.disabled) return;
  event.preventDefault();
  scrubPointer = event.pointerId;
  playhead.focus({preventScroll: true});
  playhead.setPointerCapture(event.pointerId);
  seekAtPointer(event);
});
playhead.addEventListener('pointermove', event => {
  if (event.pointerId === scrubPointer) seekAtPointer(event);
});
playhead.addEventListener('pointerup', event => {
  if (event.pointerId !== scrubPointer) return;
  seekAtPointer(event);
  playhead.releasePointerCapture(event.pointerId);
});
playhead.addEventListener('lostpointercapture', event => {
  if (event.pointerId !== scrubPointer) return;
  scrubPointer = null;
  if (!audio.seeking) paint(audio.currentTime, true);
  requestSave();
});
playhead.addEventListener('change', requestSave);
audio.addEventListener('play', () => {
  startVideo();
  cancelAnimationFrame(animation);
  animation = requestAnimationFrame(tick);
  updateControls();
});
for (const name of ['pause', 'ended']) audio.addEventListener(name, () => {
  ++videoPlayRequest;
  cancelAnimationFrame(animation);
  video.pause();
  paint(audio.currentTime, true);
  updateControls();
  requestSave();
});
audio.addEventListener('waiting', () => {
  if (audio.paused) return;
  ++videoPlayRequest;
  video.pause();
  find('f007-player-status').textContent = '原声正在缓冲';
});
audio.addEventListener('playing', () => { if (video.paused && !audio.paused) startVideo(); });
audio.addEventListener('seeked', () => { if (scrubPointer === null) paint(audio.currentTime, true); });
video.addEventListener('loadedmetadata', () => seekVideo(desired, true));
video.addEventListener('seeked', () => seekVideo(desired, audio.paused));
for (const player of [video, audio]) {
  for (const name of ['loadedmetadata', 'loadeddata', 'canplay']) player.addEventListener(name, updateControls);
  player.addEventListener('error', () => {
    audio.pause();
    video.pause();
    find('f007-fault').textContent = player === video ? '无法读取原视频画面。' : '无法读取原录音。';
    updateControls();
  });
}

function restorePosition(saved) {
  const item = saved?.modelContent;
  if (item?.timeline !== 'F007-full-R1' || item?.sample_id !== evidence.sample_id) return;
  const position = clampFull(item.time_s);
  if (audio.readyState >= 1) seek(position);
  else audio.addEventListener('loadedmetadata', () => seek(position), {once: true});
}

if (evidence.audio_parts) {
  const decode = encoded => Uint8Array.from(atob(encoded), char => char.charCodeAt(0));
  const parts = evidence.audio_parts;
  const original = JSON.parse(payload.textContent).original_audio.audio_data_uri;
  const crop = decode(original.slice('data:audio/wav;base64,'.length)).subarray(parts.crop_data_offset, parts.crop_data_offset + parts.crop_data_bytes);
  const prefix = decode(parts.prefix);
  const suffix = decode(parts.suffix);
  if (crop.length !== parts.crop_data_bytes || prefix.length + crop.length + suffix.length !== evidence.audio_bytes) {
    throw Error('完整原录音的拼接长度不符');
  }
  audio.src = URL.createObjectURL(new Blob([prefix, crop, suffix], {type: 'audio/wav'}));
} else {
  audio.src = 'media/f007_full_original.wav';
}
window.addEventListener('pagehide', () => {
  audio.pause();
  video.pause();
});
paint(0);
restorePosition(window.openai?.widgetState);
window.addEventListener('openai:set_globals', e => restorePosition(e.detail?.globals?.widgetState));
updateControls();
