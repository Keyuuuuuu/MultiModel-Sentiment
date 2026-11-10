const get = id => document.getElementById(id);
const data = JSON.parse(get('media-data').textContent);
const chooser = get('case-select');
const audio = get('media-audio');
const video = get('media-video');
const play = get('play');
const slider = get('media-time');
const classes = {ang:'愤怒', hap:'高兴', neu:'中性', sad:'悲伤'};
let selected;
let generation = 0;
let animation = 0;
let position = 0;
let scrubbing = null;

function primary() { return selected?.audio ? audio : selected?.video ? video : null; }
function limit(time) { return Math.max(0, Math.min(selected.duration_s, time)); }
function ready() {
  return Boolean(primary() && (!selected.audio || audio.readyState >= 1 && !audio.error) &&
    (!selected.video || video.readyState >= 2 && !video.error));
}

function updateButtons() {
  const main = primary();
  const available = ready();
  play.disabled = slider.disabled = !available;
  play.textContent = main?.paused === false ? '暂停' : main?.ended ? '重播' : '播放';
  get('player-status').textContent = !main ? '无可播放媒体' : !available ? '正在加载媒体' :
    main.paused ? `窗口长度 ${selected.duration_s.toFixed(5)} s` : '播放中';
}

function paint(time) {
  position = limit(time);
  if (scrubbing === null && Number(slider.value) !== position) slider.value = String(position);
  get('relative-time').textContent = `${position.toFixed(5)} / ${selected.duration_s.toFixed(5)} s`;
  get('source-time').textContent = selected.reference ?
    `源窗口时标 ${(selected.reference.seconds[0] + position).toFixed(5)} s` : '源窗口绝对时标待核验';
  const frame = get('frame-id');
  if (selected.video) {
    const {pts_ticks, first_ordinal, seconds_per_tick} = selected.video;
    const index = Math.max(0, pts_ticks.findLastIndex(tick => tick * seconds_per_tick <= position));
    frame.dataset.ordinal = String(first_ordinal + index);
    frame.textContent = `原片帧 ${frame.dataset.ordinal}`;
  } else {
    frame.dataset.ordinal = '';
    frame.textContent = '';
  }
}

function seekVideo(time, tolerance) {
  if (selected.video && video.readyState >= 1 && !video.seeking) {
    const target = Math.min(time, video.duration);
    if (Math.abs(video.currentTime - target) > tolerance) video.currentTime = target;
  }
}

function seek(time) {
  const target = limit(time);
  if (selected.audio && audio.readyState >= 1) audio.currentTime = Math.min(target, audio.duration);
  seekVideo(target, 0);
  paint(target);
}

function frameLoop() {
  const main = primary();
  if (!main || main.paused) return;
  if (scrubbing === null) {
    paint(main.currentTime);
    if (main === audio) seekVideo(position, .075);
  }
  animation = requestAnimationFrame(frameLoop);
}

async function followAudio() {
  if (!selected?.audio || !selected.video || audio.paused || !video.paused) return;
  const token = generation;
  seekVideo(audio.currentTime, .002);
  try {
    await video.play();
    if (token === generation && audio.paused) video.pause();
  } catch (error) {
    if (token === generation && !audio.paused && error.name !== 'AbortError') {
      audio.pause();
      fault('画面播放未能开始。');
    }
  }
}

function fault(text) {
  const element = get('player-fault');
  element.textContent = text;
  element.hidden = !text;
}

play.addEventListener('click', async () => {
  const main = primary();
  if (!ready()) return;
  if (!main.paused) {
    main.pause();
    return;
  }
  fault('');
  if (main.ended || main.currentTime >= selected.duration_s - .0001) seek(0);
  const token = generation;
  try {
    await main.play();
  } catch (error) {
    if (token === generation && error.name !== 'AbortError') fault('原媒体播放未能开始。');
  }
});

for (const player of [audio, video]) {
  for (const event of ['loadedmetadata', 'loadeddata', 'canplay']) player.addEventListener(event, updateButtons);
  player.addEventListener('play', () => {
    if (player !== primary()) return;
    if (player === audio) followAudio();
    cancelAnimationFrame(animation);
    animation = requestAnimationFrame(frameLoop);
    updateButtons();
  });
  for (const event of ['pause', 'ended']) player.addEventListener(event, () => {
    if (player !== primary()) return;
    cancelAnimationFrame(animation);
    if (player === audio) video.pause();
    if (scrubbing === null) {
      paint(player.ended ? selected.duration_s : player.currentTime);
      if (player === audio) seekVideo(position, .002);
    }
    updateButtons();
  });
  player.addEventListener('seeked', () => {
    if (scrubbing !== null) return;
    if (player === primary()) paint(player.currentTime);
    if (selected.audio) seekVideo(position, .002);
  });
  player.addEventListener('error', () => {
    if (player === audio && !selected?.audio || player === video && !selected?.video) return;
    audio.pause();
    video.pause();
    fault(player === audio ? '当前原声文件无法读取。' : '当前原片文件无法读取。');
    updateButtons();
  });
}
audio.addEventListener('waiting', () => { if (selected?.video && !audio.paused) video.pause(); });
audio.addEventListener('playing', followAudio);

function pointerSeek(event) {
  const track = slider.getBoundingClientRect();
  slider.value = String(limit((event.clientX - track.left) / track.width * selected.duration_s));
  seek(Number(slider.value));
}
slider.addEventListener('input', () => { if (ready()) seek(Number(slider.value)); });
slider.addEventListener('pointerdown', event => {
  if (!ready() || event.button !== 0) return;
  event.preventDefault();
  slider.focus();
  scrubbing = event.pointerId;
  slider.setPointerCapture(scrubbing);
  pointerSeek(event);
});
slider.addEventListener('pointermove', event => { if (event.pointerId === scrubbing) pointerSeek(event); });
slider.addEventListener('pointerup', event => {
  if (event.pointerId !== scrubbing) return;
  pointerSeek(event);
  scrubbing = null;
});
for (const event of ['pointercancel', 'lostpointercapture']) slider.addEventListener(event, value => {
  if (value.pointerId === scrubbing) scrubbing = null;
});

function assign(player, asset) {
  if (asset) player.src = asset.path;
  else player.removeAttribute('src');
  player.load();
}

function status(id, value, text) {
  const item = get(id);
  item.dataset.status = value;
  item.textContent = text;
}

function select(row) {
  generation++;
  cancelAnimationFrame(animation);
  audio.pause();
  video.pause();
  scrubbing = null;
  selected = row;
  chooser.value = row.case_id;
  get('case-id').textContent = `${row.case_id} · 固定类别 ${classes[row.fixed_target_class]} / ${row.fixed_target_class}`;
  get('case-id').dataset.case = row.case_id;
  get('camera').hidden = !row.video;
  get('video-placeholder').hidden = Boolean(row.video);
  const badge = get('camera-side');
  badge.hidden = !row.camera_side;
  badge.dataset.side = row.camera_side || '';
  badge.textContent = row.camera_side === 'left' ? '目标 · 画面左侧' : row.camera_side === 'right' ? '目标 · 画面右侧' : '';
  status('audio-status', row.audio ? 'available' : 'unavailable', row.audio ? '可播放冻结原声裁剪' : '未发布');
  status('video-status', row.video ? 'available' : 'unavailable', row.video ? `可播放 · ${row.video.frames} 帧` : '未发布');
  const clockText = row.clock.verified ? '此窗口已核验' : row.clock.source_halo_exceeds_tail ?
    '局部核验未完成 · 取证窗越过原音轨末端' : '此窗口未核验';
  status('clock-status', row.clock.verified ? 'verified' : 'unverified', clockText);
  get('clip-note').textContent = `原录音采样 [${row.crop_samples.join(', ')})，16 kHz。媒体预览和验证推理分别登记。`;
  get('case-proof').textContent = JSON.stringify(row, null, 2);
  const links = get('source-links');
  links.replaceChildren();
  for (const receipt of row.sources) {
    const item = document.createElement('li');
    const link = document.createElement('a');
    link.href = receipt.path;
    link.dataset.sha256 = receipt.sha256;
    link.textContent = receipt.path;
    item.append(link);
    links.append(item);
  }
  slider.max = String(row.duration_s);
  fault('');
  paint(0);
  assign(audio, row.audio);
  assign(video, row.video);
  updateButtons();
}

get('overview').textContent = `${data.cases.length} 个固定验证样本 · ${data.cases.filter(row => row.audio && row.video).length} 个可播放原画原声 · ${data.cases.filter(row => row.clock.verified).length} 个局部源音轨时基通过 · 验证推理均暂缓`;
for (const row of data.cases) {
  const option = document.createElement('option');
  option.value = row.case_id;
  option.textContent = `${row.sample_id} · ${classes[row.fixed_target_class]}`;
  chooser.append(option);
}
chooser.addEventListener('change', () => select(data.cases.find(row => row.case_id === chooser.value)));
window.addEventListener('pagehide', () => { audio.pause(); video.pause(); });
select(data.cases[0]);
