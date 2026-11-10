(() => {
  const get = id => document.getElementById(id);
  const data = JSON.parse(get('f033-embedded-data').textContent);
  const audio = get('excluded-audio'), video = get('f033-video');
  const button = get('f033-av-play'), status = get('f033-transport-state');
  const position = get('f033-source-position'), frames = data.frames;
  let generation = 0;

  get('f033-video-source').dataset.sha256 = data.video.sha256;
  get('f033-video-receipt').dataset.sha256 = data.video_receipt.sha256;
  get('f033-clock-source').dataset.sha256 = data.audio_clock.sha256;
  get('f033-camera-status').dataset.status = data.camera_identity_verified ? 'source_identity' : 'unverified';
  get('f033-camera-status').textContent = data.camera_identity_verified
    ? `${data.target_speaker} · ${data.target_camera_side === 'right' ? '右侧' : '左侧'}镜头 · 来源身份已核对，面部裁剪待核验`
    : '目标镜头身份待核验';
  get('f033-clock-status').dataset.status = data.clock_status;
  get('f033-clock-status').textContent = data.clock_agreement
    ? `局部源音轨核验通过 · AVI 最佳滞后 ${data.avi_lag_samples} 点，相关 ${data.avi_correlation.toFixed(6)} · 对话 WAV 最佳滞后 ${data.dialogue_lag_samples} 点`
    : '源音轨局部核验未通过 · 原参考时标保留';

  function ready() { return audio.readyState >= 1 && video.readyState >= 1 && !audio.error && !video.error; }

  function frameAt(time) {
    const tick = time / data.track_time_base_s;
    let lo = 0, hi = frames.length;
    while (lo + 1 < hi) {
      const mid = Math.floor((lo + hi) / 2);
      if (frames[mid].preview_pts_ticks <= tick + 1e-9) lo = mid;
      else hi = mid;
    }
    return frames[lo];
  }

  function paint() {
    const time = Math.max(0, Math.min(data.duration_s, audio.currentTime));
    const frame = frameAt(time);
    position.dataset.ordinal = String(frame.display_ordinal);
    position.dataset.replayTimeS = String(time);
    position.textContent = `原参考窗 [${data.reference_start_s.toFixed(6)}, ${data.reference_end_s.toFixed(6)}) s · ` +
      `参考播放位置 ${(data.reference_start_s + time).toFixed(6)} s · 画面索引 ${frame.display_ordinal}`;
    button.disabled = !ready();
    button.textContent = audio.paused ? '播放原音画' : '暂停原音画';
    if (audio.error || video.error) {
      status.dataset.state = 'error';
      status.textContent = '原媒体读取失败';
    } else if (!ready()) {
      status.dataset.state = 'loading';
      status.textContent = '正在读取原媒体';
    } else if (audio.seeking || video.seeking) {
      status.dataset.state = 'seeking';
      status.textContent = '正在定位原音画';
    } else if (!audio.paused && video.paused) {
      status.dataset.state = 'preparing';
      status.textContent = '正在准备画面';
    } else {
      status.dataset.state = audio.paused ? 'paused' : 'playing';
      status.textContent = audio.paused ? '原音画已就绪' : '同一播放位置 · 原声与原片';
    }
  }

  function align(force = false) {
    if (!ready()) return;
    const target = Math.max(0, Math.min(video.duration, audio.currentTime));
    if (Math.abs(video.currentTime - target) > (force ? .0005 : .065)) video.currentTime = target;
  }

  function playVideo() {
    if (!ready() || audio.paused || audio.seeking || !video.paused) return;
    align(true);
    const token = generation;
    video.play().then(() => {
      if (token !== generation || audio.paused) video.pause();
      paint();
    }).catch(() => {
      if (token === generation && !audio.paused) {
        status.dataset.state = 'error';
        status.textContent = '原片播放暂不可用';
      }
    });
  }

  button.addEventListener('click', () => {
    if (!ready()) return;
    if (audio.paused) {
      audio.play().catch(() => { status.dataset.state = 'error'; status.textContent = '原声播放暂不可用'; });
    } else audio.pause();
  });
  for (const element of [audio, video]) {
    for (const event of ['loadedmetadata','error','seeked','pause','playing']) element.addEventListener(event, paint);
  }
  for (const event of ['pause','seeking','waiting','ended']) audio.addEventListener(event, () => {
    generation++;
    video.pause();
    align(true);
    paint();
  });
  for (const event of ['playing','seeked']) audio.addEventListener(event, () => { align(true); playVideo(); paint(); });
  audio.addEventListener('timeupdate', () => { if (!audio.seeking) align(); paint(); });
  audio.addEventListener('ratechange', () => { video.playbackRate = audio.playbackRate; });
  video.addEventListener('loadedmetadata', () => { align(true); playVideo(); paint(); });
  paint();
})();
