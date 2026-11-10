(() => {
  const get = id => document.getElementById(id);
  const data = JSON.parse(get('f033-native-data').textContent);
  const request = get('f033-native-request');
  const locate = get('f033-native-locate');
  const detail = get('f033-native-detail');
  const audio = get('excluded-audio');
  const slider = get('excluded-time');
  const [numerator, denominator] = data.track_time_base.split('/').map(Number);
  const tick = numerator / denominator;
  const rows = new Map(data.rows.map(row => [String(row.requested_ordinal), row]));
  const confirmed = data.rows.filter(row => row.requested_ordinal === row.reported_ordinal &&
    row.requested_ordinal === row.matched_display_ordinal).length;
  get('f033-native-status').textContent =
    `本机逐次定位的 ${data.rows.length} 张原片帧中，${confirmed} 张的请求帧号、返回帧号和完整像素查到的原片序号一致。` +
    '训练视觉权重与原准备 RGB 帧待核验。';

  for (const [key, row] of rows) {
    const option = document.createElement('option');
    option.value = key;
    option.textContent = row.matched_display_ordinal === null ? `${key} · 未唯一匹配` : key;
    request.append(option);
  }

  function update() {
    const row = rows.get(request.value);
    const exact = row.matched_display_ordinal !== null;
    locate.disabled = !exact || !Number.isFinite(audio.duration);
    detail.dataset.matchedOrdinal = exact ? String(row.matched_display_ordinal) : '';
    if (!exact) {
      detail.textContent = `请求 ${row.requested_ordinal}，返回 ${row.reported_ordinal ?? '未读到'}。完整像素无法唯一定位原片帧。`;
      return;
    }
    const start = row.preview_pts_ticks * tick;
    const end = start + row.preview_duration_ticks * tick;
    detail.textContent = `请求 ${row.requested_ordinal}，返回 ${row.reported_ordinal ?? '未报告'}，像素匹配原片第 ${row.matched_display_ordinal} 帧。` +
      `裁剪内 ${start.toFixed(6)}–${end.toFixed(6)} 秒。解码器时标 ${row.native_decoder_pts}。`;
  }

  locate.addEventListener('click', () => {
    const row = rows.get(request.value);
    if (locate.disabled) return;
    audio.pause();
    slider.value = String((row.preview_pts_ticks + row.preview_duration_ticks / 2) * tick);
    slider.dispatchEvent(new Event('input', {bubbles: true}));
  });
  audio.addEventListener('loadedmetadata', update);
  request.addEventListener('change', update);
  update();
})();
