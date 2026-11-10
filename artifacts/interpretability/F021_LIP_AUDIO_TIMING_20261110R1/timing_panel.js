(() => {
  const get = id => document.getElementById(id);
  const data = JSON.parse(get('f021-timing-data').textContent);
  const slider = get('cc-time'), audio = get('cc-player');
  const select = get('f021-timing-select'), detail = get('f021-timing-detail');
  const frames = get('f021-timing-frames'), uncertain = get('f021-timing-show-uncertain');
  const summary = data.summary;
  const tracks = new Map([...get('f021-timing-grid').querySelectorAll('[data-track]')].map(node => [node.dataset.track, node]));
  const at = value => `${(100 * value / 3).toFixed(7)}%`;
  const stamp = value => value.toFixed(5);
  const cursors = [];
  for (const track of tracks.values()) {
    const cursor = document.createElement('i');
    cursor.className = 'f021-timing-cursor';
    cursor.setAttribute('aria-hidden', 'true');
    track.append(cursor);
    cursors.push(cursor);
  }
  const events = new Map();
  const uncertainMarks = [];
  for (const event of data.timeline) {
    events.set(event.id, event);
    const option = document.createElement('option');
    option.value = event.id;
    option.textContent = `${event.label} · ${stamp(event.seconds[0])} s`;
    select.append(option);
    const mark = document.createElement('i');
    mark.className = 'f021-timing-mark';
    mark.dataset.kind = event.kind;
    mark.dataset.agreement = String(event.agreement);
    mark.dataset.id = event.id;
    mark.style.left = at(event.seconds[0]);
    mark.style.width = at(event.seconds[1] - event.seconds[0]);
    mark.title = event.label;
    mark.setAttribute('aria-hidden', 'true');
    if (event.kind === 'uncertain') {
      mark.hidden = true;
      uncertainMarks.push(mark);
    }
    tracks.get(event.track).prepend(mark);
  }
  get('f021-timing-status').textContent = `${summary.native_frames} 张原帧 · ${summary.acoustic_events} 处声能上升候选 · ` +
    `左右各 ${summary.left_agreed_openings}、${summary.right_agreed_openings} 处共同确认的张口区间。` +
    '局部源音轨时基已核验，物理唇音同步待核验，训练视觉模型待接入。';
  get('f021-timing-uncertain').textContent = `两次独立读图分别标出 ${summary.reader_A_candidates}、${summary.reader_B_candidates} 个画面事件，` +
    `有 ${summary.unmatched_visual_candidates} 个单独记录。声能起点与发音边界分别取证。`;

  function show() {
    const event = events.get(select.value);
    detail.textContent = event ? `${event.label} · ${event.seconds.map(stamp).join('–')} s · ${event.detail}` : '暂无可定位事件。';
    detail.dataset.event = event?.id ?? '';
    frames.replaceChildren();
    frames.hidden = !event?.frames?.length;
    for (const frame of event?.frames ?? []) {
      const figure = document.createElement('figure'), link = document.createElement('a');
      const img = document.createElement('img'), caption = document.createElement('figcaption');
      link.href = img.src = frame.path;
      link.dataset.sha256 = frame.sha256;
      img.alt = `原片第 ${frame.ordinal} 帧的两侧可见区域`;
      caption.textContent = `原帧 ${frame.ordinal} · ${stamp(frame.time_s)} s`;
      link.append(img);
      figure.append(link, caption);
      frames.append(figure);
    }
  }
  select.addEventListener('change', show);
  uncertain.addEventListener('change', () => {
    for (const mark of uncertainMarks) mark.hidden = !uncertain.checked;
  });
  get('f021-timing-seek').disabled = !events.size;
  get('f021-timing-seek').addEventListener('click', () => {
    const event = events.get(select.value);
    if (!event) return;
    audio.pause();
    slider.value = String(event.seek_s);
    slider.dispatchEvent(new Event('input', {bubbles: true}));
    slider.dispatchEvent(new Event('change', {bubbles: true}));
    updateCursor();
  });
  function updateCursor() {
    const t = Number(slider.value);
    for (const cursor of cursors) cursor.style.left = at(t);
  }
  for (const type of ['timeupdate', 'seeked', 'pause']) audio.addEventListener(type, updateCursor);
  slider.addEventListener('input', updateCursor);
  for (const result of data.comparison) {
    const row = get('f021-timing-shifts').tBodies[0].insertRow();
    row.dataset.kind = result.kind;
    const label = document.createElement('th');
    label.scope = 'row';
    label.textContent = result.label;
    row.append(label);
    for (const metric of ['eligible', 'left_overlap', 'right_overlap']) {
      const cell = row.insertCell();
      cell.dataset.metric = metric;
      cell.textContent = String(result[metric]);
    }
  }
  for (const source of data.view_links) {
    const item = document.createElement('li');
    const link = document.createElement('a');
    link.href = source.href;
    link.textContent = source.label;
    if (source.sha256) link.dataset.sha256 = source.sha256;
    item.append(link);
    get('f021-timing-links').append(item);
  }
  show();
  updateCursor();
})();
