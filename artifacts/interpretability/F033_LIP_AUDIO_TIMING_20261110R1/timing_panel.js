(() => {
  const get = id => document.getElementById(id);
  const data = JSON.parse(get('f033-timing-data').textContent);
  const slider = get('excluded-time'), audio = get('excluded-audio');
  const select = get('f033-timing-select'), seekButton = get('f033-timing-seek');
  const detail = get('f033-timing-detail'), frames = get('f033-timing-frames');
  const uncertain = get('f033-timing-show-uncertain'), matches = get('f033-timing-matches');
  const summary = data.summary, duration = data.duration_s;
  const tracks = new Map([...get('f033-timing-grid').querySelectorAll('[data-track]')].map(node => [node.dataset.track, node]));
  const original = data.comparison.find(group => group.kind === 'original');
  const originalHits = original.rows.flatMap(row => row.matches);
  const matchedIds = new Set(originalHits.flatMap(hit => [hit.acoustic_id, hit.visual_id]));
  const events = new Map(data.timeline.map(event => [event.id, event]));
  const stamp = value => value.toFixed(5);
  const at = value => `${(100 * Math.min(duration, Math.max(0, value)) / duration).toFixed(7)}%`;
  const markerById = new Map(), uncertainMarks = [], cursors = [];

  for (const time of [0, 0.5, 1, 1.5, duration]) {
    const tick = document.createElement('span');
    tick.textContent = time === duration ? `${String(duration)} s` : String(time);
    tick.style.left = at(time);
    get('f033-timing-axis').append(tick);
  }
  for (const track of tracks.values()) {
    const cursor = document.createElement('i');
    cursor.className = 'f033-timing-cursor';
    cursor.setAttribute('aria-hidden', 'true');
    track.append(cursor);
    cursors.push(cursor);
  }
  for (const event of data.timeline) {
    const option = document.createElement('option');
    option.value = event.id;
    option.textContent = `${event.label} · ${stamp(event.seconds[0])} s${matchedIds.has(event.id) ? ' · 原时钟相交' : ''}`;
    select.append(option);
    const marker = document.createElement('button');
    marker.type = 'button';
    marker.className = 'f033-timing-mark';
    marker.dataset.kind = event.kind;
    marker.dataset.agreement = String(event.agreement ?? false);
    marker.dataset.id = event.id;
    marker.dataset.originalMatch = String(matchedIds.has(event.id));
    marker.style.left = at(event.seconds[0]);
    marker.style.width = at(event.seconds[1] - event.seconds[0]);
    marker.title = option.textContent;
    marker.setAttribute('aria-label', `${option.textContent}，定位到原音画`);
    marker.addEventListener('click', () => choose(event.id, true));
    if (event.kind === 'uncertain') {
      marker.hidden = true;
      uncertainMarks.push(marker);
    }
    markerById.set(event.id, marker);
    tracks.get(event.track).prepend(marker);
  }

  const status = get('f033-timing-status');
  status.textContent = `${summary.native_frames} 张原帧，${summary.acoustic_events} 处原声候选。` +
    `共同标出的张口区间为右侧 ${summary.right_agreed_openings} 处、左侧 ${summary.left_agreed_openings} 处。` +
    `原时钟相交的候选为右侧 ${original.right_overlap} 处、左侧 ${original.left_overlap} 处。` +
    '局部源音轨时基已核验，物理唇音同步仍待核验。';
  status.dataset.physicalLipSynchronyVerified = String(data.physical_lip_synchrony_verified);
  const visual = get('f033-timing-visual-status');
  visual.dataset.status = data.visual_handoff.status;
  visual.dataset.trainedParentBound = String(data.visual_handoff.trained_parent_bound);
  visual.dataset.originalPairedFramesBound = String(data.visual_handoff.original_paired_frames_bound);
  visual.textContent = data.visual_handoff.trained_parent_bound && data.visual_handoff.original_paired_frames_bound
    ? '已绑定视觉训练父与配对准备帧。'
    : '视觉模型待接入，需核验训练权重与配对准备帧。';
  get('f033-timing-uncertain').textContent = `独立读图 A、B 分别标出 ${summary.reader_A_candidates}、${summary.reader_B_candidates} 个画面事件。` +
    `保留 ${summary.single_reader_events} 个单次读图事件和 ${summary.uncertain_ranges} 个未确认区段。`;

  if (!originalHits.length) matches.textContent = '原时钟下未找到共同张口区间与原声候选的相交项。';
  const singleRightOpenings = data.timeline.filter(event => event.track === 'right' && event.motion === 'opening' && !event.agreement);
  const readerDifferences = [];
  for (const a of singleRightOpenings.filter(event => event.readers[0] === 'A')) {
    const b = singleRightOpenings.find(event => event.readers[0] === 'B' && Math.abs(event.frames[1].ordinal - a.frames[1].ordinal) === 1);
    if (b) readerDifferences.push(`${stamp(Math.min(a.seconds[0], b.seconds[0]))}–${stamp(Math.max(a.seconds[1], b.seconds[1]))} s`);
  }
  get('f033-timing-reader-differences').textContent = readerDifferences.length
    ? `两次读图在 ${readerDifferences.join('、')} 附近都看到了右侧张口，但各自选的起点差一帧。两套标记均可点开看原帧。`
    : '';
  for (const hit of originalHits) {
    const button = document.createElement('button');
    button.type = 'button';
    button.dataset.acousticId = hit.acoustic_id;
    button.dataset.visualId = hit.visual_id;
    button.dataset.camera = hit.camera;
    button.dataset.exactS = hit.exact_s.join(',');
    button.textContent = `定位${hit.camera === 'right' ? '右侧目标' : '左侧对照'}相交 · ${hit.acoustic_id} / ${hit.visual_id}`;
    button.addEventListener('click', () => choose(hit.visual_id, true));
    matches.append(button);
  }

  function show() {
    const event = events.get(select.value);
    detail.textContent = event ? `${event.label} · ${event.seconds.map(stamp).join('–')} s · ${event.note}` : '暂无可定位证据。';
    detail.dataset.event = event?.id ?? '';
    detail.dataset.exactS = event?.exact_s.join(',') ?? '';
    for (const [id, marker] of markerById) marker.setAttribute('aria-current', String(id === event?.id));
    frames.replaceChildren();
    frames.hidden = !event?.frames?.length;
    for (const [index, frame] of (event?.frames ?? []).entries()) {
      const figure = document.createElement('figure'), link = document.createElement('a');
      const image = document.createElement('img'), caption = document.createElement('figcaption');
      link.href = image.src = frame.path;
      link.dataset.sha256 = frame.sha256;
      link.dataset.ordinal = String(frame.ordinal);
      image.alt = `原片第 ${frame.ordinal} 帧`;
      caption.textContent = `${index === 0 ? '变化前' : '变化帧'} · 原帧 ${frame.ordinal}`;
      link.append(image);
      figure.append(link, caption);
      frames.append(figure);
    }
  }

  function choose(id, seek) {
    const event = events.get(id);
    if (!event) return;
    select.value = id;
    show();
    if (!seek) return;
    audio.pause();
    slider.value = String(event.seek_s);
    slider.dispatchEvent(new Event('input', {bubbles: true}));
    slider.dispatchEvent(new Event('change', {bubbles: true}));
    updateCursor();
  }

  function updateCursor() {
    for (const cursor of cursors) cursor.style.left = at(Number(slider.value));
  }

  select.addEventListener('change', show);
  uncertain.addEventListener('change', () => {
    for (const marker of uncertainMarks) marker.hidden = !uncertain.checked;
  });
  seekButton.disabled = !events.size;
  seekButton.addEventListener('click', () => choose(select.value, true));
  for (const name of ['timeupdate', 'seeked', 'pause', 'loadedmetadata']) audio.addEventListener(name, updateCursor);
  slider.addEventListener('input', updateCursor);

  for (const result of data.comparison) {
    const row = get('f033-timing-shifts').tBodies[0].insertRow();
    row.dataset.kind = result.kind;
    const heading = document.createElement('th');
    heading.scope = 'row';
    heading.textContent = result.label;
    row.append(heading);
    for (const metric of ['eligible', 'right_overlap', 'left_overlap']) {
      const cell = row.insertCell();
      cell.dataset.metric = metric;
      const openings = metric === 'right_overlap' ? summary.right_agreed_openings : summary.left_agreed_openings;
      cell.textContent = metric !== 'eligible' && !openings ? '—' : String(result[metric]);
      if (metric !== 'eligible' && !openings) cell.setAttribute('aria-label', '没有可纳入对照的共同张口');
    }
  }
  for (const source of data.links) {
    const item = document.createElement('li'), link = document.createElement('a');
    link.href = source.href;
    link.textContent = source.label;
    link.dataset.sha256 = source.sha256;
    item.append(link);
    get('f033-timing-links').append(item);
  }
  show();
  updateCursor();
})();
