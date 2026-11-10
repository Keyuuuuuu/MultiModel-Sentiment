(() => {
  const get = id => document.getElementById(id);
  const panel = get('native-review');
  const replay = get('f007-evidence-workbench');
  const video = get('f007-video');
  const data = JSON.parse(get('native-review-data').textContent);
  const image = get('native-review-image');
  const current = get('native-review-current');
  const box = get('native-review-box');
  const [width,height] = data.native_dimensions;
  const rows = new Map(data.rows.map(row => [row.display_ordinal,row]));
  const buttonByOrdinal = new Map();
  const mouthNames = {clear:'上下唇边界可辨',unclear:'唇边界不清',obscured:'嘴部遮挡',unresolved:'嘴部状态未确认'};
  let time = Number(get('f007-full-time').value);
  let displayed = null;
  let rendered = null;

  const supportsPresentedClock = typeof video.requestVideoFrameCallback === 'function';
  function setState(status, message) {
    if (panel.dataset.state !== status) {
      panel.dataset.state = status;
      get('native-review-state').textContent = message;
    }
  }
  function selectRendered(row) {
    if (rendered === row) return;
    rendered = row;
    for (const [ordinal,button] of buttonByOrdinal) {
      button.setAttribute('aria-pressed',String(row?.display_ordinal === ordinal));
    }
    panel.dataset.ordinal = row ? String(row.display_ordinal) : '';
    if (!row) {
      current.hidden = true;
      box.hidden = true;
      return;
    }
    current.hidden = true;
    box.hidden = true;
    get('native-review-ordinal').textContent = `原片帧 ${row.display_ordinal} · 整句 ${row.time_s.toFixed(5)} s`;
    get('native-review-consensus').textContent = row.consensus_box_xyxy ? '形成一致可见脸框' : '未形成一致可见脸框';
    get('native-review-mouth').textContent = mouthNames[row.mouth_visibility];
    get('native-review-mouth').dataset.status = row.mouth_visibility;
    get('native-review-proof').textContent = JSON.stringify(row,null,2);
    image.alt = `原片帧 ${row.display_ordinal}，左侧目标说话人`;
    image.src = row.image.path;
    image.dataset.sha256 = row.image.sha256;
    const source = get('native-review-native-source');
    source.href = row.image.path;
    source.dataset.sha256 = row.image.sha256;
    if (row.consensus_box_xyxy) {
      const [x0,y0,x1,y1] = row.consensus_box_xyxy;
      Object.assign(box.style,{left:`${100*x0/width}%`,top:`${100*y0/height}%`,
        width:`${100*(x1-x0)/width}%`,height:`${100*(y1-y0)/height}%`});
      box.dataset.xyxy = row.consensus_box_xyxy.join(',');
    } else box.dataset.xyxy = '';
  }
  function render() {
    const inside = data.window[0] <= time && time < data.window[1];
    if (!inside) {
      selectRendered(null);
      setState('outside','当前时刻在人工审阅窗外。');
      return;
    }
    const ordinal = Number(get('fx-frame-id').dataset.ordinal);
    const row = rows.get(ordinal);
    if (!row) {
      selectRendered(null);
      setState('not-reviewed','当前原片帧未抽审。');
      return;
    }
    if (!supportsPresentedClock || displayed !== ordinal || video.seeking) {
      selectRendered(null);
      setState(supportsPresentedClock ? 'seeking' : 'unavailable', supportsPresentedClock ?
        '正在定位已审阅原片帧。' : '此播放器未提供原片呈现帧回读。');
      return;
    }
    selectRendered(row);
    const loaded = image.complete && image.naturalWidth === width && image.naturalHeight === height &&
      image.currentSrc === new URL(row.image.path,location.href).href;
    current.hidden = !loaded;
    box.hidden = !loaded || !row.consensus_box_xyxy;
    setState(loaded ? 'reviewed' : 'loading-image',loaded ? '仅显示这张已审阅的原生帧。' : '正在读取原生审阅帧。');
  }
  function onPresentedFrame(_now,metadata) {
    // The media API reports seconds, sometimes rounded to a microsecond.
    // This tight tolerance admits only the one matching sealed presentation tick.
    const observed = metadata.mediaTime*data.clock.denominator;
    const index = data.clock.ticks.findIndex(tick => Math.abs(tick-observed)<2);
    displayed = index < 0 ? null : data.clock.first_ordinal+index;
    panel.dataset.presentedOrdinal = displayed === null ? '' : String(displayed);
    render();
    video.requestVideoFrameCallback(onPresentedFrame);
  }

  for (const row of data.rows) {
    const button = document.createElement('button');
    button.className = 'btn btn-ghost';
    button.type = 'button';
    button.dataset.ordinal = String(row.display_ordinal);
    button.dataset.timeS = String(row.time_s);
    button.setAttribute('aria-pressed','false');
    button.textContent = `${row.display_ordinal} · ${row.time_s.toFixed(3)} s`;
    button.addEventListener('click',() => {
      // Seek inside the selected frame to preserve the exact ordinal after
      // browser time quantization. Its true presentation time stays in data.
      replay.dispatchEvent(new CustomEvent('fx:seek-window',{detail:row.time_s+.0001}));
    });
    get('native-review-buttons').append(button);
    buttonByOrdinal.set(row.display_ordinal,button);
  }
  get('native-review-summary').textContent = `固定窗内审阅 ${data.reviewed_count} 帧，形成一致脸框 ${data.agreed_count} 帧，嘴部边界可辨 ${data.clear_count} 帧。`;
  get('native-review-report').dataset.sha256 = data.report_sha256;
  get('native-review-registration').dataset.sha256 = data.registration_sha256;
  replay.addEventListener('f007:full-position',event => {time=event.detail.time;render();});
  for (const event of ['seeking','seeked']) video.addEventListener(event,render);
  image.addEventListener('load',render);
  if (supportsPresentedClock) video.requestVideoFrameCallback(onPresentedFrame);
  render();
})();
