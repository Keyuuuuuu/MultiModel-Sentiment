(() => {
  const get = id => document.getElementById(id);
  const data = JSON.parse(get('exclusion-data').textContent);
  const {binding, directions} = data;
  const probes = new Map(directions.rows.map(row => [row.case_id, row]));
  const cases = new Map(binding.rows.map(row => [row.case_id, row]));
  const audio = get('excluded-audio'), slider = get('excluded-time'), clock = get('excluded-clock');
  const picker = get('excluded-case-picker'), mode = get('excluded-direction-mode');
  const main = get('excluded-view');
  const wave = get('excluded-wave'), directionPlots = [get('excluded-direction-0'), get('excluded-direction-1')];
  const plots = [wave, ...directionPlots];
  const namespace = 'http://www.w3.org/2000/svg';
  const width = 1000, height = 72;
  const classes = {ang:'愤怒',hap:'高兴',neu:'中性',sad:'悲伤'};
  const failures = {agreement:'差分与点积误差超限',stability:'跨步长不稳定',resolution:'低于分辨门槛'};
  let selected;

  const signed = value => `${value < 0 ? '−' : value > 0 ? '+' : ''}${Math.abs(value).toPrecision(7)}`;
  const exactX = sample => width * sample / selected.audio.sample_count;
  const link = (id, record) => {
    const node = get(id);
    node.href = record.href;
    node.dataset.sha256 = record.sha256;
  };

  function svg(tag, attrs) {
    const node = document.createElementNS(namespace, tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
    return node;
  }

  function basePlot(plot, y, count, scale, kind) {
    plot.dataset.binCount = String(count);
    plot.dataset.scale = String(scale);
    plot.dataset.mode = kind;
    plot.dataset.sampleCount = String(selected.audio.sample_count);
    plot.replaceChildren(svg('line', {x1:0,x2:width,y1:y,y2:y,class:'axis'}));
  }

  function finishPlot(plot) {
    plot.append(svg('line', {x1:0,x2:0,y1:0,y2:height,class:'cursor','data-cursor':''}));
  }

  function renderWave() {
    const bins = selected.audio.waveform_bins;
    const peak = Math.max(1, ...bins.flatMap(bin => [Math.abs(bin.min_pcm), Math.abs(bin.max_pcm)]));
    basePlot(wave, height / 2, bins.length, peak, 'original_pcm');
    const y = sample => height / 2 - sample * (height / 2 - 2) / peak;
    const path = bins.map(bin => `M${exactX((bin.first_sample + bin.last_sample_exclusive) / 2)} ${y(bin.min_pcm)} V${y(bin.max_pcm)}`).join(' ');
    wave.append(svg('path', {d:path,class:'series','data-series':'original_pcm'}));
    finishPlot(wave);
    get('excluded-wave-note').textContent = `原声每段最小／最大采样值，图上纵轴 ±${peak} PCM。三图共用裁剪时间，可点击任一图定位原声。`;
  }

  function renderDirections() {
    const probe = probes.get(selected.case_id);
    const rounding = mode.value === 'rounding';
    const range = Math.max(...probe.directions.flatMap(item => rounding
      ? item.assessed_steps.flatMap(step => step.effective_deviation_rms) : item.nominal_rms)) || 1;
    for (const item of probe.directions) {
      const plot = directionPlots[item.direction];
      basePlot(plot, height - 2, probe.bins.length, range, mode.value);
      plot.dataset.direction = String(item.direction);
      const series = rounding ? item.assessed_steps.map(step => [step.step, step.effective_deviation_rms])
        : [['nominal', item.nominal_rms]];
      for (const [index, [key, values]] of series.entries()) {
        const y = value => height - 2 - value * (height - 5) / range;
        const path = probe.bins.map((bin, i) => `M${exactX(bin.start_sample)} ${y(values[i])} H${exactX(bin.end_sample)}`).join(' ');
        plot.append(svg('path', {d:path,class:index ? 'series alt' : 'series','data-series':key}));
      }
      finishPlot(plot);
    }
    get('excluded-direction-note').textContent = rounding
      ? `共同纵轴 0–${range.toPrecision(4)}，单位为归一化模型输入的方向值。蓝线 ${probe.directions[0].assessed_steps[0].step}，橙线 ${probe.directions[0].assessed_steps[1].step}。显示两种实际浮点扰动与名义方向的偏差。`
      : '共同纵轴 0–1。两条保存的 ±1 方向在有效窗内的分段 RMS 均为 1。';
    sync(audio.currentTime);
  }

  function sync(time) {
    if (!selected) return;
    const {sample_count:count,sample_rate:rate,source_first_sample:first} = selected.audio;
    const position = Math.max(0, Math.min(count / rate, time));
    const sample = Math.min(count, Math.round(position * rate));
    slider.value = String(position);
    clock.dataset.sample = String(sample);
    clock.dataset.timeS = String(position);
    clock.textContent = `${position.toFixed(4)} / ${(count / rate).toFixed(4)} s · 裁剪 ${sample} · 原句 ${first + sample}`;
    for (const plot of plots) {
      const line = plot.querySelector('[data-cursor]');
      if (line) {
        const x = exactX(position * rate);
        line.setAttribute('x1', x);
        line.setAttribute('x2', x);
      }
    }
  }

  function seek(time) {
    if (audio.readyState < 1) return;
    audio.currentTime = Math.max(0, Math.min(selected.audio.duration_s, time));
    sync(audio.currentTime);
  }

  function appendCells(row, values) {
    for (const [text, value] of values) {
      const cell = row.insertCell();
      cell.textContent = text;
      if (value !== undefined) cell.dataset.value = String(value);
    }
  }

  function renderNumeric(row) {
    const pairs = get('excluded-pairs'), stability = get('excluded-stability');
    pairs.replaceChildren();
    stability.replaceChildren();
    for (const pair of row.pairs) {
      const item = pairs.insertRow();
      const margin = pair.limit - pair.error;
      Object.assign(item.dataset, {direction:pair.direction,step:pair.step,role:pair.role,
        agreement:String(pair.agreement),resolved:String(pair.resolved),margin:String(margin)});
      const status = pair.role === 'diagnostic_only' ? '诊断观察' : !pair.resolved ? '未达分辨门槛' : pair.agreement ? '通过' : '误差超限';
      appendCells(item, [[pair.direction],[pair.step],[pair.role === 'diagnostic_only' ? '诊断' : '评估'],[signed(pair.fd),pair.fd],
        [signed(pair.dot),pair.dot],[signed(pair.error),pair.error],[signed(pair.limit),pair.limit],[signed(margin),margin],[status]]);
    }
    for (const direction of row.directions) {
      const item = stability.insertRow(), margin = direction.limit - direction.fd_difference;
      Object.assign(item.dataset, {direction:direction.direction,stable:String(direction.stable),margin:String(margin)});
      appendCells(item, [[direction.direction],[signed(direction.fd_difference),direction.fd_difference],
        [signed(direction.limit),direction.limit],[signed(margin),margin],[direction.stable ? '通过' : '不稳定']]);
    }
  }

  function showCase(row) {
    selected = row;
    picker.value = row.case_id;
    main.dataset.case = row.case_id;
    main.dataset.status = row.status;
    main.dataset.targetClass = row.target_class;
    get('excluded-title').textContent = row.sample_id;
    get('excluded-status').textContent = `冻结训练数值排除 · 固定类别 ${classes[row.target_class]} / ${row.target_class} · 干预效果留空`;
    get('excluded-failure-reasons').textContent = `原排除原因：${row.failure_reasons.map(key => failures[key] ?? key).join('、')}。`;
    get('excluded-case-permalink').href = `?case=${encodeURIComponent(row.case_id)}`;
    get('excluded-entry-link').href = `../FROZEN_EVIDENCE_LINKED_LAYERS_20261110R1/index.html?case=${encodeURIComponent(row.case_id)}`;
    link('excluded-case-proof', row.quality_report);
    const source = row.audio;
    get('excluded-original-samples').textContent = `原句半开采样范围 [${source.source_first_sample}, ${source.source_last_sample_exclusive})，${source.sample_count} 个样本，${source.sample_rate} Hz。`;
    audio.pause();
    audio.src = source.href;
    audio.dataset.sha256 = source.sha256;
    slider.max = String(source.duration_s);
    renderWave();
    renderDirections();
    renderNumeric(row);
    sync(0);
  }

  for (const row of binding.rows) {
    const option = document.createElement('option');
    option.value = row.case_id;
    option.textContent = `${row.sample_id} · ${classes[row.target_class]}`;
    picker.append(option);
  }
  const summary = binding.summary;
  get('excluded-summary').textContent = `${summary.cases} 个排除案例 · ${summary.assessed_pairs} 个评估对中 ${summary.assessed_failures} 个未通过 · ` +
    `${summary.diagnostic_pairs} 个诊断对 · ${summary.unstable_cases} 例包含不稳定方向。`;
  get('excluded-binding-link').dataset.sha256 = data.binding_sha256;
  get('excluded-direction-link').dataset.sha256 = data.directions_sha256;
  picker.addEventListener('change', () => showCase(cases.get(picker.value)));
  mode.addEventListener('change', renderDirections);
  slider.addEventListener('input', () => seek(Number(slider.value)));
  for (const event of ['timeupdate','seeking','seeked','loadedmetadata','ended']) audio.addEventListener(event, () => sync(audio.currentTime));
  for (const plot of plots) plot.addEventListener('click', event => {
    const box = plot.getBoundingClientRect();
    seek((event.clientX - box.left) / box.width * selected.audio.duration_s);
  });
  const requested = new URLSearchParams(location.search).get('case');
  showCase(cases.get(requested) ?? binding.rows[0]);
})();
