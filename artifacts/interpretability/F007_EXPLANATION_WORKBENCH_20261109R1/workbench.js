  const audit = JSON.parse(document.getElementById('fx-verification-data').textContent);
  const clock = audit.frame_clock;
  const mediaClock = JSON.parse(document.getElementById('f007-full-evidence').textContent);
  const modelStart = mediaClock.model_crop_s[0];
  const target = data.fixed_target_index;
  const signed = (number, digits) => (number < 0 ? '−' : number > 0 ? '+' : '') + Math.abs(number).toFixed(digits);
  const percent = path => (path.probabilities[target] * 100).toFixed(5) + '%';
  const windowRange = window => window && [window.start_sample, window.end_sample_exclusive]
    .map(sample => modelStart + sample / data.audio.sample_rate);
  const now = id => replay.querySelector('#' + id);

  function renderProof() {
    const condition = selected();
    const layer = layerFor(condition, state.module);
    const window = condition.window;
    const frame = currentFrame();
    now('fx-proof-json').textContent = JSON.stringify({
      case_id: data.case_id,
      target_class: data.fixed_target_class,
      target_index: target,
      condition: state.path,
      selected_probability_pct: condition.probabilities[target] * 100,
      probability_change_pp: -condition.probability_drop_pp,
      selected_logit: condition.logits[target],
      logit_change: -condition.logit_drop,
      fixed_model_input_sample_range: [data.original_audio.first_source_sample, data.original_audio.last_source_sample_exclusive],
      intervention: window ? {
        input_samples: [window.start_sample, window.end_sample_exclusive],
        utterance_seconds: windowRange(window),
        actual_changed_samples: window.zeroing_actual_changed_samples_by_bits,
        original_input_rms: window.input_rms,
      } : null,
      timeline: {
        utterance_seconds: fullTime,
        model_seconds: state.inModel ? state.time_s : null,
        display_ordinal: frame.ordinal,
        source_seconds: mediaClock.source_start_s + fullTime,
        frame_display_seconds: frame.time,
      },
      layer: {name: state.module, raw_tensor_sha256: layer.sha256, time_indexed: layer.time},
      pins: {
        checkpoint_sha256: data.provenance.checkpoint_sha256,
        phase_b_manifest_sha256: data.phase_b_manifest_sha256,
        model_payload_sha256: audit.model_payload_sha256,
        condition_source_npz_sha256: condition.source_npz_sha256,
        condition_input_tensor_sha256: condition.input_tensor_sha256,
        raw_gradient_sha256: data.sensitivity.raw_gradient_sha256,
        original_wav_sha256: mediaClock.audio_sha256,
        video_proxy_sha256: mediaClock.video_sha256,
      },
    }, null, 2);
  }

  function currentFrame() {
    const row = Math.max(0, clock.ticks.findLastIndex(tick => tick / clock.denominator <= fullTime));
    return {ordinal: clock.first_ordinal + row, time: clock.ticks[row] / clock.denominator};
  }

  function renderPosition() {
    const frame = currentFrame();
    now('fx-frame-id').textContent = `原片帧 ${frame.ordinal}`;
    now('fx-frame-id').dataset.ordinal = String(frame.ordinal);
    const range = windowRange(selected().window);
    const status = now('fx-window-status');
    status.dataset.position = range ? (fullTime >= range[0] && fullTime < range[1] ? 'inside' : 'outside') : 'none';
    const label = range
      ? `${range[0].toFixed(5)}–${range[1].toFixed(5)} s · ${selected().window.valid_sample_count.toLocaleString('en-US')} 样本${status.dataset.position === 'inside' ? ' · 播放头在窗内' : ''}`
      : '当前条件未置零';
    if (status.textContent !== label) status.textContent = label;
    const output = now('fx-sensitivity-now');
    if (state.inModel) {
      const sample = Math.min(data.audio.valid_samples - 1, Math.floor(state.time_s * data.audio.sample_rate));
      const bin = data.sensitivity.index_ranges.findIndex(([first, end]) => first <= sample && sample < end);
      const [first, end] = data.sensitivity.index_ranges[bin];
      const seconds = [first, end].map(value => (modelStart + value / data.audio.sample_rate).toFixed(5));
      const sum = data.sensitivity.signed_bin_sums[bin];
      output.dataset.bin = String(bin);
      output.textContent = `整句 ${seconds.join('–')} s · 原始参考分桶和 ${signed(sum, 6)}`;
    } else {
      output.dataset.bin = '';
      output.textContent = '模型窗外 · 无此时刻的敏感度值';
    }
    if (now('fx-proof').open) renderProof();
  }

  function renderComparison() {
    const condition = selected();
    now('fx-baseline').textContent = percent(data.paths.find(path => path.path === 'original'));
    now('fx-selected-probability').textContent = percent(condition);
    now('fx-selected-delta').textContent = signed(-condition.probability_drop_pp, 5) + ' pp';
    const track = now('fx-window-track');
    const range = windowRange(condition.window);
    track.replaceChildren();
    track.dataset.path = state.path;
    track.dataset.start = range ? String(range[0]) : '';
    track.dataset.end = range ? String(range[1]) : '';
    now('fx-window-jump').disabled = !range;
    if (range) {
      const band = document.createElement('span');
      band.className = 'fx-window-band';
      band.style.left = `${range[0] / mediaClock.duration_s * 100}%`;
      band.style.width = `${(range[1] - range[0]) / mediaClock.duration_s * 100}%`;
      track.append(band);
    }
    renderPosition();
  }

  function initializeWorkbench() {
    for (const condition of data.paths) {
      const cells = now('cc-paths').querySelector(`[data-condition="${condition.path}"]`).querySelectorAll('td');
      cells[0].textContent = percent(condition);
      cells[1].textContent = signed(-condition.probability_drop_pp, 5);
    }
    const gap = data.effects.target_minus_random_probability_drop_pp.toFixed(2);
    now('fx-case-effect').textContent = `在 F007 上，高分窗置零的概率比同宽随机窗置零低 ${gap} 个百分点。五种条件的最高概率类别均为高兴。`;
    now('fx-audit-result').textContent = `${audit.assessment_rows.filter(row => row.passed).length}/${audit.assessment_rows.length} 项通过`;
    now('fx-audit-scope').textContent = audit.assessment_scope;
    for (const check of audit.assessment_rows) {
      const row = now('fx-audit-table').insertRow();
      const fields = [check.direction, Number(check.step).toExponential(),
        `${check.absolute_error.toFixed(6)} / ${check.absolute_error_limit.toFixed(6)}`, check.passed ? '通过' : '未通过'];
      for (const [index, value] of fields.entries()) {
        const cell = row.insertCell();
        cell.textContent = value;
        if (index === 2) cell.className = 'text-end tabular-nums';
      }
    }
    for (const value of audit.limits) {
      const item = document.createElement('li');
      item.textContent = value;
      now('fx-limits').append(item);
    }
    for (const source of audit.sources) {
      const item = document.createElement('li');
      const code = document.createElement('samp');
      code.textContent = source.sha256;
      item.append(`${source.label} · `, code);
      now('fx-sources').append(item);
    }
    now('fx-window-jump').addEventListener('click', () => {
      const range = windowRange(selected().window);
      if (range) replay.dispatchEvent(new CustomEvent('fx:seek-window', {detail: (range[0] + range[1]) / 2}));
    });
    now('fx-proof').addEventListener('toggle', () => { if (now('fx-proof').open) renderProof(); });
    for (const id of ['fx-layer', 'fx-input-output']) {
      now(id).addEventListener('toggle', () => { if (now(id).open) requestAnimationFrame(draw); });
    }
  }
