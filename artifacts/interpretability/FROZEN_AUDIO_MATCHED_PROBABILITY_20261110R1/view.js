(() => {
  const get = id => document.getElementById(id);
  const {result, links, probability_sha256} = JSON.parse(get('probability-data').textContent);
  const byCase = new Map(result.rows.map(row => [row.case_id, row]));
  const classes = {ang:'愤怒',hap:'高兴',neu:'中性',sad:'悲伤'};
  const statuses = {complete:'训练完成',excluded_quality_gate:'数值排除',withheld:'验证暂缓'};
  const signNames = {positive:'正',negative:'负',zero:'零'};
  const roleNames = {target_zero:'高分窗',random_zero:'随机窗'};
  const parts = [get('prob-contrast'),get('prob-endpoints'),get('prob-windows'),get('prob-odds'),get('prob-competitors')];
  const view = get('prob-view'), body = get('prob-rows'), detail = get('prob-detail');
  const partition = get('prob-partition'), status = get('prob-status'), only = get('prob-only-disagreement');
  const requested = new URLSearchParams(location.search).get('case');
  let selected = byCase.get(requested) ?? byCase.get('fold0:train:Ses03F_impro02_F007:hap') ?? result.rows[0];

  function signed(value, digits = 6) {
    return `${value < 0 ? '−' : value > 0 ? '+' : ''}${Math.abs(value).toFixed(digits)}`;
  }

  function valueCell(row, metric, value, text = signed(value)) {
    const cell = row.insertCell();
    cell.dataset.metric = metric;
    cell.dataset.value = String(value);
    cell.textContent = text;
    return cell;
  }

  function heading(row, text) {
    const cell = document.createElement('th');
    cell.scope = 'row';
    cell.textContent = text;
    row.append(cell);
    return cell;
  }

  function linksFor(row) {
    const group = get('prob-links');
    group.replaceChildren();
    for (const record of links[row.case_id]) {
      const link = document.createElement('a');
      link.href = record.href;
      link.textContent = record.label;
      link.dataset.kind = record.kind;
      link.dataset.sha256 = record.sha256;
      group.append(link);
    }
  }

  function contrastMetric(metric, value, label, suffix) {
    const container = document.createElement('div'), title = document.createElement('span'), output = document.createElement('output');
    title.className = 'small';
    title.textContent = label;
    output.textContent = `${signed(value)}${suffix}`;
    output.dataset.metric = metric;
    output.dataset.value = String(value);
    container.append(title, output);
    get('prob-contrast').append(container);
  }

  function endpoint(role, comparison) {
    const record = comparison[role], row = get('prob-endpoints').insertRow();
    row.dataset.role = role;
    heading(row, roleNames[role]);
    valueCell(row, 'target_logit', record.target_logit);
    valueCell(row, 'saved_probability', record.saved_probability, `${(record.saved_probability * 100).toFixed(5)}%`);
    valueCell(row, 'other_lse', record.other_lse);
    valueCell(row, 'log_odds', record.log_odds);
    const window = record.selected_window, label = document.createElement('span');
    Object.assign(label.dataset, {role,startSample:window.start_sample,endSampleExclusive:window.end_sample_exclusive});
    label.textContent = `${roleNames[role]}模型窗内 [${window.start_s.toFixed(3)}, ${window.end_s.toFixed(3)}) s · 16 kHz`;
    get('prob-windows').append(label);
  }

  function odds(comparison) {
    const metrics = [
      ['computed_logit_delta',comparison.computed_logit_delta,'固定类 logit 差'],
      ['competitor_odds_effect',-comparison.other_lse_delta,'竞争类 LSE 的反向分量'],
      ['log_odds_delta',comparison.log_odds_delta,'总 log odds 差'],
    ];
    const max = Math.max(...metrics.map(([,value]) => Math.abs(value))) || 1;
    const holder = get('prob-odds');
    holder.dataset.max = String(max);
    for (const [name,value,label] of metrics) {
      const line = document.createElement('div'), title = document.createElement('span');
      const track = document.createElement('span'), fill = document.createElement('span');
      const output = document.createElement('output');
      line.className = 'metric';
      title.textContent = label;
      track.className = 'track';
      track.setAttribute('aria-hidden', 'true');
      fill.className = 'fill';
      const length = 50 * Math.abs(value) / max;
      fill.style.width = `${length}%`;
      fill.style.left = `${value < 0 ? 50 - length : 50}%`;
      fill.dataset.sign = value < 0 ? 'negative' : value > 0 ? 'positive' : 'zero';
      track.append(fill);
      output.dataset.metric = name;
      output.dataset.value = String(value);
      output.textContent = signed(value);
      line.append(title, track, output);
      holder.append(line);
    }
  }

  function competingClasses(comparison) {
    const table = get('prob-competitors');
    for (const item of comparison.competitor_contributions) {
      const row = table.insertRow();
      row.dataset.class = item.class;
      row.dataset.value = String(item.contribution);
      heading(row, `${classes[item.class]} / ${item.class}`);
      valueCell(row, 'target_zero_logit', comparison.target_zero.logits[item.index]);
      valueCell(row, 'random_zero_logit', comparison.random_zero.logits[item.index]);
      valueCell(row, 'other_lse_contribution', item.contribution);
      valueCell(row, 'log_odds_contribution', -item.contribution);
    }
  }

  function paint(row, focus = false) {
    selected = row;
    get('prob-selected').hidden = !row;
    get('prob-permalink').hidden = !row;
    view.dataset.case = row?.case_id ?? '';
    view.dataset.status = row?.status ?? '';
    view.dataset.disagreement = String(Boolean(row?.comparison?.sign_disagreement));
    for (const part of parts) part.replaceChildren();
    delete get('prob-odds').dataset.max;
    get('prob-checks').textContent = '';
    for (const key of Object.keys(get('prob-checks').dataset)) delete get('prob-checks').dataset[key];
    detail.hidden = !row?.comparison;
    get('prob-alert').hidden = !row?.comparison?.sign_disagreement;
    get('prob-unavailable').hidden = !row || Boolean(row.comparison);
    if (!row) return;
    get('prob-case-title').textContent = row.sample_id;
    get('prob-identity').textContent = `${row.case_id} · 固定类别 ${classes[row.target_class]} / ${row.target_class} · ${statuses[row.status]}`;
    get('prob-permalink').href = `?case=${encodeURIComponent(row.case_id)}`;
    for (const button of body.querySelectorAll('button[data-case]')) button.setAttribute('aria-pressed', String(button.dataset.case === row.case_id));
    linksFor(row);
    if (row.comparison) {
      const comparison = row.comparison;
      contrastMetric('saved_logit_delta', comparison.saved_logit_delta, '固定类 logit 差', '');
      contrastMetric('saved_probability_delta_pp', comparison.saved_probability_delta_pp, '保存概率差', ' pp');
      for (const role of Object.keys(roleNames)) endpoint(role, comparison);
      odds(comparison);
      competingClasses(comparison);
      const checks = get('prob-checks');
      checks.dataset.probabilityErrorPp = String(comparison.probability_reconstruction_error_pp);
      checks.dataset.logOddsClosureResidual = String(comparison.log_odds_closure_residual);
      checks.dataset.competitorClosureResidual = String(comparison.competitor_closure_residual);
      checks.textContent = `四类 logit 重建的概率差 ${signed(comparison.computed_probability_delta_pp)} pp。与保存差的绝对误差 ${comparison.probability_reconstruction_error_pp.toExponential(2)} pp。` +
        `对数胜算闭合差 ${comparison.log_odds_closure_residual.toExponential(2)}，竞争类分解闭合差 ${comparison.competitor_closure_residual.toExponential(2)}。`;
    } else {
      get('prob-unavailable').textContent = row.partition === 'val'
        ? '验证推理暂缓。可回看原媒体，固定类别对照留空。'
        : '本例未通过冻结局部数值门槛。可回看原声与排除证据，固定类别对照留空。';
    }
    if (focus && matchMedia('(max-width:700px)').matches) get('prob-case-title').focus();
  }

  function roster() {
    const visible = result.rows.filter(row => (partition.value === 'all' || row.partition === partition.value) &&
      (status.value === 'all' || row.status === status.value) && (!only.checked || row.comparison?.sign_disagreement));
    body.replaceChildren();
    for (const row of visible) {
      const entry = body.insertRow(), cell = entry.insertCell(), button = document.createElement('button');
      Object.assign(entry.dataset, {case:row.case_id,status:row.status,partition:row.partition,
        disagreement:String(Boolean(row.comparison?.sign_disagreement))});
      button.type = 'button';
      button.dataset.case = row.case_id;
      button.textContent = `${row.sample_id} · ${statuses[row.status]}`;
      button.addEventListener('click', () => paint(row, true));
      cell.append(button);
      if (row.comparison?.sign_disagreement) {
        const badge = document.createElement('span');
        badge.className = 'badge';
        badge.textContent = '符号不一致';
        cell.append(badge);
      }
      if (row.comparison) {
        valueCell(entry, 'saved_logit_delta', row.comparison.saved_logit_delta, signed(row.comparison.saved_logit_delta, 4));
        valueCell(entry, 'saved_probability_delta_pp', row.comparison.saved_probability_delta_pp, signed(row.comparison.saved_probability_delta_pp, 4));
      } else {
        for (let i = 0; i < 2; i++) { const blank = entry.insertCell(); blank.className = 'number'; blank.textContent = '—'; }
      }
    }
    get('prob-count').textContent = `${visible.length} / ${result.rows.length} 例`;
    get('prob-empty').hidden = visible.length > 0;
    paint(visible.includes(selected) ? selected : visible[0]);
  }

  const s = result.summary;
  get('prob-summary').textContent = `${result.rows.length} 个冻结案例，${s.train_complete} 个训练完成，${s.train_excluded} 个数值排除，` +
    `${s.validation_withheld} 个验证暂缓。固定类 logit ${s.sign_counts.fixed_logit.positive} 正 ${s.sign_counts.fixed_logit.negative} 负，` +
    `保存概率 ${s.sign_counts.saved_probability.positive} 正 ${s.sign_counts.saved_probability.negative} 负。${s.sign_disagreements} 例符号不一致。`;
  for (const id of s.sign_disagreement_case_ids) {
    const row = byCase.get(id), button = document.createElement('button');
    button.type = 'button';
    button.dataset.case = id;
    const signs = row.comparison.signs;
    button.textContent = `${row.sample_id} · logit ${signNames[signs.fixed_logit]} / 概率 ${signNames[signs.saved_probability]}`;
    button.addEventListener('click', () => {
      partition.value = status.value = 'all';
      only.checked = false;
      selected = row;
      roster();
      get('prob-case-title').focus();
    });
    get('prob-disagreements').append(button);
  }
  get('prob-source').dataset.sha256 = probability_sha256;
  for (const filter of [partition,status,only]) filter.addEventListener('change', roster);
  roster();
})();
