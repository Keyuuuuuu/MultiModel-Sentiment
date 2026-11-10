(() => {
  const get = id => document.getElementById(id);
  const {joined, joined_sha256} = JSON.parse(get('linked-layer-data').textContent);
  const byCase = new Map(joined.rows.map(row => [row.case_id, row]));
  const labels = {target_zero:'高分窗',low_zero:'低分窗',random_zero:'随机窗'};
  const panel = get('linked-layer-panel'), rows = get('linked-layer-rows');
  const detail = get('linked-layer-detail'), content = get('linked-layer-content');
  const missing = get('linked-layer-missing'), current = get('selected-case');
  const permalink = get('linked-case-permalink');
  let preferred = 'target_zero';

  function percent(value) { return `${(100 * value).toFixed(2)}%`; }
  function signed(value) { return `${value < 0 ? '−' : value > 0 ? '+' : ''}${Math.abs(value).toFixed(6)}`; }

  function link(label, href, kind, sha256) {
    const node = document.createElement('a');
    node.textContent = label;
    node.href = href;
    node.dataset.kind = kind;
    if (sha256) node.dataset.sha256 = sha256;
    return node;
  }

  function keepPriorLocalLinks() {
    for (const node of document.querySelectorAll('#selected-links a,#overview-links a,#source-links a')) {
      const href = node.getAttribute('href');
      if (/^(validation\.html(?:\?|$)|coverage_readback_R1\.json$)/.test(href)) {
        node.href = `../FROZEN_EVIDENCE_ENTRY_20261109R1/${href}`;
      }
    }
  }

  function selectRole(caseRow, role) {
    preferred = role;
    panel.dataset.role = role;
    for (const item of rows.querySelectorAll('tr')) {
      const selected = item.dataset.role === role;
      item.dataset.selected = String(selected);
      item.querySelector('button').setAttribute('aria-pressed', String(selected));
    }
    const result = caseRow.conditions[role];
    detail.dataset.role = role;
    detail.dataset.insideCount = String(result.inside_count);
    detail.dataset.outsideCount = String(result.outside_count);
    detail.dataset.savedLogitDrop = String(result.saved_logit_drop);
    detail.dataset.absLarger = result.abs_larger;
    detail.dataset.outsideReversesInside = String(result.outside_reverses_inside);
    const larger = {inside:'相交分量绝对值较大',outside:'覆盖外分量绝对值较大',tie:'两分量绝对值相同'};
    detail.textContent = `${labels[role]} · 相交 ${result.inside_count} 个位置 · 覆盖外 ${result.outside_count} 个位置 · ` +
      `固定类保存降幅 ${signed(result.saved_logit_drop)} logit · ${larger[result.abs_larger]}。` +
      (result.outside_reverses_inside ? '合入覆盖外分量后，总降幅与相交分量的符号相反。' : '');
  }

  function paint() {
    keepPriorLocalLinks();
    const caseRow = byCase.get(current.dataset.case);
    get('linked-layer-latest')?.remove();
    panel.dataset.case = caseRow?.case_id ?? '';
    panel.dataset.status = caseRow?.status ?? '';
    panel.dataset.role = '';
    rows.replaceChildren();
    detail.textContent = '';
    for (const key of Object.keys(detail.dataset)) delete detail.dataset[key];
    content.hidden = !caseRow?.conditions;
    missing.hidden = !caseRow || Boolean(caseRow.conditions);
    missing.textContent = !caseRow ? '' : caseRow.partition === 'val' ?
      '验证推理暂缓。此例可查看已登记的原媒体，层响应与分类头重组留空。' :
      '此例按冻结数值门槛排除。层响应与分类头重组留空。';
    permalink.hidden = !caseRow;
    if (!caseRow) return;
    permalink.href = `?case=${encodeURIComponent(caseRow.case_id)}`;
    if (caseRow.latest_av) {
      const record = caseRow.latest_av;
      const latest = link(record.label, record.href, 'latest-av', record.sha256);
      latest.id = 'linked-layer-latest';
      get('selected-links').prepend(latest);
    }
    if (!caseRow.conditions) return;

    for (const [role, label] of Object.entries(labels)) {
      const values = caseRow.conditions[role];
      const item = rows.insertRow();
      item.dataset.role = role;
      const header = document.createElement('th');
      header.scope = 'row';
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.role = role;
      button.textContent = label;
      button.addEventListener('click', () => selectRole(caseRow, role));
      header.append(button);
      item.append(header);
      for (const [metric, format] of [['encoder_outside_fraction',percent],['inside_component',signed],['outside_component',signed]]) {
        const cell = item.insertCell();
        cell.dataset.metric = metric;
        cell.dataset.value = String(values[metric]);
        cell.textContent = format(values[metric]);
      }
    }
    selectRole(caseRow, preferred);
  }

  const summary = joined.summary;
  const intro = document.createElement('p');
  intro.id = 'linked-layer-summary';
  intro.className = 'small';
  intro.dataset.joinedCases = String(summary.joined_cases);
  intro.dataset.joinedConditions = String(summary.joined_conditions);
  intro.dataset.outsideLarger = String(summary.outside_larger);
  intro.dataset.outsideReversesInside = String(summary.outside_reverses_inside);
  intro.textContent = `${summary.joined_cases} 个完成训练案例共有 ${summary.joined_conditions} 个置零条件。` +
    `首层编码器的覆盖外变化量占比中位数为 ${percent(summary.outside_fraction_median)}（${percent(summary.outside_fraction_min)}–${percent(summary.outside_fraction_max)}）。` +
    `分类头覆盖外分量绝对值较大的条件有 ${summary.outside_larger} 个。` +
    `其中共有 ${summary.outside_reverses_inside} 个条件在合入覆盖外分量后，总降幅与相交分量的符号相反。`;
  get('overview-links').before(intro);
  get('overview-links').append(link('逐例层响应与位置重组记录', 'joined_R1.json', 'linked-layer-source', joined_sha256));
  new MutationObserver(paint).observe(current, {attributes:true,attributeFilter:['data-case']});
  paint();
})();
