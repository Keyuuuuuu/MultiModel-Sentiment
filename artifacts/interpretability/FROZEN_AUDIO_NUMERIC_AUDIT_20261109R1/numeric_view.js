const data = JSON.parse(document.getElementById('numeric-data').textContent);
const get = id => document.getElementById(id);
const statuses = {complete:'通过', excluded_quality_gate:'数值排除', withheld:'验证暂缓'};
const reasons = {agreement:'差商与点积不一致', stability:'跨步长不稳定', resolution:'低于信号下限'};
let selected = data.rows.find(row => row.status === 'excluded_quality_gate');
const number = value => value.toPrecision(6);
const sign = ok => ok ? '✓' : '×';

function pairStatus(pair) {
  if (!pair.agreement && !pair.resolved) return '误差超限、信号低';
  if (!pair.agreement) return '误差超限';
  if (!pair.resolved) return '信号低';
  return '通过';
}

function numericCell(row, a, b) {
  const cell = row.insertCell();
  const upper = document.createElement('span');
  upper.className = 'pair-values';
  upper.textContent = number(a);
  const lower = document.createElement('span');
  lower.className = 'pair-values';
  lower.textContent = number(b);
  cell.append(upper, lower);
}

function selectRow(item) {
  selected = item;
  get('numeric-case').textContent = item.sample_id;
  get('numeric-case').dataset.case = item.case_id;
  get('numeric-case-status').textContent = `${statuses[item.status]} · 固定类别 ${item.target_class} · ${item.partition === 'train' ? '训练' : '验证'}`;
  get('numeric-case-status').dataset.status = item.status;
  get('numeric-rows').querySelectorAll('button[data-case]').forEach(button =>
    button.setAttribute('aria-pressed', String(button.dataset.case === item.case_id)));
  const assessed = Boolean(item.pairs);
  get('case-checks').hidden = !assessed;
  const pairs = get('numeric-pairs').tBodies[0];
  const directions = get('numeric-directions').tBodies[0];
  pairs.replaceChildren();
  directions.replaceChildren();
  for (const pair of item.pairs ?? []) {
    const tr = pairs.insertRow();
    for (const key of ['direction', 'step', 'fd', 'dot', 'residual', 'error', 'limit', 'agreement', 'resolved']) {
      tr.dataset[key] = String(pair[key]);
    }
    tr.insertCell().textContent = `${pair.direction + 1} / ${Number(pair.step).toExponential()}`;
    numericCell(tr, pair.fd, pair.dot);
    numericCell(tr, pair.error, pair.limit);
    const status = tr.insertCell();
    status.textContent = pairStatus(pair);
    if (!pair.agreement || !pair.resolved) status.className = 'flag';
  }
  for (const check of item.directions ?? []) {
    const tr = directions.insertRow();
    tr.dataset.direction = String(check.direction);
    tr.dataset.fdDifference = String(check.fd_difference);
    tr.dataset.limit = String(check.limit);
    tr.dataset.stable = String(check.stable);
    tr.insertCell().textContent = String(check.direction + 1);
    tr.insertCell().textContent = `${number(check.fd_difference)} / ${number(check.limit)}`;
    const cell = tr.insertCell();
    cell.textContent = check.stable ? '通过' : '超限';
    if (!check.stable) cell.className = 'flag';
  }
  const link = get('numeric-report-link');
  link.hidden = !item.report_href;
  link.removeAttribute('href');
  delete link.dataset.sha256;
  if (item.report_href) {
    link.href = item.report_href;
    link.dataset.sha256 = item.proof.quality_report.sha256;
  }
  const flags = item.failure_reasons ?? [];
  get('numeric-limits').textContent = item.status === 'withheld'
    ? '原冻结覆盖门槛未通过，这个验证案例尚未执行模型数值检查。'
    : flags.length ? `该例的未通过项包括${flags.map(key => reasons[key]).join('、')}。按冻结规则排除干预。`
    : '四项方向比较与两条稳定性检查通过。可在干预对照页回查实际结果。';
  get('numeric-proof').textContent = JSON.stringify({case_id:item.case_id, status:item.status,
    local_quality_status:item.local_quality_status, failure_reasons:flags,
    assessment_pairs:item.pairs, stability:item.directions, proof:item.proof}, null, 2);
}

function renderRows() {
  const filter = get('status-filter').value;
  const wanted = filter === 'excluded' ? 'excluded_quality_gate' : filter;
  const rows = data.rows.filter(row => wanted === 'all' || row.status === wanted);
  get('visible-count').textContent = `${rows.length} / 32`;
  const body = get('numeric-rows');
  body.replaceChildren();
  for (const item of rows) {
    const tr = body.insertRow();
    tr.dataset.status = item.status;
    const button = document.createElement('button');
    button.type = 'button';
    button.dataset.case = item.case_id;
    button.textContent = item.sample_id;
    button.addEventListener('click', () => {
      selectRow(item);
      if (matchMedia('(max-width:760px)').matches) get('numeric-case').focus();
    });
    tr.insertCell().append(button);
    tr.insertCell().textContent = statuses[item.status];
    const cells = tr.insertCell();
    if (item.pairs) {
      const group = document.createElement('div');
      group.className = 'tile-set';
      for (const pair of item.pairs) {
        const tile = document.createElement('span');
        tile.className = 'tile';
        tile.textContent = sign(pair.agreement && pair.resolved);
        tile.setAttribute('aria-label', `方向 ${pair.direction + 1}，步长 ${pair.step}，${pairStatus(pair)}`);
        if (!pair.agreement || !pair.resolved) tile.classList.add('flag');
        group.append(tile);
      }
      cells.append(group);
    } else cells.textContent = '—';
  }
  selectRow(rows.includes(selected) ? selected : rows[0]);
}

const summary = data.summary;
get('assessed-count').textContent = summary.assessed;
get('pass-count').textContent = summary.passed;
get('excluded-count').textContent = summary.excluded;
get('withheld-count').textContent = summary.withheld;
const failures = summary.fail_counts;
get('failure-counts').textContent = `排除案例中，${failures.agreement} 例误差超限、${failures.stability} 例跨步长不稳定、${failures.resolution} 例信号低。同一案例可触发多项。`;
for (const source of data.sources) {
  const li = document.createElement('li');
  li.textContent = `${source.path} · SHA-256 ${source.sha256}`;
  get('numeric-sources').append(li);
}
get('status-filter').addEventListener('change', renderRows);
renderRows();
