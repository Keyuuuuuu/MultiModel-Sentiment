const data = JSON.parse(document.getElementById('comparison-data').textContent);
const byId = id => document.getElementById(id);
const statusNames = {complete: '训练完成', excluded_quality_gate: '训练排除', withheld: '验证暂缓'};
const classNames = {ang: '愤怒', hap: '高兴', neu: '中性', sad: '悲伤'};
let metric = 'probability';
let selected = data.rows.find(row => row.sample_id === 'Ses03F_impro02_F007');
const comparable = data.rows.filter(row => row.status === 'complete');
const extent = Object.fromEntries(['probability', 'logit'].map(key => [key,
  Math.max(...comparable.map(row => Math.abs(row[key].target_minus_random)))]));
const disagreement = comparable.filter(row => Math.sign(row.probability.target_minus_random) !== Math.sign(row.logit.target_minus_random)).length;
const unit = () => metric === 'probability' ? 'pp' : 'logit';
const signed = value => `${value < 0 ? '−' : value > 0 ? '+' : ''}${Math.abs(value).toFixed(metric === 'probability' ? 2 : 4)}`;
const valueFor = row => row[metric]?.target_minus_random ?? null;

function renderSummary() {
  const summary = data.summaries[metric];
  byId('distribution').dataset.metric = metric;
  for (const sign of ['positive', 'negative', 'zero']) byId(sign + '-count').textContent = summary[sign];
  byId('distribution-values').textContent = `样本中位数 ${signed(summary.median)} ${unit()} · 按说话人等权均值 ${signed(summary.speaker_macro_mean)} ${unit()}。${disagreement} 例的概率与 logit 方向不同。`;
  byId('effect-header').textContent = '高分 − 随机 · ' + unit();
}

function selectCase(row) {
  selected = row;
  const title = byId('selected-case');
  title.textContent = row.sample_id;
  title.dataset.case = row.case_id;
  byId('selected-status').textContent = `${statusNames[row.status]} · 固定类别 ${classNames[row.target_class]} / ${row.target_class}`;
  byId('case-rows').querySelectorAll('button[data-case]').forEach(button => {
    button.setAttribute('aria-pressed', String(button.dataset.case === row.case_id));
  });
  const value = valueFor(row);
  const output = byId('selected-effect');
  output.textContent = value === null ? '无对照结果' : `${signed(value)} ${unit()}`;
  output.dataset.value = value === null ? '' : String(value);
  byId('individual-effects').hidden = value === null;
  for (const name of ['target', 'low', 'random']) {
    byId(name + '-effect').textContent = value === null ? '' : `${signed(row[metric][name])} ${unit()}`;
  }
  const reason = byId('case-reason');
  if (row.status !== 'complete') reason.textContent = row.reason_zh;
  else reason.textContent = Math.sign(row.logit.target_minus_random) !== Math.sign(row.probability.target_minus_random)
    ? '这例在概率和 logit 上的比较方向不同。' : '可打开回放，核对实际窗位置、条件和具名层。';
  const link = byId('case-link');
  link.hidden = !row.link;
  link.removeAttribute('href');
  delete link.dataset.sha256;
  if (row.link) {
    link.href = row.link.href;
    link.dataset.sha256 = row.link.sha256;
    link.textContent = row.link.label;
  }
  byId('case-proof').textContent = JSON.stringify({case_id: row.case_id, partition: row.partition, status: row.status,
    recorded_reason: row.reason, probability_pp: row.probability, logit: row.logit, ...row.proof, entry: row.link}, null, 2);
}

function renderRows() {
  const filter = byId('status-filter').value;
  const wanted = filter === 'excluded' ? 'excluded_quality_gate' : filter;
  const rows = data.rows.filter(row => wanted === 'all' || row.status === wanted);
  byId('visible-count').textContent = `${rows.length} / 32`;
  const container = byId('case-rows');
  container.replaceChildren();
  for (const row of rows) {
    const tr = container.insertRow();
    tr.dataset.status = row.status;
    const button = document.createElement('button');
    button.type = 'button';
    button.dataset.case = row.case_id;
    button.textContent = row.sample_id + ' · ' + classNames[row.target_class];
    button.addEventListener('click', () => {
      selectCase(row);
      if (matchMedia('(max-width:710px)').matches) byId('selected-case').focus();
    });
    tr.insertCell().append(button);
    tr.insertCell().textContent = statusNames[row.status];
    const effect = tr.insertCell();
    const value = valueFor(row);
    effect.dataset.effect = value === null ? '' : String(value);
    effect.textContent = value === null ? '—' : signed(value);
    if (value !== null) {
      const rail = document.createElement('div');
      rail.className = 'effect-bar';
      rail.setAttribute('aria-hidden', 'true');
      const bar = document.createElement('i');
      const length = 50 * Math.abs(value) / extent[metric];
      bar.className = value < 0 ? 'negative' : 'positive';
      bar.style.width = length + '%';
      bar.style.left = (value < 0 ? 50 - length : 50) + '%';
      rail.append(bar);
      effect.append(rail);
    }
  }
  selectCase(rows.includes(selected) ? selected : rows[0]);
}

for (const name of ['probability', 'logit']) {
  byId('metric-' + name).addEventListener('click', () => {
    metric = name;
    for (const key of ['probability', 'logit']) byId('metric-' + key).setAttribute('aria-pressed', String(key === metric));
    renderSummary();
    renderRows();
  });
}
byId('status-filter').addEventListener('change', renderRows);
for (const source of data.sources) {
  const item = document.createElement('li');
  item.textContent = `${source.path} · SHA-256 ${source.sha256}`;
  byId('sources').append(item);
}
renderSummary();
renderRows();
