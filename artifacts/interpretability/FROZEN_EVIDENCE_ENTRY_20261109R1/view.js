const data = JSON.parse(document.getElementById('evidence-data').textContent);
const get = id => document.getElementById(id);
const caseRows = get('entry-rows');
const classes = {ang:'愤怒', hap:'高兴', neu:'中性', sad:'悲伤'};
const states = {complete:'训练完成', excluded_quality_gate:'数值排除', withheld:'验证暂缓'};
const mediaNames = {original_av:'原画面与原声', original_audio:'原声裁剪', none:'暂无已验收回放入口'};
const modelNames = {saved_audio:'A000 已训练音频模型 · 保存结果', withheld:'验证推理暂缓', excluded:'未通过局部数值门槛 · 无干预结果'};
const numericNames = {passed:'两方向、两步长局部核验通过', excluded:'冻结局部数值门槛未通过', withheld:'验证暂缓 · 无数值记录'};
const numericReasons = {agreement:'误差超限', stability:'跨步长不稳定', resolution:'低于信号下限'};
const f007 = 'fold0:train:Ses03F_impro02_F007:hap';
const f037 = 'fold0:val:Ses02F_impro07_F037:hap';
const requested = new URLSearchParams(location.search).get('case');
let current = data.rows.find(row => row.case_id === requested);

function clockOriginal(media) {
  return media.original_source_audio_clock ?? (media.source_audio_clock === 'supplement_pass' ? 'pending' : media.source_audio_clock);
}

function clockSupplement(media) {
  return media.supplemental_clock_status ?? (media.source_audio_clock === 'supplement_pass' ? 'passed' : null);
}

function labelClock(row) {
  const clock = clockOriginal(row.media);
  if (clock === 'passed') return '原协议局部核验通过';
  if (row.case_id === f037 && clock === 'failed') return '原取证未完成 · 取证窗越过原音轨末端';
  if (clock === 'failed') return '原协议局部核验未通过';
  if (clock === 'not_applicable' && row.media.kind === 'original_audio') return '仅原声 · 无原片音轨核验入口';
  if (clock === 'not_applicable' && row.media.kind === 'none') return '未登记原媒体核验';
  return '原协议局部音轨待核验';
}

function displayStatus(id, status, description) {
  const node = get(id);
  node.dataset.status = status;
  node.textContent = description;
}

function signed(value, digits) {
  return `${value < 0 ? '−' : value > 0 ? '+' : ''}${Math.abs(value).toFixed(digits)}`;
}

function makeLink(record, kind) {
  const a = document.createElement('a');
  a.href = record.href;
  a.dataset.sha256 = record.sha256;
  a.dataset.kind = kind;
  a.textContent = record.label;
  return a;
}

function renderLinks(row) {
  const links = get('selected-links');
  links.replaceChildren();
  const entries = [['media',row.media.play_link || row.media.link], ['model',row.model.link], ['numeric',row.numeric.link],
    ['supplement',row.media.supplemental_link]];
  const used = new Set();
  for (const [kind, record] of entries) {
    if (!record || used.has(record.href)) continue;
    used.add(record.href);
    links.append(makeLink(record, kind));
  }
}

function renderEffects(row) {
  const body = get('effect-rows');
  body.replaceChildren();
  get('selected-effects').hidden = row.logit === null;
  if (row.logit === null) return;
  for (const [metric, label, digits] of [['logit','主 logit',6], ['probability','补充概率 pp',5]]) {
    const tr = body.insertRow();
    tr.dataset.metric = metric;
    tr.insertCell().textContent = label;
    for (const name of ['target','random','target_minus_random']) {
      const cell = tr.insertCell();
      const value = row[metric][name];
      cell.textContent = signed(value, digits);
      cell.dataset.value = String(value);
      cell.dataset.measure = name;
    }
  }
}

function renderDetail(row) {
  current = row;
  get('case-detail').hidden = !row;
  if (!row) {
    get('selected-case').dataset.case = '';
    get('effect-rows').replaceChildren();
    get('selected-links').replaceChildren();
    return;
  }
  get('selected-case').dataset.case = row.case_id;
  get('selected-case').textContent = row.sample_id;
  get('selected-id').textContent = `${row.case_id} · 固定类别 ${classes[row.target_class]} / ${row.target_class}`;
  displayStatus('selected-media', row.media.kind, mediaNames[row.media.kind]);
  displayStatus('selected-clock', clockOriginal(row.media), labelClock(row));
  const extra = clockSupplement(row.media);
  get('selected-supplement').hidden = get('supplement-label').hidden = !extra;
  if (extra) displayStatus('selected-supplement', extra, extra === 'passed' ? 'F037 补充端点局部时基通过' : '独立补充核验未通过');
  displayStatus('selected-model', row.model.status, modelNames[row.model.status]);
  displayStatus('selected-numeric', row.numeric.status, numericNames[row.numeric.status]);
  displayStatus('selected-physical', 'unverified', row.case_id === f007 ? '整句证据不足' : '待核验');
  displayStatus('selected-vision', 'pending', '待接入');
  const failure = (row.numeric.failure_reasons ?? []).map(key => numericReasons[key] || key);
  const mismatch = row.logit && Math.sign(row.logit.target_minus_random) !== Math.sign(row.probability.target_minus_random);
  get('selected-reason').textContent = [row.reason_zh, failure.length ? `数值排除依据：${failure.join('、')}。` : '',
    mismatch ? '此例主 logit 和补充概率的对照方向不同。' : ''].filter(Boolean).join(' ');
  renderLinks(row);
  renderEffects(row);
  get('case-proof').textContent = JSON.stringify(row, null, 2);
  for (const button of caseRows.querySelectorAll('[data-case]')) {
    button.setAttribute('aria-pressed', String(button.dataset.case === row.case_id));
  }
}

function renderRoster() {
  const partition = get('partition-filter').value;
  const value = get('status-filter').value;
  const status = value === 'excluded' ? 'excluded_quality_gate' : value;
  const rows = data.rows.filter(row => (partition === 'all' || row.partition === partition) && (status === 'all' || row.status === status));
  caseRows.replaceChildren();
  for (const row of rows) {
    const tr = caseRows.insertRow();
    tr.dataset.partition = row.partition;
    tr.dataset.status = row.status;
    const button = document.createElement('button');
    button.type = 'button';
    button.dataset.case = row.case_id;
    button.textContent = `${row.sample_id} · ${classes[row.target_class]}`;
    button.addEventListener('click', () => {
      renderDetail(row);
      if (matchMedia('(max-width:740px)').matches) get('selected-case').focus();
    });
    tr.insertCell().append(button);
    tr.insertCell().textContent = states[row.status];
    const effect = tr.insertCell();
    effect.dataset.effect = row.logit === null ? '' : String(row.logit.target_minus_random);
    effect.textContent = row.logit === null ? '—' : signed(row.logit.target_minus_random, 4);
  }
  get('visible-count').textContent = `${rows.length} / ${data.rows.length} 例`;
  get('empty-result').hidden = rows.length > 0;
  renderDetail(rows.includes(current) ? current : rows[0]);
}

const counts = Object.fromEntries(Object.keys(states).map(key => [key,data.rows.filter(row => row.status === key).length]));
get('frozen-count').textContent = data.rows.length;
get('completed-count').textContent = counts.complete;
get('excluded-count').textContent = counts.excluded_quality_gate;
get('withheld-count').textContent = counts.withheld;
const coverage = data.coverage, gate = coverage.validation_gate;
const speakers = Object.entries(coverage.below_speaker_minimum).map(([speaker,count]) => `${speaker} ${count} 例`).join('、');
get('gate-note').textContent = `冻结覆盖要求至少 ${gate.minimum_complete_train_cases} 个完成训练案例且每名说话人至少 ${gate.minimum_complete_per_train_speaker} 例。当前 ${counts.complete} 例，${speakers}，验证推理暂缓。`;
const media = data.media_summary;
get('media-note').textContent = `训练 ${media.train_original_av} 例原画原声、${media.train_original_audio_only} 例原声回放。验证 ${media.val_original_av}/8 例原画原声，原协议局部音轨 ${media.val_original_clock_pass}/8 通过；F037 补充通过单列。`;
const {logit,probability} = coverage.effects;
get('metric-note').textContent = `主 logit ${logit.positive} 正 ${logit.negative} 负，补充概率 ${probability.positive} 正 ${probability.negative} 负；${coverage.opposite_direction_case_ids.length} 例方向不同。`;
const f037Row = data.rows.find(row => row.case_id === f037);
for (const [kind, record] of [['comparison',data.comparison_view_link],['numeric',data.numeric_view_link],
  ['validation',f037Row.media.play_link],['coverage',data.coverage_view_link]]) {
  if (record) get('overview-links').append(makeLink(record,kind));
}
for (const source of [...data.sources,data.coverage_view_link]) {
  const item = document.createElement('li');
  item.append(makeLink(source,'source'), ` · SHA-256 ${source.sha256}`);
  get('source-links').append(item);
}
if (!current) current = data.rows.find(row => row.case_id === f007);
if (requested && requested !== current.case_id) {
  get('request-note').hidden = false;
  get('request-note').textContent = '请求的案例不在原冻结队列，显示 F007。';
}
get('partition-filter').addEventListener('change',renderRoster);
get('status-filter').addEventListener('change',renderRoster);
renderRoster();
