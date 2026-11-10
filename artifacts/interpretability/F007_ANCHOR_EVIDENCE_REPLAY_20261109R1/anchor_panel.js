const anchorProofData = JSON.parse(find('anchor-proof-data').textContent);
const proofByAnchor = new Map(anchorProofData.anchors.map(anchor => [anchor.id, anchor]));
const proofPanel = find('anchor-proof');
const proofPlay = find('anchor-proof-play');
const proofPicker = find('anchor-proof-review-picker');
const frameList = find('anchor-proof-frame-list');
const contactDirectory = '../F007_FULL_UTTERANCE_20261109R1/anchors/';
let reviewedAnchor;
let clipEnd = null;

const seconds = value => value.toFixed(5);
const secondsRange = values => `${values.map(seconds).join('–')} s`;

function makeProofButton(label) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'btn btn-ghost';
  button.textContent = label;
  return button;
}

function showReview(visible, row) {
  proofPanel.dataset.review = row.id;
  for (const option of proofPicker.children) {
    option.setAttribute('aria-pressed', String(option.dataset.review === row.id));
  }
  const image = find('anchor-proof-image');
  image.src = contactDirectory + row.native_crop;
  image.alt = `${reviewedAnchor.label} · 原片帧 ${row.inspected_ordinals.join('、')}${row.paired_left_right_control ? ' · 左右人物对照' : ' · 左侧目标说话人'}`;
  image.dataset.sha256 = row.native_crop_sha256;
  find('anchor-proof-image-link').href = image.src;
  find('anchor-proof-observation').textContent = row.observation_zh;
  const bracket = row.manual_event_bracket_utterance_seconds;
  find('anchor-proof-bracket').textContent = bracket.length
    ? `${secondsRange(bracket)} · 帧 ${row.manual_event_bracket_ordinals.join('–')}`
    : '未标出可辨的帧间边界';
  find('anchor-proof-phoneme').textContent = `${row.forced_word} / ${row.phoneme.label} · ${secondsRange(row.phoneme.nominal_utterance_seconds_half_open)}`;
  const onsets = row.sustained_energy_onset_seconds_by_threshold;
  find('anchor-proof-energy').textContent = onsets ? Object.entries(onsets).map(([threshold, points]) =>
    `${threshold} RMS · ${points.length ? points.map(seconds).join('、') + ' s' : '该阈值下无持续起点'}`).join('；')
    : '原审阅未单独登记声能起点';
  const search = row.searched_acoustic_onset_window_seconds_half_open;
  find('anchor-proof-search').textContent = search ? secondsRange(search) : '原审阅未单独登记搜索范围';
  find('anchor-proof-source').textContent = `原声片段 PCM SHA-256 ${reviewedAnchor.clip_pcm_sha256}。裁图 SHA-256 ${row.native_crop_sha256}。`;

  frameList.replaceChildren();
  for (const frame of row.inspected_frames) {
    const button = makeProofButton(`${frame.ordinal} · ${frame.time_s.toFixed(3)} s`);
    button.dataset.ordinal = String(frame.ordinal);
    button.dataset.timeS = String(frame.time_s);
    button.title = `源帧 YUV SHA-256 ${frame.sha256}`;
    button.addEventListener('click', () => {
      if (!ready()) return;
      clipEnd = null;
      audio.pause();
      selectedAnchor = visible;
      // Seek just inside the frame so media time rounding cannot select the preceding frame.
      seek(frame.time_s + .0001);
      requestSave();
    });
    frameList.append(button);
  }
}

function showAnchorProof(visible) {
  reviewedAnchor = visible && proofByAnchor.get(visible.id);
  proofPanel.hidden = !reviewedAnchor;
  if (!reviewedAnchor) return;
  proofPanel.dataset.anchor = reviewedAnchor.id;
  const status = reviewedAnchor.status === 'candidate' ? '局部候选' : '未能确认';
  find('anchor-proof-heading').textContent = `${reviewedAnchor.label} · ${status}`;
  const [first, end] = reviewedAnchor.clip_samples;
  const startS = first / anchorProofData.sample_rate;
  const endS = end / anchorProofData.sample_rate;
  proofPlay.dataset.startS = String(startS);
  proofPlay.dataset.endS = String(endS);
  find('anchor-proof-clip').textContent = `整句 ${secondsRange([startS, endS])} · 原声样本 [${first}, ${end})`;
  proofPicker.replaceChildren();
  proofPicker.hidden = reviewedAnchor.reviews.length < 2;
  if (!proofPicker.hidden) {
    for (const row of reviewedAnchor.reviews) {
      const button = makeProofButton(`查看 ${row.phoneme.label} 的核对`);
      button.dataset.review = row.id;
      button.addEventListener('click', () => showReview(visible, row));
      proofPicker.append(button);
    }
  }
  showReview(visible, reviewedAnchor.reviews[0]);
}

proofPlay.addEventListener('click', async () => {
  if (!ready() || !reviewedAnchor) return;
  selectedAnchor = activeAnchor;
  clipEnd = Number(proofPlay.dataset.endS);
  seek(Number(proofPlay.dataset.startS));
  find('f007-fault').textContent = '';
  try {
    await audio.play();
  } catch (error) {
    clipEnd = null;
    find('f007-fault').textContent = '原录音播放未能开始。';
  }
});
