const replayRoutes = JSON.parse(document.getElementById('excluded-replay-data').textContent);
const replayByCase = new Map(replayRoutes.rows.map(row => [row.case_id, row]));
const replaySource = {href:'routes_R1.json', sha256:'__REPLAY_SHA256__', label:'数值排除回放来源'};

function replayMedia(row) {
  const route = replayByCase.get(row.case_id);
  if (!route) return row.media;
  return {...row.media, kind:route.media_kind, original_source_audio_clock:route.source_clock};
}
