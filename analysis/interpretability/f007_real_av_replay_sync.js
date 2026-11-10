// The saved WAV player controls time. The silent video only follows it.
const replay = document.getElementById('f007-replay');
const mediaRoot = replay.querySelector('#endpoint-cohort-controls');
const video = replay.querySelector('#f007-video');
const audio = replay.querySelector('#cc-player');
const play = replay.querySelector('#f007-play');
const status = replay.querySelector('#f007-player-status');
const fault = replay.querySelector('#f007-fault');
const sourceTime = replay.querySelector('#f007-source-time');
const media = JSON.parse(replay.querySelector('#f007-media-evidence').textContent);
const playhead = replay.querySelector('#cc-time');

video.muted = true;
video.defaultMuted = true;
let desired = Number(playhead.value);
let videoPlayRequest = 0;
const ready = () => audio.readyState >= 1 && video.readyState >= 2 && !audio.error && !video.error;

function updateControls() {
  play.disabled = !ready();
  play.textContent = audio.paused ? (audio.ended ? '重播' : '播放') : '暂停';
  const next = !ready() ? '正在加载原画面与录音' : audio.paused ? '可播放 · 3.000 s' : '播放中 · 共用时间轴';
  if (status.textContent !== next) status.textContent = next;
}

function seekVideo(time, force = false) {
  if (video.readyState < 1 || video.seeking) return;
  const target = Math.max(0, Math.min(time, video.duration));
  if (Math.abs(video.currentTime - target) > (force ? .001 : .065)) video.currentTime = target;
}

function showTime(time) {
  desired = time;
  sourceTime.textContent = `原片时标 ${(media.source_start_s + time).toFixed(5)} s`;
  seekVideo(time, audio.paused || audio.seeking);
}

function pauseVideo() {
  ++videoPlayRequest;
  video.pause();
  seekVideo(desired, true);
  updateControls();
}

async function startVideo() {
  const request = ++videoPlayRequest;
  seekVideo(audio.currentTime, true);
  try {
    await video.play();
    if (request !== videoPlayRequest && audio.paused) video.pause();
  } catch (error) {
    if (request !== videoPlayRequest) return;
    audio.pause();
    fault.textContent = '画面播放未能开始，请重新播放。';
  }
  updateControls();
}

play.addEventListener('click', async () => {
  if (!audio.paused) {
    audio.pause();
    return;
  }
  fault.textContent = '';
  if (audio.ended || audio.currentTime >= media.duration_s - .001) audio.currentTime = 0;
  try {
    await audio.play();
  } catch (error) {
    fault.textContent = '录音播放未能开始，请重新播放。';
  }
});

mediaRoot.addEventListener('f007:position', event => showTime(event.detail.time_s));
audio.addEventListener('play', startVideo);
for (const name of ['pause', 'ended', 'emptied']) audio.addEventListener(name, pauseVideo);
audio.addEventListener('waiting', () => {
  if (audio.paused) return;
  ++videoPlayRequest;
  video.pause();
  status.textContent = '录音正在缓冲';
});
audio.addEventListener('playing', () => { if (video.paused && !audio.paused) startVideo(); });
audio.addEventListener('seeked', () => showTime(audio.currentTime));
video.addEventListener('loadedmetadata', () => seekVideo(desired, true));
video.addEventListener('seeked', () => seekVideo(desired, audio.paused));
for (const player of [video, audio]) {
  for (const name of ['loadedmetadata', 'loadeddata', 'canplay']) player.addEventListener(name, updateControls);
  player.addEventListener('error', () => {
    audio.pause();
    pauseVideo();
    fault.textContent = player === video ? '无法读取当前视频代理。' : '无法读取当前录音。';
  });
}
window.addEventListener('pagehide', () => { audio.pause(); video.pause(); });
showTime(desired);
updateControls();
