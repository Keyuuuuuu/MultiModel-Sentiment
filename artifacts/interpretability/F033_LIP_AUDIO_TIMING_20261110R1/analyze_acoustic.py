"""Read sealed original F033 PCM and build blinded acoustic event candidates."""

import argparse
from fractions import Fraction
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import json
from math import sqrt
from pathlib import Path
import struct
import wave


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REGISTRATION = HERE / "acoustic_registration_R1.json"
REGISTRATION_SHA = "e324863460c016a1b862cd1c85619e6f8fc5a8535cda172d7f411542b6faec9f"
OUTPUT = HERE / "acoustic_R1.json"
SAMPLE = "Ses04M_script01_1_F033"
CASE = f"fold0:train:{SAMPLE}:neu"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_pin(pin):
    original = ROOT / pin["path"]
    path = original.resolve(strict=True)
    require(path.is_relative_to(ROOT) and path.relative_to(ROOT).as_posix() == pin["path"]
            and path.is_file() and not original.is_symlink() and 0 < pin["bytes"] <= 100_000
            and path.stat().st_size == pin["bytes"], "Acoustic input metadata or original WAV scope differs")
    raw = path.read_bytes()
    require(len(raw) == pin["bytes"] and sha(raw) == pin["sha256"], "Acoustic input SHA differs")
    return raw


def load_rules(plan):
    pins = plan["inputs"]
    prior = json.loads(read_pin(pins["prior_acoustic_protocol"]))
    feature = plan["acoustic_rule"]
    features = ("window_samples", "stride_samples", "minimum_post_rms_pcm_units", "minimum_post_to_pre_square_sum_ratio",
                "minimum_persistence_to_post_square_sum_ratio", "rank_regularizer_rms_pcm_units", "max_candidates",
                "minimum_candidate_separation_samples")
    count = plan["original_audio"]["utterance_frames"]
    old_range = prior["feature"]["eligible_centers_half_open"]
    margin = old_range[0]
    require(old_range[1] == prior["limits"]["registered_audio_crop_samples"] - margin
            and feature["eligible_centers_half_open"] == [margin, count - margin]
            and all(feature[key] == prior["feature"][key] for key in features)
            and plan["controls"] == prior["controls"] and plan["projection"]["native_frame_period_seconds"]
            == prior["projection"]["native_frame_period_seconds"], "Original F021 acoustic method or margin differs")
    pin = pins["prior_acoustic_helpers"]
    read_pin(pin)
    spec = spec_from_file_location("sealed_f021_acoustic_math_for_f033", ROOT / pin["path"])
    helper = module_from_spec(spec)
    spec.loader.exec_module(helper)
    read_pin(pin)
    return helper


def source_data(plan):
    pins = plan["inputs"]
    manifest = json.loads(read_pin(pins["sealed_replay_manifest"]))
    for key in ("video_timing_receipt", "audio_clock_receipt"):
        item = pins[key]
        require(manifest["files"][Path(item["path"]).name] == {name: item[name] for name in ("sha256", "bytes")},
                "Prior original AV manifest input pin differs")
    video = json.loads(read_pin(pins["video_timing_receipt"]))
    clock = json.loads(read_pin(pins["audio_clock_receipt"]))
    wav = pins["original_utterance_wav"]
    original = plan["original_audio"]
    require(all(video[key] == clock[key] == plan[key] for key in ("sample_id", "case_id", "partition", "fixed_target_class"))
            and clock["eligibility"] == video["numerical_exclusion_status"] == plan["eligibility"] == "excluded_quality_gate"
            and clock["controls_executed"] is video["controls_executed"] is False
            and clock["local_source_audio_clock_agreement"] is True
            and clock["selected_dialogue_pcm_exact_at_best_lag"] is True
            and clock["selected_channels"] == {"avi": 0, "dialogue": 0}
            and clock["source_identities"]["utterance"]["sha256"] == video["original_source_audio_sha256"] == wav["sha256"]
            and clock["source_identities"]["utterance"]["bytes"] == wav["bytes"]
            and video["playback_wav_sha256"] == wav["sha256"]
            and clock["physical_lip_synchrony_verified"] is video["physical_lip_synchrony_verified"] is False
            and clock["physical_offset_applied"] is video["physical_offset_applied"] is False
            and clock["crop_half_open_samples"] == video["crop_half_open_samples"] == original["crop_utterance_samples_half_open"]
            and clock["reference_time_half_open"] == video["reference_time_half_open"] == original["dialogue_window_seconds_half_open"],
            "Prior F033 clock, source WAV or numerical exclusion differs")
    first, stop = original["crop_utterance_samples_half_open"]
    rate = original["rate_hz"]
    with wave.open(BytesIO(read_pin(wav))) as stream:
        require((stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getnframes(), stream.getcomptype())
                == (1, 2, 16000, original["utterance_frames"], "NONE") and 0 <= first < stop <= stream.getnframes(),
                "Original mono PCM16 waveform layout differs")
        stream.setpos(first)
        crop = stream.readframes(stop - first)
    require(len(crop) == 2 * (stop - first) and sha(crop) == original["crop_pcm_sha256"] == clock["original_crop_pcm_sha256"],
            "Exact frozen PCM crop differs")

    frames = video["video"]["frames"]
    tick = Fraction(video["video"]["track_time_base"])
    start, end = map(Fraction, original["dialogue_window_seconds_half_open"])
    period = Fraction(plan["projection"]["native_frame_period_seconds"])
    require(video["video"]["source_frames_interpolated"] is False and video["video"]["audio_stream_count"] == 0
            and tick == Fraction(plan["projection"]["video_track_time_base"])
            and len(frames) == video["video"]["frame_count"] == plan["projection"]["native_video_receipt_rows"]
            and end - start == Fraction(stop - first, rate), "Exact replay timing metadata differs")
    cursor, previous = 0, None
    for frame in frames:
        source_time = Fraction(frame["source_time_rational_seconds"])
        duration = frame["preview_duration_ticks"]
        require(frame["preview_pts_ticks"] == cursor and 0 < duration * tick <= period
                and cursor * tick == max(Fraction(0), source_time - start)
                and (previous is None or (frame["display_ordinal"] == previous[0] + 1 and source_time - previous[1] == period)),
                "Sealed source/replay half-open frame interval differs")
        previous = frame["display_ordinal"], source_time
        cursor += duration
    require(cursor * tick == end - start, "Exact picture and audio replay endpoints differ")
    return [sample for (sample,) in struct.iter_unpack("<h", crop)], frames, tick, start


def event_timing(helper, center, rate, width, frames, tick, start, length, shift=Fraction(0)):
    center_s = Fraction(center, rate) + shift
    bracket = center_s - Fraction(width, rate), center_s + Fraction(width, rate)
    require(0 <= bracket[0] < bracket[1] <= length, "Acoustic evidence bracket leaves frozen replay")
    return dict(playback_center_exact_s=str(center_s), playback_bracket_exact_s=list(map(str, bracket)),
                dialogue_bracket_exact_s=[str(start + item) for item in bracket],
                native_interval_overlaps=helper.native_overlaps(bracket, frames, tick))


def event(helper, row, identifier, rate, width, frames, tick, start, length):
    center = row["center_sample"]
    metrics = dict(row)
    for key in ("pre", "post", "persistence"):
        metrics[f"{key}_rms_pcm_units"] = sqrt(row[f"{key}_square_sum"] / width)
    return dict(id=identifier, center_sample=center, bracket_samples=[center - width, center + width],
                before_samples=[center - width, center], after_samples=[center, center + width],
                persistence_samples=[center + width, center + 2 * width], feature=metrics,
                **event_timing(helper, center, rate, width, frames, tick, start, length))


def build():
    raw = REGISTRATION.read_bytes()
    require(sha(raw) == REGISTRATION_SHA, "Acoustic registration changed")
    plan = json.loads(raw)
    require(plan["case_id"] == CASE and plan["sample_id"] == SAMPLE and plan["partition"] == "train"
            and plan["original_audio"]["crop_utterance_samples_half_open"] == [0, 35546], "Unexpected F033 work scope")
    helper = load_rules(plan)
    pcm, frames, tick, start = source_data(plan)
    feature, controls = plan["acoustic_rule"], plan["controls"]
    rate, width = plan["original_audio"]["rate_hz"], feature["window_samples"]
    length = Fraction(len(pcm), rate)
    rows = helper.lattice(pcm, feature)
    candidates = helper.choose_candidates(rows, feature)
    quiet, quiet_pool = helper.quiet_matches(rows, candidates, controls)
    shifts = tuple(map(Fraction, controls["shift_offsets_exact_seconds"]))
    require(shifts == tuple(sign * 2 * Fraction(plan["projection"]["native_frame_period_seconds"]) for sign in (-1, 1)),
            "Frozen two-frame timing placebos differ")
    events = []
    for index, (candidate, control) in enumerate(zip(candidates, quiet, strict=True), 1):
        item = event(helper, candidate, f"A{index:02d}", rate, width, frames, tick, start, length)
        item["quiet_control"] = (event(helper, control, f"Q{index:02d}", rate, width, frames, tick, start, length)
                                 if control is not None else None)
        item["shifted_controls"] = [dict(id=f"S{index:02d}{'L' if shift < 0 else 'R'}", shift_exact_s=str(shift),
                                         **event_timing(helper, candidate["center_sample"], rate, width, frames, tick, start, length, shift))
                                    for shift in shifts]
        events.append(item)
    return dict(schema_version=1, work_package=plan["work_package"], case_id=CASE, sample_id=SAMPLE,
                partition="train", eligibility=plan["eligibility"], registration_sha256=REGISTRATION_SHA, inputs=plan["inputs"],
                rate_hz=rate, original_pcm_sha256=plan["original_audio"]["crop_pcm_sha256"],
                original_crop_utterance_samples_half_open=plan["original_audio"]["crop_utterance_samples_half_open"],
                dialogue_window_seconds_half_open=plan["original_audio"]["dialogue_window_seconds_half_open"],
                video_track_time_base=str(tick), native_frame_period_seconds=plan["projection"]["native_frame_period_seconds"],
                events=events, lattice=rows, summary=dict(lattice_positions=len(rows),
                    qualifying_positions=sum(row["qualifies_as_rise"] for row in rows), selected_events=len(events),
                    quiet_pool_positions=quiet_pool, quiet_controls=sum(item["quiet_control"] is not None for item in events),
                    shifted_controls=sum(len(item["shifted_controls"]) for item in events)),
                scope="Acoustic-only exact original PCM RMS-rise candidates and matched controls with exact frame-interval projection. The 40 ms bracket is descriptive and does not estimate acoustic onset, phoneme or visual timing.",
                visual_frames_read=0, visual_reviews_read=0, model_calls=0, archive_member_reads=0,
                physical_lip_synchrony_verified=False, physical_lag_estimated=False, physical_offset_applied=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = build()
    raw = (json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    if args.check:
        require(OUTPUT.read_bytes() == raw, "Sealed F033 acoustic-only result differs")
    else:
        with OUTPUT.open("xb") as stream:
            stream.write(raw)
    print(json.dumps(dict(acoustic_sealed=True, sha256=sha(raw), visual_inputs_read=0)))


if __name__ == "__main__":
    main()
