"""Audit six fixed validation source-audio clocks and save their original PCM crops."""
from collections import Counter
from fractions import Fraction
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
import wave

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from analysis.interpretability.f002_av_stream_audit import audit_avi_headers
from analysis.interpretability.f002_source_audio_clock import Budget, extract_pcm_window, lag_curve, read_wave_window, stat

PLAN_PATH = HERE / "audio_clock_registration_R1.json"
PLAN_SHA = "c2a498aa792fd0561a43c497826f37d48f53c0db1eff20e564198eeaf3d59a83"
OUTPUT = HERE / "audio_clock_R1.json"
MEDIA = HERE / "source_media"
RATE = 16000
HARD_SECONDS = 60
ANNOTATION = re.compile(r"\[\s*(\d+\.\d+)\s*-\s*(\d+\.\d+)\s*\]")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pinned_json(path, digest):
    raw = path.read_bytes()
    require(sha(raw) == digest, f"Pin differs: {path.name}")
    return json.loads(raw)


def exact(value):
    return f"{value.numerator}/{value.denominator}"


def relative(path):
    return path.relative_to(ROOT).as_posix()


def annotation_for(sample, item):
    path = ROOT / item["path"]
    raw = path.read_bytes()
    require(sha(raw) == item["sha256"], f"Original text pin differs: {path.name}")
    token = re.compile(r"(?<![\w])" + re.escape(sample) + r"(?![\w])")
    lines = [line for line in raw.decode("utf-8-sig").splitlines() if token.search(line)]
    match = ANNOTATION.search(lines[0]) if len(lines) == 1 else None
    require(match, f"Unique original utterance annotation required: {sample}")
    return tuple(map(Fraction, match.groups()))


def validate_metadata():
    require(HERE == ROOT / "artifacts/interpretability/FROZEN_VAL_REMAINING_MEDIA_20261109R1", "Unexpected output scope")
    plan = pinned_json(PLAN_PATH, PLAN_SHA)
    queue = pinned_json(ROOT / plan["frozen_queue_path"], plan["frozen_queue_sha256"])["cases"]
    previous = plan["prior_registration"]
    old_plan = pinned_json(ROOT / previous["path"], previous["sha256"])
    result_pin = plan["prior_result"]
    old_result = pinned_json(ROOT / result_pin["path"], result_pin["sha256"])
    previous_samples = {case["sample_id"] for case in old_plan["cases"]}
    require(previous_samples == set(plan["previously_accepted_samples"])
            == {row["sample_id"] for row in old_result["results"]}
            and plan["threshold"] == old_plan["threshold"] and plan["resample"] == old_plan["resample"]
            and plan["absolute_time"] == old_plan["absolute_time"] and plan["extraction"] == old_plan["extraction"],
            "Prior scientific clock protocol differs")
    require(len(queue) == 32 and sum(row["partition"] == "val" for row in queue) == 8, "Frozen queue scope differs")
    expected = [row for row in queue if row["partition"] == "val" and row["sample_id"] not in previous_samples]
    require(len(expected) == len(plan["cases"]) == 6 and len(plan["source_members"]) == 8, "New frozen roster differs")
    for case, row in zip(plan["cases"], expected):
        sample = case["sample_id"]
        require(case["case_id"] == row["case_id"] and sample == row["sample_id"]
                and case["partition"] == row["partition"] == "val" and not row["launch_authorized"]
                and row["model_or_gradient_or_control_status"] == "not_executed"
                and case["speaker"] == row["speaker"] and case["fixed_target_class"] == row["fixed_target_class"]
                and case["crop"] == [row["source_crop_first_sample"], row["source_crop_end_sample_exclusive"]]
                and row["sample_rate"] == RATE and case["utterance_sha256"] == row["source_audio_sha256"]
                and ROOT / case["utterance_path"] == Path(row["source_audio_path"]), f"Frozen queue row differs: {sample}")
        require(case["dialogue"] == sample.rsplit("_", 1)[0] and case["expected_dialogue_channel"] is None,
                f"Unregistered dialogue or channel assertion: {sample}")
        for source in case["source_text_inputs"].values():
            require(annotation_for(sample, source) == tuple(map(Fraction, case["annotation"])),
                    f"Original annotation differs: {sample}")
        annotation_start = Fraction(case["annotation"][0])
        times = [annotation_start + Fraction(sample_index, RATE) for sample_index in case["crop"]]
        require([exact(value) for value in times] == case["reference_time_half_open"]
                and [float(value) for value in times] == case["approximate_reference_seconds"], f"Window pin differs: {sample}")
    for path, digest in plan["helper_sources"].items():
        require(sha((ROOT / path).read_bytes()) == digest, f"Prior bounded audio helper differs: {path}")
    inventory = plan["source_archive_inventory"]
    require(sha((ROOT / inventory["path"]).read_bytes()) == inventory["sha256"], "Original archive inventory differs")
    return plan


def checked_identity(path, expected, check_time):
    before = stat(path)
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ROOT)
            and before["bytes"] == expected["bytes"], f"Original source path or size differs: {path.name}")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while data := source.read(1024**2):
            check_time()
            digest.update(data)
    require(digest.hexdigest() == expected["sha256"] and stat(path) == before, f"Original source SHA/stat differs: {path.name}")
    return dict(path=relative(path), sha256=digest.hexdigest(), **before)


def verify_archive_receipt(plan):
    path = HERE / plan["source_extraction_receipt"]
    require(path == MEDIA / "extraction_receipt_R1.json", "Unexpected extraction receipt path")
    raw = path.read_bytes()
    extraction = json.loads(raw)
    require(extraction["status"] == "eight_original_members_verified"
            and extraction["inventory_sha256"] == plan["source_archive_inventory"]["sha256"],
            "Registered eight-member extraction receipt differs")
    receipt_members = {row["path"]: {key: row[key] for key in ("member", "bytes", "sha256")}
                       for row in extraction["members"]}
    require(len(extraction["members"]) == 8 and receipt_members == plan["source_members"],
            "Extraction receipt source bytes differ from pre-registered members")
    return sha(raw)


def extraction_budget(plan, count, started):
    limits = plan["budget"]
    threshold = plan["threshold"]
    return Budget(dict(reference_samples=count, maximum_worker_seconds=limits["maximum_cpu_seconds"],
        maximum_total_read_bytes=limits["maximum_extraction_read_bytes_per_case"],
        maximum_seek_operations=limits["maximum_seek_operations_per_case"],
        maximum_extraction_header_bytes=limits["maximum_extraction_header_bytes_per_case"],
        maximum_list_depth=limits["maximum_list_depth"], maximum_chunk_headers=limits["maximum_chunk_headers_per_case"],
        maximum_audio_payload_bytes=limits["maximum_audio_payload_bytes_per_case"],
        lag_min_samples=threshold["search"][0], lag_max_samples=threshold["search"][1],
        uniqueness_exclusion_radius_samples=threshold["secondary_exclusion_samples"],
        signed_peak_correlation_minimum=threshold["correlation"],
        absolute_best_lag_maximum_samples=threshold["max_lag"],
        minimum_peak_minus_secondary=threshold["minimum_peak_gap"], output_rate=RATE), started)


def compare_source_clock(avi, dialogue, header, start, end, pcm, threshold, budget, np, resample_poly):
    streams = header["streams"]
    require(header["stat_unchanged"] and [row["type"] for row in streams] == ["vids", "auds"],
            "Two registered original AVI streams required")
    stream = streams[1]
    layout = stream["stream_format"]
    require(stream["start"] == 0 and (stream["scale"], stream["rate"]) == (4, 88200)
            and (layout["format_tag"], layout["channels"], layout["samples_per_second"],
                 layout["block_align"], layout["bits_per_sample"]) == (1, 2, 22050, 4, 16),
            "Registered original AVI PCM stream geometry differs")
    center = round(start * RATE)
    half_start = math.floor(2 * start) - 1
    half_end = math.ceil(2 * end) + 1
    local_center = center - half_start * (RATE // 2)
    avi_raw, extraction = extract_pcm_window(avi, header["movi_payloads"],
        start_frame=half_start * 11025, end_frame=half_end * 11025, budget=budget)
    wav_raw, _ = read_wave_window(dialogue, half_start * 8000, (half_end - half_start) * 8000,
                                  dict(channels=2, rate=RATE), budget)
    avi_native = np.frombuffer(avi_raw, dtype="<i2").reshape(-1, 2).astype(np.float64)
    avi_aligned = resample_poly(avi_native, 320, 441, axis=0, window=("kaiser", 5.0), padtype="constant", cval=0)
    dialogue_i16 = np.frombuffer(wav_raw, dtype="<i2").reshape(-1, 2)
    dialogue_aligned = dialogue_i16.astype(np.float64)
    original_i16 = np.frombuffer(pcm, dtype="<i2")
    utterance_ref = original_i16.astype(np.float64)
    count = len(utterance_ref)
    require(avi_aligned.shape == dialogue_aligned.shape == ((half_end - half_start) * 8000, 2),
            "Original audio comparison halo shape differs")
    pairs = {}
    direct_error = 0.0

    def compare(name, candidate, reference):
        nonlocal direct_error
        budget.check()
        metric, _, _ = lag_curve(candidate, reference, local_center, budget.policy)
        for lag_key, score_key in (("best_lag_samples", "signed_peak_correlation"),
                                   ("secondary_best_lag_samples", "secondary_peak_correlation")):
            lag = metric.get(lag_key)
            if lag is None:
                continue
            segment = candidate[local_center + lag:local_center + lag + count]
            a, b = segment - segment.mean(), reference - reference.mean()
            direct = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
            error = abs(direct - metric[score_key])
            require(error <= 1e-10, "Direct centered Pearson differs from FFT peak")
            direct_error = max(direct_error, error)
        pairs[name] = metric

    for channel in range(2):
        compare(f"avi{channel}_utterance", avi_aligned[:, channel], utterance_ref)
        compare(f"dialogue{channel}_utterance", dialogue_aligned[:, channel], utterance_ref)
        for other in range(2):
            compare(f"avi{channel}_dialogue{other}", avi_aligned[:, channel],
                    dialogue_aligned[local_center:local_center + count, other])
    avi_pass = [channel for channel in range(2) if pairs[f"avi{channel}_utterance"]["thresholds_pass"]]
    dialogue_pass = [channel for channel in range(2) if pairs[f"dialogue{channel}_utterance"]["thresholds_pass"]]
    selected = None
    passed = False
    delta = None
    exact_dialogue_at_selected_lag = None
    if len(avi_pass) == len(dialogue_pass) == 1:
        a, d = avi_pass[0], dialogue_pass[0]
        selected = dict(avi=a, dialogue=d)
        wav_lag = pairs[f"dialogue{d}_utterance"]["best_lag_samples"]
        delta = abs(pairs[f"avi{a}_utterance"]["best_lag_samples"] - wav_lag)
        passed = pairs[f"avi{a}_dialogue{d}"]["thresholds_pass"] and delta <= threshold["maximum_pair_lag_difference"]
        exact_dialogue_at_selected_lag = bool(np.array_equal(
            dialogue_i16[local_center + wav_lag:local_center + wav_lag + count, d], original_i16))
    return dict(rounded_expected_sample=center, roundoff_samples=exact(Fraction(center) - start * RATE),
                halo_time_half_open=[exact(Fraction(half_start, 2)), exact(Fraction(half_end, 2))],
                selected_channels=selected, qualifying_channels=dict(avi=avi_pass, dialogue=dialogue_pass),
                selected_reference_lag_difference_samples=delta,
                selected_dialogue_pcm_exact_at_best_lag=exact_dialogue_at_selected_lag,
                local_source_audio_clock_agreement=bool(passed), status="passed_local_source_audio_clock" if passed
                else "inconclusive_or_mismatch_under_frozen_thresholds",
                video_stream_header=streams[0], audio_stream_header=stream, extraction=extraction,
                direct_pearson_peak_max_error=direct_error, pairs=pairs)


def wav_file(pcm, count):
    output = BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setparams((1, 2, RATE, count, "NONE", "not compressed"))
        stream.writeframes(pcm)
    return output.getvalue()


def run():
    import numpy as np
    import scipy
    from scipy.signal import resample_poly

    started = time.monotonic()
    require((np.__version__, scipy.__version__) == ("2.2.6", "1.15.3"), "Registered numeric runtime differs")
    plan = validate_metadata()

    def check_time():
        require(time.monotonic() - started <= plan["budget"]["maximum_cpu_seconds"], "Audio-clock cooperative deadline exceeded")

    archive_receipt_sha = verify_archive_receipt(plan)
    destinations = [HERE / case["sample_id"] / "original.wav" for case in plan["cases"]]
    require(not OUTPUT.exists() and all(not path.exists() for path in destinations), "Use a new immutable output")
    expected = {MEDIA / name: entry for name, entry in plan["source_members"].items()}
    expected.update({ROOT / case["utterance_path"]: {"bytes": case["utterance_bytes"], "sha256": case["utterance_sha256"]}
                     for case in plan["cases"]})
    identity_total = sum(entry["bytes"] for entry in expected.values())
    require(len(expected) == 14 and identity_total <= plan["budget"]["maximum_total_identity_bytes"], "Original identity byte cap exceeded")
    identities = {path: checked_identity(path, entry, check_time) for path, entry in expected.items()}
    results, exports = [], []
    header_by_avi = {}
    for case, destination in zip(plan["cases"], destinations):
        check_time()
        dialogue_id = case["dialogue"]
        avi, dialogue = MEDIA / (dialogue_id + ".avi"), MEDIA / (dialogue_id + ".wav")
        utterance = ROOT / case["utterance_path"]
        first, last = case["crop"]
        count = last - first
        start, end = map(Fraction, case["reference_time_half_open"])
        file_identities = {name: identities[path] for name, path in (("avi", avi), ("dialogue", dialogue), ("utterance", utterance))}
        budget = extraction_budget(plan, count, started)
        pcm, utterance_format = read_wave_window(utterance, first, count, dict(channels=1, rate=RATE), budget)
        require(len(pcm) == 2 * count, "Original registered WAV crop is incomplete")
        try:
            if avi not in header_by_avi:
                header_by_avi[avi] = audit_avi_headers(avi)
            comparison = compare_source_clock(avi, dialogue, header_by_avi[avi], start, end, pcm,
                                               plan["threshold"], budget, np, resample_poly)
        except (OSError, ValueError) as error:
            comparison = dict(selected_channels=None, local_source_audio_clock_agreement=False,
                              status="source_clock_measurement_failed", error_type=type(error).__name__,
                              error_message=str(error), pairs={})
        check_time()
        case_bytes = sum(entry["bytes"] for entry in file_identities.values())
        require(case_bytes + budget.total <= plan["budget"]["maximum_media_bytes_per_case"], "Per-case source byte cap exceeded")
        wav = wav_file(pcm, count)
        audio = dict(path=destination.relative_to(HERE).as_posix(), samples=count, sample_rate=RATE,
                     bytes=len(wav), sha256=sha(wav), pcm_sha256=sha(pcm), original_crop_pcm_exact=True)
        exports.append((destination, wav, pcm))
        original_start, original_end = map(Fraction, case["annotation"])
        results.append(dict(sample_id=case["sample_id"], case_id=case["case_id"], dialogue=dialogue_id,
            partition="val", fixed_target_class=case["fixed_target_class"], speaker=case["speaker"],
            crop_half_open_samples=case["crop"], reference_sample_count=count, original_annotation=case["annotation"],
            reference_time_half_open=case["reference_time_half_open"], approximate_reference_seconds=case["approximate_reference_seconds"],
            PCM_utterance_end_minus_annotation_seconds=exact(original_start + Fraction(utterance_format["total_frames"], RATE) - original_end),
            source_identities=file_identities, source_identity_bytes=case_bytes, extraction_explicit_read_bytes=budget.total,
            audio=audio, **comparison))
    for path, identity in identities.items():
        require(all(identity[key] == value for key, value in stat(path).items()), f"Original source changed after identity check: {path.name}")

    for destination, wav, pcm in exports:
        check_time()
        destination.parent.mkdir(exist_ok=True)
        require(destination.parent.resolve() == destination.parent, "Audio destination is not a direct package child")
        with destination.open("xb") as stream:
            stream.write(wav)
        require(destination.read_bytes() == wav, "Persisted WAV bytes differ")
        with wave.open(str(destination), "rb") as stream:
            require((stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getnframes())
                    == (1, 2, RATE, len(pcm) // 2) and stream.readframes(len(pcm) // 2) == pcm, "Persisted PCM crop differs")

    check_time()
    require("torch" not in sys.modules, "Unexpected model runtime imported")
    result = dict(schema_version=1, work_package=plan["work_package"], status="six_frozen_original_pcm_crops_and_local_clock_assessed",
        audio_clock_registration_sha256=PLAN_SHA, frozen_queue_sha256=plan["frozen_queue_sha256"],
        source_extraction_receipt_sha256=archive_receipt_sha, producer_sha256=sha(Path(__file__).read_bytes()),
        previously_accepted_cases_rerun=0, aggregate_unique_identity_hash_bytes=identity_total, unique_identity_files=len(expected),
        results=results, status_counts=Counter(row["status"] for row in results),
        runtime=dict(numpy=np.__version__, scipy=scipy.__version__, elapsed_seconds=time.monotonic() - started,
                     cooperative_seconds=plan["budget"]["maximum_cpu_seconds"], external_hard_seconds=HARD_SECONDS),
        validation_model_calls=0, video_decodes=0, original_validation_gate_unchanged=True, validation_inference_withheld=True,
        physical_lip_synchrony_verified=False, ROI_identity_verified=False, trained_visual_parent_bound=False,
        physical_offset_applied=False)
    with OUTPUT.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(result=OUTPUT.name, sha256=sha(OUTPUT.read_bytes()), status_counts=result["status_counts"])), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--metadata"]:
        plan = validate_metadata()
        print(json.dumps(dict(samples=[row["sample_id"] for row in plan["cases"]], metadata_admission=True, media_payload_reads=0)))
    elif sys.argv[1:] == ["--run"]:
        completed = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--child"], cwd=ROOT, timeout=HARD_SECONDS, check=False)
        raise SystemExit(completed.returncode)
    elif sys.argv[1:] == ["--child"]:
        run()
    else:
        raise SystemExit("Choose --metadata or --run")
