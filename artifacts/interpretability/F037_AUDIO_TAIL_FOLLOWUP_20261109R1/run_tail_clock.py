"""One preregistered F037 source-clock comparison with physically available halo."""
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import wave

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from analysis.interpretability.f002_av_stream_audit import audit_avi_headers
from analysis.interpretability.f002_source_audio_clock import Budget, extract_pcm_window, lag_curve, read_wave_window, stat

REGISTRATION = HERE / "registration_R1.json"
REGISTRATION_SHA = "b47aaed598c6ca8c7cdf2fa34615cb088f650e8d26d813708c7f827482de5e73"
RESULT = HERE / "result_R1.json"
FAILURE = HERE / "failure_R1.json"
HARD_SECONDS = 60
SAMPLE = "Ses02F_impro07_F037"
RATE = 16000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pinned_json(pin):
    raw = (ROOT / pin["path"]).read_bytes()
    require(sha(raw) == pin["sha256"], "Registered evidence SHA differs: " + pin["path"])
    return json.loads(raw)


def save_new(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    require(json.loads(path.read_bytes()) == data, f"{path.name} readback differs")


def exact(value):
    return f"{value.numerator}/{value.denominator}"


def read_registration():
    require(HERE == ROOT / "artifacts/interpretability/F037_AUDIO_TAIL_FOLLOWUP_20261109R1",
            "Unexpected endpoint follow-up scope")
    raw = REGISTRATION.read_bytes()
    require(sha(raw) == REGISTRATION_SHA, "Endpoint registration SHA differs")
    plan = json.loads(raw)
    require(plan["sample_id"] == SAMPLE and plan["partition"] == "val" and plan["permitted_attempts"] == 1
            and plan["limits"]["hard_seconds"] == HARD_SECONDS and plan["case_retries_authorized"] == 0
            and plan["other_case_rechecks"] == 0 and plan["validation_inference_withheld"],
            "Endpoint follow-up registration differs")
    return plan


def base_result(plan):
    shared = {key: plan[key] for key in (
        "sample_id", "case_id", "partition", "fixed_target_class", "frozen_queue_sha256",
        "reference_time_half_open", "approximate_reference_seconds", "crop_half_open_samples", "reference_sample_count",
        "original_halo_time_half_open", "halo_time_half_open", "original_measurement")}
    return dict(**shared, schema_version=1, work_package=plan["work_package"], registration_sha256=REGISTRATION_SHA,
        producer_sha256=sha(Path(__file__).read_bytes()), original_failure_retained=True, other_case_rechecks=0,
        validation_inference_withheld=True, validation_model_calls=0, video_decodes=0, physical_offset_applied=False,
        physical_lip_synchrony_verified=False, ROI_identity_verified=False, trained_visual_parent_bound=False)


def bind_prior_evidence(plan):
    r1 = pinned_json(plan["original_measurement"])
    protocol = pinned_json(plan["original_registration"])
    diagnosis = pinned_json(plan["tail_diagnosis"])
    pinned_json(plan["source_extraction_receipt"])
    row, = (item for item in r1["results"] if item["sample_id"] == SAMPLE)
    require(row["case_id"] == plan["case_id"] and row["status"] == "source_clock_measurement_failed"
            and row["error_message"] == "Incomplete registeredPCM window" and not row["local_source_audio_clock_agreement"]
            and row["crop_half_open_samples"] == plan["crop_half_open_samples"]
            and row["source_identities"] == plan["source_identities"]
            and row["reference_time_half_open"] == plan["reference_time_half_open"]
            and r1["validation_inference_withheld"] and r1["validation_model_calls"] == 0,
            "Historical F037 failure or fixed source changed")
    require(plan["threshold"] == protocol["threshold"] and plan["resample"] == protocol["resample"]
            and plan["decision_rule"] == protocol["decision_rule"] and plan["rounding"] == protocol["absolute_time"]
            and plan["independent_check"] == protocol["independent_check"]
            and plan["original_halo_time_half_open"] == diagnosis["frozen_requested_halo_half_open_seconds"]
            and plan["halo_time_half_open"] == diagnosis["proposed_future_check"]["suggested_half_open_halo_seconds"],
            "Endpoint scientific protocol or proposed interval differs")
    for file, digest in (plan["helper_sources"] | plan["scipy_implementation_sources"]).items():
        require(sha((ROOT / file).read_bytes()) == digest, "Registered implementation differs: " + file)


def verified_source(identity, check_time):
    path = ROOT / identity["path"]
    before = stat(path)
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ROOT)
            and all(identity[k] == v for k, v in before.items()), f"Source identity differs: {path.name}")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while raw := source.read(1024**2):
            check_time()
            digest.update(raw)
    require(digest.hexdigest() == identity["sha256"] and stat(path) == before, f"Source SHA/stat differs: {path.name}")
    return path, before


def comparison_budget(plan, count, started):
    limits = plan["limits"]
    threshold = plan["threshold"]
    return Budget(dict(reference_samples=count, maximum_worker_seconds=limits["maximum_worker_seconds"],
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


def endpoints(plan, avi, dialogue):
    header = audit_avi_headers(avi)
    streams = header["streams"]
    require(header["stat_unchanged"] and [row["type"] for row in streams] == ["vids", "auds"], "Expected original AVI stream pair")
    audio = streams[1]
    layout = audio["stream_format"]
    require(audio["start"] == 0 and (audio["scale"], audio["rate"]) == (4, 88200)
            and (layout["format_tag"], layout["channels"], layout["samples_per_second"],
                 layout["block_align"], layout["bits_per_sample"]) == (1, 2, 22050, 4, 16),
            "Original AVI PCM stream geometry differs")
    with wave.open(str(dialogue), "rb") as wav:
        require((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (2, 2, RATE), "Original dialogue WAV geometry differs")
        wav_count = wav.getnframes()
    require(audio["length"] == plan["pcm_sources"]["avi"]["declared_frames"]
            and wav_count == plan["pcm_sources"]["dialogue"]["declared_frames"], "Original PCM end headers differ")
    shortest = min(Fraction(audio["length"], 22050), Fraction(wav_count, RATE))
    start = Fraction(plan["original_halo_time_half_open"][0])
    end = Fraction(math.floor(shortest * 2), 2)
    require([exact(start), exact(end)] == plan["halo_time_half_open"] == ["202/1", "409/2"],
            "Physically bounded registered halo differs")
    return header, start, end


def support(plan, center, count, halo_start, halo_end, np, firwin):
    policy = plan["filter_support_rule"]
    up, down = policy["up"], policy["down"]
    half = 10 * max(up, down)
    prepad = down - half % down
    preremove = (half + prepad) // down
    require((up, down, half, prepad, preremove) == (320, 441, policy["fir_half_len_at_upsampled_rate"],
              policy["scipy_prepad"], policy["scipy_preremove"]), "Frozen SciPy padding/reduction relation differs")
    taps = firwin(2 * half + 1, 1.0 / max(up, down), window=("kaiser", 5.0))
    require(taps.shape == (policy["taps"],) and taps.dtype == np.float64 and np.isfinite(taps).all()
            and taps[half] > 0,
            "Actual SciPy FIR design differs from registered support")
    relative_first = center + plan["threshold"]["search"][0]
    relative_end = center + plan["threshold"]["search"][1] + count
    halo_native = [halo_start * 22050, halo_end * 22050]
    halo_wav = [halo_start * RATE, halo_end * RATE]
    require(all(value.denominator == 1 for value in halo_native + halo_wav), "Halo source grid differs")
    native_input_lo = -(-(relative_first * down - half) // up)
    native_input_end = ((relative_end - 1) * down + half) // up + 1
    require(0 <= relative_first < relative_end <= halo_wav[1] - halo_wav[0]
            and 0 <= native_input_lo < native_input_end <= halo_native[1] - halo_native[0],
            "Full lag search or FIR taps reach unavailable source samples")
    native_origin = int(halo_native[0])
    return dict(search_output_samples_relative_half_open=[relative_first, relative_end],
        avi_fir_input_samples_relative_half_open=[native_input_lo, native_input_end],
        avi_fir_input_samples_source_half_open=[native_origin + native_input_lo, native_origin + native_input_end],
        avi_read_samples_source_half_open=list(map(int, halo_native)), dialogue_read_samples_source_half_open=list(map(int, halo_wav)),
        avi_native_left_guard_samples=native_input_lo,
        avi_native_right_guard_samples=int(halo_native[1] - halo_native[0]) - native_input_end,
        taps=policy["taps"], nonzero_taps=int(np.count_nonzero(taps)), prepad=prepad, pre_remove=preremove,
        scaled_fir_taps_f64le_sha256=sha((taps * up).astype("<f8", copy=False).tobytes()),
        searched_output_depends_on_zero_padding=False)


def measure(plan):
    import numpy as np
    import scipy
    from scipy.signal import firwin, resample_poly

    started = time.monotonic()
    require(dict(numpy=np.__version__, scipy=scipy.__version__) == plan["numeric_runtime"]
            and Path(scipy.__file__).resolve() == ROOT / ".venv/Lib/site-packages/scipy/__init__.py"
            and firwin.__module__ == "scipy.signal._fir_filter_design"
            and resample_poly.__module__ == "scipy.signal._signaltools",
            "Registered numeric runtime or actual source dispatch differs")
    bind_prior_evidence(plan)
    count = plan["reference_sample_count"]
    budget = comparison_budget(plan, count, started)
    sources = {role: verified_source(identity, budget.check) for role, identity in plan["source_identities"].items()}
    avi, dialogue, utterance = (sources[role][0] for role in ("avi", "dialogue", "utterance"))
    header, halo_start, halo_end = endpoints(plan, avi, dialogue)
    ref_start, ref_end = map(Fraction, plan["reference_time_half_open"])
    first, end = plan["crop_half_open_samples"]
    require((first, end, count) == (0, 26239, 26239) and ref_end - ref_start == Fraction(count, RATE), "Frozen PCM crop differs")
    rounded = round(ref_start * RATE)
    center = rounded - int(halo_start * RATE)
    coverage = support(plan, center, count, halo_start, halo_end, np, firwin)
    native_lo, native_end = coverage["avi_read_samples_source_half_open"]
    wav_lo, wav_end = coverage["dialogue_read_samples_source_half_open"]
    avi_raw, extraction = extract_pcm_window(avi, header["movi_payloads"], start_frame=native_lo, end_frame=native_end, budget=budget)
    dialogue_raw, _ = read_wave_window(dialogue, wav_lo, wav_end - wav_lo, dict(channels=2, rate=RATE), budget)
    pcm, _ = read_wave_window(utterance, first, count, dict(channels=1, rate=RATE), budget)
    require((len(avi_raw), len(dialogue_raw), len(pcm)) == (4 * (native_end - native_lo), 4 * (wav_end - wav_lo), 2 * count),
            "Actual PCM extraction sizes differ")
    export = plan["existing_original_export"]
    path = ROOT / export["repo_relative_path"]
    require(sha(path.read_bytes()) == export["sha256"] and sha(pcm) == export["pcm_sha256"], "Existing exact PCM replay differs")
    with wave.open(str(path), "rb") as wav:
        require((wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) == (1, 2, RATE, count)
                and wav.readframes(count) == pcm, "Original replay PCM does not bind the unchanged reference")
    avi_native = np.frombuffer(avi_raw, dtype="<i2").reshape(-1, 2).astype(np.float64)
    avi_clock = resample_poly(avi_native, 320, 441, axis=0, window=("kaiser", 5.0), padtype="constant", cval=0)
    dialogue_pcm = np.frombuffer(dialogue_raw, dtype="<i2").reshape(-1, 2)
    dialogue_clock = dialogue_pcm.astype(np.float64)
    original_pcm = np.frombuffer(pcm, dtype="<i2")
    original_clock = original_pcm.astype(np.float64)
    require(avi_clock.shape == dialogue_clock.shape == (wav_end - wav_lo, 2), "Resampled source halo size differs")
    pairs = {}
    direct_error = 0.0

    def compare(name, candidate, reference):
        nonlocal direct_error
        budget.check()
        metric, _, _ = lag_curve(candidate, reference, center, budget.policy)
        for lag_key, score_key in (("best_lag_samples", "signed_peak_correlation"),
                                   ("secondary_best_lag_samples", "secondary_peak_correlation")):
            lag = metric.get(lag_key)
            if lag is None:
                continue
            segment = candidate[center + lag:center + lag + count]
            a, b = segment - segment.mean(), reference - reference.mean()
            error = abs(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))) - metric[score_key])
            require(error <= 1e-10, "Independent direct Pearson does not reproduce the FFT peak")
            direct_error = max(direct_error, error)
        pairs[name] = metric

    for i in range(2):
        compare(f"avi{i}_utterance", avi_clock[:, i], original_clock)
        compare(f"dialogue{i}_utterance", dialogue_clock[:, i], original_clock)
        for d in range(2):
            compare(f"avi{i}_dialogue{d}", avi_clock[:, i], dialogue_clock[center:center + count, d])
    candidates = {role: [i for i in range(2) if pairs[f"{role}{i}_utterance"]["thresholds_pass"]] for role in ("avi", "dialogue")}
    selected = None
    passed = False
    delta = None
    exact_dialogue = None
    if len(candidates["avi"]) == len(candidates["dialogue"]) == 1:
        a, d = candidates["avi"][0], candidates["dialogue"][0]
        selected = dict(avi=a, dialogue=d)
        wav_lag = pairs[f"dialogue{d}_utterance"]["best_lag_samples"]
        delta = abs(pairs[f"avi{a}_utterance"]["best_lag_samples"] - wav_lag)
        passed = pairs[f"avi{a}_dialogue{d}"]["thresholds_pass"] and delta <= plan["threshold"]["maximum_pair_lag_difference"]
        exact_dialogue = bool(np.array_equal(dialogue_pcm[center + wav_lag:center + wav_lag + count, d], original_pcm))
    for path, before in sources.values():
        require(stat(path) == before, "Original source changed during supplemental comparison")
    identity_bytes = sum(row["bytes"] for row in plan["source_identities"].values())
    require(identity_bytes + budget.total <= plan["limits"]["maximum_source_identity_plus_payload_bytes"],
            "Endpoint original bytes cap exceeded")
    require("torch" not in sys.modules, "Unexpected model runtime")
    budget.check()
    return dict(**base_result(plan), status="passed_local_source_audio_clock" if passed else "inconclusive_or_mismatch_under_frozen_thresholds",
        local_source_audio_clock_agreement=bool(passed), selected_channels=selected, qualifying_channels=candidates,
        pairs=pairs, lag_search_support=coverage, selected_reference_lag_difference_samples=delta,
        selected_dialogue_pcm_exact_at_best_lag=exact_dialogue,
        rounded_expected_sample=rounded, roundoff_samples=exact(Fraction(rounded) - ref_start * RATE),
        threshold=plan["threshold"], extraction=extraction, exact_identity_hash_bytes=identity_bytes, extraction_explicit_read_bytes=budget.total,
        direct_pearson_peak_max_error=direct_error, runtime=dict(**plan["numeric_runtime"], elapsed_seconds=time.monotonic()-started),
        source_identities=plan["source_identities"], replay_media_unchanged=True, source_clock_shift_applied=False,
        supplemental_attempts=1, completed_channel_comparisons=len(pairs))


def fail(plan, error_type, error_message):
    result = dict(**base_result(plan), status="source_clock_measurement_failed", local_source_audio_clock_agreement=False,
        selected_channels=None, pairs={}, lag_search_support=None, error_type=error_type, error_message=error_message,
        supplemental_attempts=1, completed_channel_comparisons=None)
    save_new(FAILURE, result)
    save_new(RESULT, result)
    print(json.dumps(dict(status=result["status"], result_sha256=sha(RESULT.read_bytes()))), flush=True)


if __name__ == "__main__":
    plan = read_registration()
    require(not RESULT.exists() and not FAILURE.exists(), "The single registered F037 follow-up attempt is already used")
    if sys.argv[1:] == ["--run"]:
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        try:
            process = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--child"], cwd=ROOT,
                                     env=env, timeout=HARD_SECONDS, check=False)
        except subprocess.TimeoutExpired:
            fail(plan, "TimeoutExpired", "The single F037 follow-up exceeded its external hard deadline")
            raise SystemExit(1)
        if process.returncode and not RESULT.exists() and not FAILURE.exists():
            fail(plan, "SubprocessExit", f"The single F037 follow-up exited with code {process.returncode}")
        raise SystemExit(process.returncode)
    if sys.argv[1:] == ["--child"]:
        try:
            result = measure(plan)
        except Exception as error:
            fail(plan, type(error).__name__, str(error))
            raise SystemExit(1)
        save_new(RESULT, result)
        print(json.dumps(dict(status=result["status"], result_sha256=sha(RESULT.read_bytes()))), flush=True)
    else:
        raise SystemExit("Choose --run")
