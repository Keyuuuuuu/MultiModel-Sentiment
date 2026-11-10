"""Frozen, stdlib-only successor: the fourteen OLD16 frames missing after native3.

No source media is accessed by this module. It supplies the same finite resource
limits to the new bootstrap, decoder core, supervisor and independent consumer.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCOPE_ID = "F002_NATIVE14_CPU_V1"
SOURCE_RELATIVE = "control_web/.local/iemocap_crop_capacity_probe_20261104R1/source_cache/Ses03F_impro01.avi"
SOURCE_MEMBER = "IEMOCAP_full_release/Session3/dialog/avi/DivX/Ses03F_impro01.avi"
SOURCE_SHA256 = "759fd0a92008813403e86fcb8f70ac1e536be7ad9f73a69ec06551f762245b63"
WORKER_RELATIVE = "analysis/interpretability/f002_native14_worker.py"
CORE_RELATIVE = "analysis/interpretability/f002_native14_core.py"
PROTOCOL_RELATIVE = "analysis/interpretability/f002_native14_protocol.py"
CONFIG_RELATIVE = "configs/interpretability_f002_native14_v1.json"
SOURCE_FILES = (
    "analysis/interpretability/f002_native14_scope.py", WORKER_RELATIVE, CORE_RELATIVE,
    PROTOCOL_RELATIVE, CONFIG_RELATIVE, "analysis/interpretability/endpoint_cohort_cpu_scope.py",
    "analysis/interpretability/windows_memory_job.py", "analysis/interpretability/f002_roi_native_admission.py",
)
OLD16 = (548, 551, 555, 558, 562, 565, 569, 572, 576, 579, 583, 586, 589, 593, 596, 600)
TARGETS = (551, 555, 558, 562, 565, 569, 572, 576, 579, 583, 586, 589, 593, 596)
PRIOR_YUV = {
    551: "18b9970642b8623519551ff6d304325aa1c3a77adefc5673d9f36d593bdd9f7c",
    555: "39042a01efdcc44cded68b5488b444c758d2a5d51dfba6c49b9e840213ae550a",
    558: "0f5b1f71268653f1cde8e96477f676c6ff3a511fecba808659d9aaacfce887c9",
    562: "df8ad26960c0376561e2c28e7c4e89fd23d1dde2123c48aea127a76ac19d9a90",
    565: "bb957e202a3c5874efe7a083fd9a2841b6dace5969eca8ad924ce97b74031503",
    569: "f0479c4228008a654079a8990a7f9960bfa637d9591988de49a1356dae638d5d",
    572: "6219ffab069a7d73146c8b32aab3256f5d7f8bcf8d10fdf968920622a0a28dd2",
    576: "d8c426b0e3c2e818b4e2608190c6f0909181df278eded6bf9865a213c0bc05e9",
    579: "d2c72bfa4940f609f8fdf926338372330b8fd4f42c7a5af76033f16b97f8b966",
    583: "7c437475a63f31494cd8744e97bf15ddaaac4935aa142fc80aa4af71e6b4a89b",
    586: "ef5ad45099abb3435ede12516cf439312fbbacf979efb4f741e96c82bb23aa9d",
    589: "ef9a8acc27ea5b87fe530aa2d47ca067f913b7de757c3de85f33cc7aa24b05e1",
    593: "73e021afcc648790b6322168c53ff5aeea82a5cdf402f2afca76b9c08fcb9dee",
    596: "f7f27d4a1d83c60677c29dedf1f653921d67c75022f33bcae66aee17dafdb2bb",
}
CLOCK = {551: (553, 2), 555: (557, 2), 558: (560, 2), 562: (564, 2), 565: (568, 3),
         569: (570, 2), 572: (573, 2), 576: (578, 2), 579: (582, 3), 583: (585, 2),
         586: (587, 2), 589: (590, 2), 593: (595, 2), 596: (599, 3)}
EVIDENCE = {
    "timeline": ("control_web/.local/iemocap_divx_presentation_all_20261104R1/Ses03F_impro01_timeline.json.gz", 48317,
                 "6a0b9dddb48365efd72267aa027738ed5b3fbb5ee85010309657ab48268bafdc"),
    "extraction": ("control_web/.local/iemocap_crop_capacity_probe_20261104R1/source_frame_extraction.json", 102467,
                   "e480b054c6005c16b89bbfb528359fc0eefa87d378269f97d57a2023e96895bb"),
    "source_manifest": ("control_web/.local/iemocap_crop_capacity_probe_20261104R1/source_cache_manifest.json", 12171,
                        "cee6654cb821a0fd756a83b20cab2141a15c67d96584d3d9deab29820ec7f9d0"),
}
MAX_OUTPUT_BYTES = 5242880
REPORT_RESERVE_BYTES = 65536
HANDSHAKE_ENV = "F002_NATIVE14_NONCE"
RESULT_FILENAME = "native14_result.json"
CLAIMS = dict(ROI_identity_verified=False, physical_lipsync_verified=False,
              global_AV_alignment_verified=False, trained_visual_parent_bound=False,
              new_native_output_is_trained_visual_analysis=False)


def expected_targets():
    return [dict(display_ordinal=n, width=720, height=480, pixel_format="yuv420p", source_YUV_sha256=PRIOR_YUV[n])
            for n in TARGETS]


def expected_policy():
    return dict(schema_version=1, scope_id=SCOPE_ID, sample_id="Ses03F_impro01_F002",
                target_display_ordinals=list(TARGETS), native_width_height=[720, 480],
                maximum_worker_seconds=10, maximum_process_commit_bytes=536870912,
                maximum_active_processes=1, kill_on_job_close=True,
                minimum_available_physical_bytes=1610612736, minimum_system_commit_headroom_bytes=1073741824,
                emergency_available_physical_bytes=536870912, emergency_system_commit_headroom_bytes=536870912,
                minimum_output_disk_free_bytes=67108864, maximum_total_output_bytes=MAX_OUTPUT_BYTES,
                maximum_log_bytes_each=65536, maximum_result_JSON_bytes=REPORT_RESERVE_BYTES,
                decoder_threads=1, av_version="19.0.2", hardware_acceleration=None, audio_decode=False,
                model_or_GPU_calls=0, source_rehash=False,
                source_authentication_scope="prior_full_SHA_plus_current_size_mtime_and_all_missing14_prior_YUV_equality",
                claims=CLAIMS.copy())
