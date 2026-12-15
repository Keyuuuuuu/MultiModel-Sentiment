"""Run the C010 branch on Windows, trimming only this process's mapped pages between layers."""

import ctypes as c
from ctypes import wintypes as w
import sys
import time

import run_b2_raw_branch as runner


class ProcessMemory(c.Structure):
    _fields_ = [("size", w.DWORD), ("faults", w.DWORD)] + [
        (name, c.c_size_t) for name in (
            "peak_rss", "rss", "peak_paged_pool", "paged_pool",
            "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile",
        )
    ]


kernel = c.WinDLL("kernel32", use_last_error=True)
kernel.GetCurrentProcess.restype = w.HANDLE
kernel.K32GetProcessMemoryInfo.argtypes = [w.HANDLE, c.c_void_p, w.DWORD]
kernel.K32EmptyWorkingSet.argtypes = [w.HANDLE]
kernel.SetPriorityClass.argtypes = [w.HANDLE, w.DWORD]
process = kernel.GetCurrentProcess()
kernel.SetPriorityClass(process, 0x00004000)
deadline = time.monotonic() + 110
counters = ProcessMemory()
counters.size = c.sizeof(counters)
previous_max = 0
trim_count = 0
build_audio = runner.load_audio


def before_layer(_module, _args):
    global previous_max, trim_count
    if time.monotonic() > deadline:
        raise TimeoutError("Bounded CPU computation exceeded 110 seconds.")
    if not kernel.K32GetProcessMemoryInfo(process, c.byref(counters), counters.size):
        raise OSError(f"Unable to check process working set. WinError {c.get_last_error()}")
    previous_max = max(previous_max, counters.rss)
    if counters.rss > 640 * 1024**2:
        if not kernel.K32EmptyWorkingSet(process):
            raise OSError(f"Unable to trim process working set. WinError {c.get_last_error()}")
        trim_count += 1


def build_memory_bounded_audio(*args):
    if not kernel.K32EmptyWorkingSet(process):
        raise OSError(f"Cannot limit the process working set. WinError {c.get_last_error()}")
    model = build_audio(*args)
    for layer in model.backbone.encoder.layers:
        layer.register_forward_pre_hook(before_layer)
    return model


runner.load_audio = build_memory_bounded_audio
sys.argv.extend(("--branch", "audio"))
try:
    runner.main()
finally:
    print(f"Peak sampled RSS {previous_max / 1024**2:.0f} MiB; working set trims {trim_count}", flush=True)
