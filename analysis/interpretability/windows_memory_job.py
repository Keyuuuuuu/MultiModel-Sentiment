"""Windows-only commit limit for an exact, newly created analysis worker.

This caps process committed memory, not physical RAM or file-backed working
set. Kill-on-close also prevents a surviving worker if its supervisor exits.
The caller must assign the child before sending its start handshake.
"""
import ctypes
from ctypes import wintypes
import os

class _BasicLimits(ctypes.Structure):
    _fields_=[('PerProcessUserTimeLimit',ctypes.c_longlong),('PerJobUserTimeLimit',ctypes.c_longlong),
        ('LimitFlags',wintypes.DWORD),('MinimumWorkingSetSize',ctypes.c_size_t),('MaximumWorkingSetSize',ctypes.c_size_t),
        ('ActiveProcessLimit',wintypes.DWORD),('Affinity',ctypes.c_size_t),('PriorityClass',wintypes.DWORD),('SchedulingClass',wintypes.DWORD)]

class _IOCounters(ctypes.Structure):
    _fields_=[(name,ctypes.c_ulonglong) for name in ['ReadOperationCount','WriteOperationCount','OtherOperationCount',
        'ReadTransferCount','WriteTransferCount','OtherTransferCount']]

class _ExtendedLimits(ctypes.Structure):
    _fields_=[('BasicLimitInformation',_BasicLimits),('IoInfo',_IOCounters),('ProcessMemoryLimit',ctypes.c_size_t),
        ('JobMemoryLimit',ctypes.c_size_t),('PeakProcessMemoryUsed',ctypes.c_size_t),('PeakJobMemoryUsed',ctypes.c_size_t)]

class _ProcessMemory(ctypes.Structure):
    _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(name,ctypes.c_size_t) for name in
        ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage',
         'QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage','PrivateUsage']]

def observe_owned_process_memory(child):
    """Read this Popen object's memory counters; errors remain unknown, not zero."""
    if os.name!='nt':raise RuntimeError('Windows memory observation required')
    api=ctypes.WinDLL('kernel32',use_last_error=True)
    api.K32GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.c_void_p,wintypes.DWORD]
    api.K32GetProcessMemoryInfo.restype=wintypes.BOOL
    value=_ProcessMemory();value.cb=ctypes.sizeof(value)
    if not api.K32GetProcessMemoryInfo(wintypes.HANDLE(int(child._handle)),ctypes.byref(value),value.cb):
        return dict(pid=child.pid,status='unavailable',error=ctypes.get_last_error())
    return dict(pid=child.pid,status='observed',working_set_bytes=int(value.WorkingSetSize),
        peak_working_set_bytes=int(value.PeakWorkingSetSize),private_commit_bytes=int(value.PrivateUsage),
        peak_private_commit_bytes=int(value.PeakPagefileUsage),measurement_kind='Windows_process_counters')

class WindowsMemoryJob:
    def __init__(self,max_process_commit_bytes):
        if os.name!='nt':raise RuntimeError('This analysis memory policy requires Windows Job Objects')
        if type(max_process_commit_bytes) is not int or max_process_commit_bytes<=0:raise ValueError('Positive explicit commit limit required')
        self.limit=max_process_commit_bytes;self.handle=None;self.assigned_pid=None
        self.api=ctypes.WinDLL('kernel32',use_last_error=True)
        self.api.CreateJobObjectW.argtypes=[ctypes.c_void_p,wintypes.LPCWSTR];self.api.CreateJobObjectW.restype=wintypes.HANDLE
        self.api.SetInformationJobObject.argtypes=[wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD]
        self.api.SetInformationJobObject.restype=wintypes.BOOL
        self.api.AssignProcessToJobObject.argtypes=[wintypes.HANDLE,wintypes.HANDLE];self.api.AssignProcessToJobObject.restype=wintypes.BOOL
        self.api.QueryInformationJobObject.argtypes=[wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD,ctypes.c_void_p]
        self.api.QueryInformationJobObject.restype=wintypes.BOOL
        self.api.CloseHandle.argtypes=[wintypes.HANDLE];self.api.CloseHandle.restype=wintypes.BOOL

    def __enter__(self):
        self.handle=self.api.CreateJobObjectW(None,None)
        if not self.handle:raise ctypes.WinError(ctypes.get_last_error())
        value=_ExtendedLimits()
        # PROCESS_MEMORY | ACTIVE_PROCESS | KILL_ON_JOB_CLOSE. No child process
        # may escape this reference-only worker; Torch threads are unaffected.
        value.BasicLimitInformation.LimitFlags=0x100|0x8|0x2000
        value.BasicLimitInformation.ActiveProcessLimit=1
        value.ProcessMemoryLimit=self.limit
        if not self.api.SetInformationJobObject(self.handle,9,ctypes.byref(value),ctypes.sizeof(value)):
            error=ctypes.WinError(ctypes.get_last_error());self.close();raise error
        return self

    def assign(self,child):
        if self.handle is None or self.assigned_pid is not None or child.poll() is not None:
            raise ValueError('One live newly created worker per memory job')
        # CPython's Windows Popen handle identifies this exact process, avoiding
        # a second PID lookup or races with PID reuse.
        if not self.api.AssignProcessToJobObject(self.handle,wintypes.HANDLE(int(child._handle))):
            raise ctypes.WinError(ctypes.get_last_error())
        self.assigned_pid=child.pid

    def observation(self):
        if self.handle is None:raise ValueError('Memory job is closed')
        value=_ExtendedLimits()
        if not self.api.QueryInformationJobObject(self.handle,9,ctypes.byref(value),ctypes.sizeof(value),None):
            raise ctypes.WinError(ctypes.get_last_error())
        return dict(configured_process_commit_limit_bytes=int(value.ProcessMemoryLimit),
            peak_process_commit_bytes=int(value.PeakProcessMemoryUsed),peak_job_commit_bytes=int(value.PeakJobMemoryUsed),
            kill_on_close=True,maximum_active_processes=1,assigned_pid=self.assigned_pid,
            measurement_kind='Windows_Job_committed_memory_not_physical_RAM_or_mapped_file_working_set')

    def close(self):
        if self.handle is not None:
            handle=self.handle;self.handle=None
            if not self.api.CloseHandle(handle):raise ctypes.WinError(ctypes.get_last_error())

    def __exit__(self,*_):self.close()
