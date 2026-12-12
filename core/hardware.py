"""MAX core: configuration, hardware detection, settings, memory, brain."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import platform
import sys


def _total_ram_bytes() -> int:
    if platform.system() == "Windows":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.wintypes.DWORD),
                ("dwMemoryLoad", ctypes.wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys)
        return 0
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _logical_cores() -> int:
    return os_cpu() or 4


def os_cpu() -> int | None:
    import os

    return os.cpu_count()


def detect_hardware() -> dict[str, object]:
    total_ram = _total_ram_bytes()
    ram_gb = round(total_ram / (1024**3), 1) if total_ram else 0.0
    if ram_gb and ram_gb < 6:
        mode = "lightweight"
    elif ram_gb and ram_gb < 16:
        mode = "balanced"
    elif ram_gb:
        mode = "advanced"
    else:
        mode = "balanced"
    return {
        "os": platform.system(),
        "os_version": platform.version(),
        "python": sys.version.split()[0],
        "ram_gb": ram_gb,
        "cpu_cores": _logical_cores(),
        "gpu": None,
        "mode": mode,
    }


PERF_MODES: dict[str, dict[str, object]] = {
    "lightweight": {
        "chat_model": "qwen2.5:1.5b",
        "whisper_model": "tiny.en",
        "num_ctx": 2048,
        "num_thread": 2,
        "label": "Lightweight - small models, lowest RAM",
    },
    "balanced": {
        "chat_model": "qwen2.5-coder:3b",
        "whisper_model": "tiny.en",
        "num_ctx": 2048,
        "num_thread": 0,
        "label": "Balanced - good quality on modest hardware",
    },
    "advanced": {
        "chat_model": "qwen2.5:7b",
        "whisper_model": "small.en",
        "num_ctx": 4096,
        "num_thread": 0,
        "label": "Advanced - larger models for strong hardware",
    },
}
