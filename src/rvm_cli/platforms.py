import ctypes
import os
import platform
import struct
import sys
from pathlib import Path

from .errors import CliError


def _is_rosetta():
    value, size = ctypes.c_int(), ctypes.c_size_t(ctypes.sizeof(ctypes.c_int))
    result = ctypes.CDLL(None).sysctlbyname(
        b"sysctl.proc_translated", ctypes.byref(value), ctypes.byref(size), None, 0
    )
    return result == 0 and value.value == 1


def _windows_native_arch():
    process_machine, native_machine = ctypes.c_ushort(), ctypes.c_ushort()
    kernel = ctypes.windll.kernel32
    if kernel.IsWow64Process2(
        ctypes.c_void_p(-1), ctypes.byref(process_machine), ctypes.byref(native_machine)
    ):
        return {0x8664: "x86_64", 0xAA64: "arm64"}.get(native_machine.value, "unknown")
    return "unknown"


def device():
    system = platform.system()
    architecture = platform.machine().lower().replace("amd64", "x86_64").replace("aarch64", "arm64")
    native = architecture
    if system == "Darwin" and architecture == "x86_64" and _is_rosetta():
        native = "arm64"
    elif system == "Windows":
        try:
            native = _windows_native_arch()
        except AttributeError:
            native = os.environ.get("PROCESSOR_ARCHITEW6432", architecture).lower().replace("amd64", "x86_64")
    mac_release = platform.mac_ver()[0]
    mac_major = int(mac_release.split(".")[0]) if mac_release else 0
    python_ok = (
        sys.implementation.name == "cpython"
        and sys.version_info[:2] == (3, 12)
        and struct.calcsize("P") == 8
    )
    tag = None
    if python_ok and system == "Darwin" and mac_major >= 14 and architecture in {"arm64", "x86_64"}:
        tag = f"macos-{architecture}"
    if python_ok and system == "Windows" and sys.getwindowsversion().major >= 10:
        if architecture == native == "x86_64":
            tag = "windows-x86_64"
    return {
        "os": system,
        "os_version": mac_release or platform.version(),
        "arch": architecture,
        "native_arch": native,
        "translated": architecture != native,
        "python": platform.python_version(),
        "platform_tag": tag,
        "logical_cpus": os.cpu_count(),
        "coreml_available": tag == "macos-arm64",
    }


def require_supported(info):
    if info["platform_tag"] is None:
        raise CliError(
            "UNSUPPORTED_PLATFORM",
            "Use 64-bit CPython 3.12 on macOS 14+ or x64 Windows 10/11.",
            device=info,
        )


def peak_memory_bytes():
    if sys.platform != "win32":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak if sys.platform == "darwin" else peak * 1024

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(counters), counters.cb):
        return counters.PeakWorkingSetSize
    return None


def roots(override=None):
    home = Path.home()
    if sys.platform == "darwin":
        cache = home / "Library" / "Caches" / "rvm-cli"
        config = home / "Library" / "Application Support" / "rvm-cli"
    else:
        local = Path(os.environ.get("LOCALAPPDATA", home / "AppData" / "Local"))
        cache, config = local / "rvm-cli" / "cache", local / "rvm-cli" / "config"
    custom_cache = override or os.environ.get("RVM_CLI_CACHE_DIR")
    if custom_cache:
        cache = Path(custom_cache).expanduser() if isinstance(custom_cache, str) else custom_cache.expanduser()
        config = cache / "config"
    return cache.absolute(), Path(os.environ.get("RVM_CLI_CONFIG_DIR", config)).expanduser().absolute()
