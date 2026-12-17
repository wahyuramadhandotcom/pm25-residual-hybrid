"""L1: multi-horizon residual hybrid benchmark for hourly PM2.5."""
from __future__ import annotations

import os

__version__ = "0.2.0"

# D32. On Windows, pyarrow 17 ships its own (older) msvcp140.dll. If pyarrow is loaded first
# (reading the parquet panels), that copy becomes the process-wide C++ runtime and LightGBM,
# built with a newer Visual C++, crashes ("access violation reading 0x0" in
# LGBM_DatasetSetField). Loading the system runtime first makes every later library,
# pyarrow included, use it. Importing this package before pandas reads any parquet file is
# enough; the loaded path is reported by `cpp_runtime()`.
if os.name == "nt":
    import ctypes

    try:
        ctypes.WinDLL("msvcp140.dll")
    except OSError:
        pass


def cpp_runtime() -> str | None:
    """Full path of the msvcp140.dll loaded in this process (Windows only)."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetModuleHandleW.restype = wintypes.HMODULE
    k32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    k32.GetModuleFileNameW.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    h = k32.GetModuleHandleW("msvcp140.dll")
    if not h:
        return None
    buf = ctypes.create_unicode_buffer(1024)
    k32.GetModuleFileNameW(h, buf, 1024)
    return buf.value
