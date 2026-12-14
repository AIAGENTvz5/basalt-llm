"""The vision scratch directory for a Low-integrity encoder: only a directory with a Low mandatory label is writable by
the process started from an image labeled Low (No-Write-Up). Windows only; elsewhere these return the ordinary dir."""
from __future__ import annotations

import re
import tempfile
import uuid
from pathlib import Path


def _labeled_dir() -> Path | None:
    """A temp directory a Low-integrity process may write, or None if the call is refused: a process started from
    an image labeled Low runs at Low and cannot write the Medium dir this server creates (No-Write-Up), failing
    every embedding write. The DACL is tempfile's own private one (owner, SYSTEM, administrators), inherited here."""
    try:
        import ctypes
        from ctypes import wintypes

        class SecurityAttributes(ctypes.Structure):
            _fields_ = [("nLength", wintypes.DWORD), ("lpSecurityDescriptor", ctypes.c_void_p),
                        ("bInheritHandle", wintypes.BOOL)]

        advapi32, kernel32 = ctypes.windll.advapi32, ctypes.windll.kernel32
        advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = \
            [wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.DWORD)]
        kernel32.CreateDirectoryW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(SecurityAttributes)]
        psd = ctypes.c_void_p()
        sddl = "D:P(A;OICI;FA;;;OW)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)S:(ML;OICI;NW;;;LW)"
        if not advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1, ctypes.byref(psd), None):
            return None
        try:
            for _ in range(10):
                directory = Path(tempfile.gettempdir()) / f"basalt-vision-{uuid.uuid4().hex[:8]}"
                if kernel32.CreateDirectoryW(str(directory),
                                             ctypes.byref(SecurityAttributes(ctypes.sizeof(SecurityAttributes), psd,
                                                                            False))):
                    return directory
        finally:
            kernel32.LocalFree(psd)
    except Exception:
        pass
    return None


def _runs_low(exe) -> bool:
    """Whether the process started from `exe` runs at Low integrity: the only case where the scratch dir this Medium
    server creates is closed to the encoder by No-Write-Up. An unsigned image labeled Low runs at Low; a signed image's
    label is ignored, but the encoder we ship is unsigned. Absent or unreadable: False, the safe side that keeps the
    ordinary private dir rather than opening a Low write to every Low process on the machine."""
    if not exe:
        return False
    try:
        import ctypes
        import re
        from ctypes import wintypes

        advapi32, kernel32 = ctypes.windll.advapi32, ctypes.windll.kernel32
        advapi32.GetNamedSecurityInfoW.restype = wintypes.DWORD
        advapi32.GetNamedSecurityInfoW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                                   ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                                   ctypes.POINTER(ctypes.c_void_p)]
        advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW.restype = wintypes.BOOL
        advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW.argtypes = \
            [ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p),
             ctypes.POINTER(wintypes.DWORD)]
        psd = ctypes.c_void_p()
        if advapi32.GetNamedSecurityInfoW(str(exe), 1, 0x00000010, None, None, None, None, ctypes.byref(psd)) != 0:
            return False
        try:
            text, size = ctypes.c_void_p(), wintypes.DWORD()
            if not advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW(psd, 1, 0x00000010,
                                                                                 ctypes.byref(text), ctypes.byref(size)):
                return False
            try:
                # a Low mandatory label ACE; S-1-16-4096 in case the well-known-SID name is not resolved
                return bool(re.search(r"\(ML;[^)]*;;;(?:LW|S-1-16-4096)\)", ctypes.wstring_at(text.value)))
            finally:
                kernel32.LocalFree(text)
        finally:
            kernel32.LocalFree(psd)
    except Exception:
        return False
