"""Load every native library of the Python environment once (Windows only).

Why: with Windows Smart App Control enabled, the *first* load of a freshly
installed, unsigned DLL can be refused (WinError 4551) while its cloud
reputation check is still pending; later loads of the same file succeed. A
fresh `pip install` therefore makes imports such as `import scipy` fail at a
random extension module, one module per attempt.

This script performs those first loads up front, retrying the refused files
until every one has passed (or a pass makes no progress). It changes no
security setting: every library still goes through Smart App Control, which
makes the final decision.

    python tools/windows/warm_dlls.py              # this interpreter's env
    python tools/windows/warm_dlls.py C:\\some\\dir  # extra folders too
"""

from __future__ import annotations

import ctypes
import os
import sys
import time
from pathlib import Path

SAC_BLOCKED = 4551  # ERROR_SYSTEM_INTEGRITY_POLICY_VIOLATION


def native_files(roots: list[Path]) -> list[Path]:
    found: set[Path] = set()
    for root in roots:
        if root.is_dir():
            for p in root.rglob("*"):
                if p.suffix.lower() in (".pyd", ".dll") and p.is_file():
                    found.add(p.resolve())
    return sorted(found)


def try_load(path: Path) -> int | None:
    """Returns None on success, else the Windows error code."""
    try:
        ctypes.WinDLL(str(path))
        return None
    except OSError as exc:
        return getattr(exc, "winerror", None) or -1


def main(argv: list[str]) -> int:
    if os.name != "nt":
        print("Not Windows: nothing to do.")
        return 0
    roots = [Path(sys.prefix), Path(sys.base_prefix)] + [Path(a) for a in argv]
    files = native_files(roots)
    for d in sorted({str(f.parent) for f in files}):
        try:
            os.add_dll_directory(d)  # lets dependent DLLs (numpy.libs, scipy.libs, ...) resolve
        except OSError:
            pass
    print(f"{len(files)} native libraries under {', '.join(map(str, roots))}")

    pending = files
    for n in range(1, 41):
        failed = {f: err for f in pending if (err := try_load(f)) is not None}
        blocked = [f for f, err in failed.items() if err == SAC_BLOCKED]
        print(f"pass {n:2d}: {len(pending) - len(failed)} loaded, {len(blocked)} refused by policy, "
              f"{len(failed) - len(blocked)} other errors")
        if not blocked:
            # Remaining failures are ordinary (wrong-arch helper DLLs, missing optional deps).
            return 0
        if len(failed) == len(pending) and n > 3:
            # No progress for a whole pass: give Smart App Control a moment.
            time.sleep(2.0)
        pending = list(failed)
    print("Some libraries are still refused; run this script again.")
    return 1


def _exit_now(code: int) -> None:
    """Ends the process without DLL_PROCESS_DETACH callbacks.

    Some of the hundreds of libraries force-loaded above crash (access violation)
    when notified of process exit without ever having been initialized by Python.
    The loading is all this script exists for, so skip the teardown.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == "nt":
        kernel32 = ctypes.windll.kernel32
        kernel32.TerminateProcess(kernel32.GetCurrentProcess(), code)
    os._exit(code)


if __name__ == "__main__":
    _exit_now(main(sys.argv[1:]))
