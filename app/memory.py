"""Reports how much memory the server is using."""

import resource
import sys
from pathlib import Path


def memory_used() -> str:
    try:  # Linux, as on Render: memory in use right now
        status = Path("/proc/self/status").read_text()
        kilobytes = next(int(x.split()[1]) for x in status.splitlines() if x.startswith("VmRSS"))
        return f"{kilobytes / 1024:.0f} MB"
    except OSError:  # macOS: only the highest so far is easy to get
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return f"{peak / (1024**2 if sys.platform == 'darwin' else 1024):.0f} MB at peak"
