"""Advisory file locks for training, queues, tuning searches and evaluations.

The locks use fcntl, which exists on macOS and Linux only. This module imports on every
platform, so analysis code that imports ofrl.evaluate or ofrl.queue (replays, summaries,
notebooks) also runs on Windows. Taking a lock on Windows raises a clear error instead:
the runs themselves need macOS or Linux.
"""

import sys
from typing import IO


def lock_file(handle: IO[str], *, shared: bool = False, blocking: bool = True) -> None:
    """Lock an open file until it is closed; BlockingIOError if non-blocking and already held."""
    if sys.platform == "win32":
        raise RuntimeError(
            "Training, tuning, queues and evaluations need macOS or Linux "
            "(their file locks use fcntl)"
        )
    import fcntl

    flags = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
    if not blocking:
        flags |= fcntl.LOCK_NB
    fcntl.flock(handle, flags)
