"""Advisory file locks for training, queues, tuning searches and evaluations.

They stop two runs from writing the same manifest, study or results file at once. They use
fcntl, which exists on macOS and Linux only, so it is imported only when a lock is taken.
On Windows the lock is skipped: everything runs, but two runs started at the same time are
not kept apart. Training and evaluation runs are meant for macOS or Linux.
"""

import sys
from typing import IO


def lock_file(handle: IO[str], *, shared: bool = False, blocking: bool = True) -> None:
    """Lock an open file until it is closed; BlockingIOError if non-blocking and already held."""
    if sys.platform == "win32":
        return
    import fcntl

    flags = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
    if not blocking:
        flags |= fcntl.LOCK_NB
    fcntl.flock(handle, flags)
