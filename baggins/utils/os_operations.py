import shutil
import atexit
from threadpoolctl import threadpool_limits
from baggins.env_config import _cmlogger, TMPDIRs, get_cpu_count


_logger = _cmlogger.getChild(__name__)


__all__ = ["get_cpu_count", "limit_threads", "single_thread_initialiser"]


def limit_threads(n_outer=1):
    """
    Context manager limiting the native thread pools (BLAS, OpenMP) of the
    current process so that `n_outer` concurrent workers (e.g. dask threads)
    together do not exceed the available CPUs. Prevents nested
    oversubscription (outer workers x inner threads) that can exceed the
    user's thread limit.

    Parameters
    ----------
    n_outer : int, optional
        number of concurrent outer workers, by default 1

    Returns
    -------
    : threadpoolctl.threadpool_limits
        context manager restoring the original limits on exit
    """
    return threadpool_limits(max(1, get_cpu_count() // max(1, int(n_outer))))


def single_thread_initialiser():
    """
    Initialiser for process pools (e.g. ProcessPoolExecutor(initializer=...))
    restricting each worker process to a single BLAS/OpenMP thread.
    """
    threadpool_limits(1)


@atexit.register
def clean_up():
    """
    Delete any user defined temporary directories, if created.
    """
    for d in TMPDIRs.register:
        # delete directory (may already have been removed)
        shutil.rmtree(d, ignore_errors=True)
        _logger.warning(f"Deleted temporary directory {d}")
