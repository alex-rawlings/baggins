import os
import sys

# make sure we are using a high enough version of python (checked first)
assert sys.version_info >= (3, 12), "Required python version >= 3.12"

import warnings  # noqa: E402
from matplotlib import rc_file, rcdefaults  # noqa: E402
import subprocess  # noqa: E402
import yaml  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402
from baggins._backend.Logging import setup_logger  # noqa: E402
from baggins._backend.States import TmpDirRegister  # noqa: E402
from baggins._backend.CustomWarnings import ExperimentalAPIWarning  # noqa: E402


__all__ = [
    "baggins_dir",
    "home_dir",
    "figure_dir",
    "data_dir",
    "date_format",
    "fig_ext",
    "synthesizer_data",
    "TMPDIRs",
    "username",
    "git_hash",
    "_cmlogger",
    "get_cpu_count",
    "thread_budget",
]

warnings.simplefilter("always", ExperimentalAPIWarning)

# set up some aliases
baggins_dir = os.path.dirname(os.path.realpath(__file__))
home_dir = os.path.expanduser("~")
env_params_file = os.path.join(baggins_dir, "env_params.yml")
with open(env_params_file, "r") as f:
    user_params, internal_params = yaml.safe_load_all(f)
figure_dir = os.path.join(home_dir, user_params["figure_dir"])
data_dir = user_params["data_dir"]
date_format = user_params["date_format"]
fig_ext = user_params["figure_ext"].lstrip(".")
synthesizer_data = user_params["synthesizer_data"]

# make sure we have valid paths
for p in (figure_dir, data_dir):
    assert os.path.isdir(p)
if synthesizer_data is not None:
    assert os.path.isdir(synthesizer_data)

# set up the temporary directory register
TMPDIRs = TmpDirRegister(os.path.join(data_dir, user_params["tmp_dir"]))

# set the stan path: equivalent to cmdstanpy.set_cmdstan_path() (cmdstanpy
# validates the path on first use), but avoids importing cmdstanpy here
if user_params["cmdstan"] is not None:
    os.environ["CMDSTAN"] = str(user_params["cmdstan"])

username = os.path.basename(home_dir)

# create the logger
os.makedirs(
    os.path.dirname(os.path.join(baggins_dir, user_params["logging"]["file"])),
    exist_ok=True,
)
_cmlogger = setup_logger(
    name="baggins",
    console_level=user_params["logging"]["console_level"],
    logfile=os.path.join(baggins_dir, user_params["logging"]["file"]),
    file_level=user_params["logging"]["file_level"],
)
# thread budget: the full SLURM allocation inside a job, otherwise capped at
# `max_threads` (env_params.yml) or the BAGGINS_MAX_THREADS environment variable
_DEFAULT_MAX_THREADS = 8
_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_MAX_THREADS",
    "DASK_NUM_WORKERS",
)


def _max_threads_outside_slurm():
    """
    Cap on the number of threads when not running within a SLURM job. The
    BAGGINS_MAX_THREADS environment variable takes precedence over the
    `max_threads` field of env_params.yml. A value of null/None (yml) or
    "none" (environment variable) removes the cap.

    Returns
    -------
    : int or None
        maximum number of threads, or None for no cap
    """
    env_value = os.environ.get("BAGGINS_MAX_THREADS")
    if env_value is not None:
        if env_value.strip().lower() in ("", "none", "null"):
            return None
        try:
            return max(1, int(env_value))
        except ValueError:
            _cmlogger.warning(
                f"Could not parse BAGGINS_MAX_THREADS='{env_value}', using env_params.yml instead."
            )
    yml_value = user_params.get("max_threads", _DEFAULT_MAX_THREADS)
    if yml_value is None:
        return None
    try:
        return max(1, int(yml_value))
    except (TypeError, ValueError):
        _cmlogger.warning(
            f"Invalid max_threads '{yml_value}' in env_params.yml, using default of {_DEFAULT_MAX_THREADS}."
        )
        return _DEFAULT_MAX_THREADS


def get_cpu_count():
    """
    Get the number of CPUs (threads) this process may use. Within a SLURM job
    (SLURM_JOB_ID set) this is the full allocation: SLURM_CPUS_PER_TASK if
    set, otherwise the CPU affinity of the process. Outside SLURM, the CPU
    affinity is capped by BAGGINS_MAX_THREADS or `max_threads` in
    env_params.yml (default 8), so that shared login nodes are not
    oversubscribed.

    Returns
    -------
    : int
        number of CPUs (at least 1)
    """
    n_affinity = max(1, len(os.sched_getaffinity(0)))
    if "SLURM_JOB_ID" in os.environ:
        slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
        if slurm_cpus is not None:
            try:
                return max(1, min(int(slurm_cpus), n_affinity))
            except ValueError:
                _cmlogger.warning(
                    f"Could not parse SLURM_CPUS_PER_TASK='{slurm_cpus}', using CPU affinity instead."
                )
        return n_affinity
    cap = _max_threads_outside_slurm()
    return n_affinity if cap is None else min(n_affinity, cap)


def _apply_thread_budget(n_threads):
    """
    Limit native thread pools to `n_threads`. Libraries not yet loaded read
    the environment variables when they load, while those already loaded
    (e.g. numpy's BLAS via matplotlib) are limited at runtime with
    threadpoolctl. Thread counts already set by the user (OMP_NUM_THREADS,
    MKL_NUM_THREADS, ...) take precedence in both cases.

    Parameters
    ----------
    n_threads : int
        number of threads
    """

    def _user_value(*env_vars):
        # first valid thread count explicitly set by the user, else None
        for env_var in env_vars:
            try:
                return max(1, int(os.environ[env_var]))
            except (KeyError, ValueError):
                continue
        return None

    user_openmp = _user_value("OMP_NUM_THREADS")
    user_blas = _user_value("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    for env_var in _THREAD_ENV_VARS:
        os.environ.setdefault(env_var, str(n_threads))
    threadpool_limits(
        limits={
            "openmp": n_threads if user_openmp is None else user_openmp,
            "blas": n_threads if user_blas is None else user_blas,
        }
    )
    if "dask" in sys.modules:
        # dask only reads DASK_NUM_WORKERS on import
        sys.modules["dask"].config.set(num_workers=n_threads)


thread_budget = get_cpu_count()
_apply_thread_budget(thread_budget)
_cmlogger.debug(
    f"Thread budget: {thread_budget} ({'SLURM job' if 'SLURM_JOB_ID' in os.environ else 'no SLURM job'})"
)

# set the valid logger levels
logger_level = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

# determine the usage mode: dev or user
usage_mode = user_params["mode"]
if usage_mode != "dev" and usage_mode != "user":
    _cmlogger.warning(
        f"Invalid usage mode '{usage_mode}' given, reverting to mode 'user'."
    )
    usage_mode = "user"

# ensure valid figure format
try:
    assert fig_ext in ("pdf", "png")
except AssertionError:
    _cmlogger.exception(
        f"Invalid figure format {fig_ext} given in env_params.yml! Reverting to default format: png"
    )
    fig_ext = "png"

# make the figure directory
os.makedirs(figure_dir, exist_ok=True)

# set the matplotlib settings
if not user_params["disable_plot_style"]:
    rcdefaults()
    rc_file(os.path.join(baggins_dir, "plotting/matplotlibrc"))

# get the git hash: only use git if this package is itself a git checkout
_repo_dir = os.path.dirname(baggins_dir)
git_hash = None
if os.path.exists(os.path.join(_repo_dir, ".git")):
    try:
        git_hash = (
            subprocess.run(
                ["git", "-C", _repo_dir, "describe", "--always", "--long", "--all"],
                check=True,
                capture_output=True,
            )
            .stdout.decode()
            .rstrip("\n")
        )
    except (OSError, subprocess.CalledProcessError):
        _cmlogger.debug("Unable to determine git hash, reading from file instead.")
if git_hash is not None:
    # save git hash to yml file for use of baggins outside the repo; only
    # rewrite when it changes to avoid races between concurrent imports
    if internal_params.get("git_hash") != git_hash:
        internal_params["git_hash"] = git_hash
        with open(env_params_file, "w") as f:
            yaml.safe_dump_all(
                [user_params, internal_params],
                f,
                explicit_end=True,
                explicit_start=True,
            )
else:
    if usage_mode == "dev":
        _cmlogger.warning("Operating outside the git repo. Git hash read from file.")
    git_hash = internal_params["git_hash"]
