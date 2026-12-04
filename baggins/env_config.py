import os
import sys

# make sure we are using a high enough version of python (checked first)
assert sys.version_info >= (3, 12), "Required python version >= 3.12"

import warnings  # noqa: E402
from matplotlib import rc_file, rcdefaults  # noqa: E402
import subprocess  # noqa: E402
import yaml  # noqa: E402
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
