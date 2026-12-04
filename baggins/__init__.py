__all__ = [
    "analysis",
    "cosmology",
    "general",
    "initialise",
    "mathematics",
    "literature",
    "plotting",
    "utils",
    "setup_logger",
]

import importlib

import baggins._backend
import baggins.env_config

from baggins._backend import setup_logger

# subpackages are imported lazily (PEP 562) on first attribute access, e.g.
# `baggins.analysis`, so that `import baggins` does not load every heavy
# dependency (pygad, synthesizer, cmdstanpy, arviz, ...) up front.
# `import baggins.analysis` and `from baggins import analysis` work as before.
_SUBPACKAGES = {
    "analysis",
    "cosmology",
    "general",
    "initialise",
    "mathematics",
    "literature",
    "plotting",
    "utils",
    "visualisation",
}


def __getattr__(name):
    if name in _SUBPACKAGES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | _SUBPACKAGES)


# set up some global environment variables
HOME = baggins.env_config.home_dir
FIGDIR = baggins.env_config.figure_dir
DATADIR = baggins.env_config.data_dir
VERBOSITY = baggins.env_config.logger_level
PARAMS = dict(
    username=baggins.env_config.username,
    version=baggins.env_config.git_hash,
    date_format=baggins.env_config.date_format,
    synthesizer_data=baggins.env_config.synthesizer_data,
)
