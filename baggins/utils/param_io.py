import numpy as np
import os.path
import re
import json
import yaml
from pygad import UnitArr

from baggins.env_config import _cmlogger

_logger = _cmlogger.getChild(__name__)


__all__ = [
    "read_parameters",
    "write_calculated_parameters",
    "overwrite_parameter_file",
    "to_json",
    "read_simulation_parameters",
]


class ScientificDumper(yaml.SafeDumper):
    def represent_float(self, data):
        """
        Overload the default YAML SafeDumper float representation method to
        control when we start to use scientific notation

        Parameters
        ----------
        data : float
            data to represent

        Returns
        -------
        pyyaml.ScalarNode
            method for representing floats
        """
        if data != data or (data == 0.0 and data == 1.0):
            value = ".nan"
        elif data == self.inf_value:
            value = ".inf"
        elif data == -self.inf_value:
            value = "-.inf"
        else:
            if 0.1 < abs(data) < 1e4:
                value = repr(data).lower()
            else:
                value = f"{data:.8e}".lower()
            if "." not in value and "e" in value:
                value = value.replace("e", ".0e", 1)
        return self.represent_scalar("tag:yaml.org,2002:float", value)


class NumpyParser:
    def __init__(self):
        """
        Helper class to read in strings that contain something like 'np.pi * 0.5'.
        """
        self.constants = {
            "np.pi": np.pi,
            "np.e": np.e,
        }
        self.operators = {
            "*": lambda a, b: a * b,
            "/": lambda a, b: a / b,
            "+": lambda a, b: a + b,
            "-": lambda a, b: a - b,
            "**": lambda a, b: a**b,
        }

    def parse_np_expression(self, expr: str) -> float | str:
        """
        Convert the given expression if needed.

        Parameters
        ----------
        expr : str
            input string

        Returns
        -------
        float | str
            evaluated output string
        """
        # Check if any known constant is present in the expression
        pattern = "|".join(re.escape(key) for key in self.constants)
        if not re.search(pattern, expr):
            return expr
        expr = expr.strip().replace(" ", "")

        # Try to split on an operator (handle ** before * to avoid misparse)
        for op in ("**", "*", "/", "+", "-"):
            # Split into at most 2 parts around the operator
            parts = expr.split(op, 1)
            if len(parts) != 2:
                continue

            left, right = parts[0].strip(), parts[1].strip()

            # Both sides must be non-empty
            if not left or not right:
                continue

            left_val = self.constants.get(left) or float(left)
            right_val = self.constants.get(right) or float(right)

            return self.operators[op](left_val, right_val)

        # No operator found — must be a plain constant or number
        return self.constants.get(expr) or float(expr)


def read_parameters(filepath):
    """
    Read a .yml configuration file. Numpy methods can be specified and saved to
    the loaded dictionary.

    Parameters
    ----------
    filepath : str, path-like
        path to parameter file to read

    Returns
    -------
    params_and_calc : dict
        dictionary of user parameters and calculated parameters (the latter stored under the key top-level key 'calculated')
    """

    np_helper = NumpyParser()

    def _unpack_helper(d, lev):
        """
        Helper to unpack a numpy method, e.g. a linspace

        Parameters
        ----------
        d : dict
            dictionary to unpack
        lev : int
            level of unpacking (to keep track of reserved top-level keys)

        Returns
        -------
        d : dict
            dictionary with the results of a numpy method saved to it
        """
        for k, v in d.copy().items():
            try:
                if lev == 0:
                    assert k != "calculated"
            except AssertionError:
                _logger.exception(
                    "Main parameter block cannot contain the top-level reserved key 'calculated'!",
                    exc_info=True,
                )
                raise
            if k == "numpy_method":
                try:
                    args = d["args"]
                    if not isinstance(args, list):
                        args = [args]
                except KeyError:
                    _logger.exception(
                        f"Error reading parameter file {filepath}! Blocks with key 'numpy_method' must have a corresponding 'args' key!",
                        exc_info=True,
                    )
                    raise
                try:
                    assert "value" not in d
                except AssertionError:
                    _logger.exception(
                        f"Error reading parameter file {filepath}! Blocks with key 'numpy_method' must not have a corresponding 'value' key!",
                        exc_info=True,
                    )
                    raise
                method = getattr(np, v)
                d["value"] = method(*args)
            elif isinstance(v, str):
                # strip trailing slashes before parsing (was overwritten before)
                if v.endswith("/"):
                    v = v.rstrip("/")
                d[k] = np_helper.parse_np_expression(v)
            elif isinstance(v, dict):
                lev += 1
                _unpack_helper(v, lev)
                lev -= 1
        return d

    with open(filepath, "r") as f:
        params_list = list(yaml.safe_load_all(f))
    # unpack first, so top-level values of the first block are also parsed
    params_list = [_unpack_helper(params, lev=0) for params in params_list]
    params_and_calc = params_list[0].copy()
    params_and_calc["calculated"] = {}
    for params in params_list[1:]:
        for k in params.keys():
            params_and_calc["calculated"][k] = params[k]
    return params_and_calc


def write_calculated_parameters(data, filepath):
    """
    Write static, calculated variables (e.g. particle count) to a new .yml
    block located within the .yml file (by using the --- separators)
    corresponding to the system that was created. Parameters in the "main"
    block are never overwritten. Previously-calculated values may be
    overwritten. New values will be added to the second block.

    Parameters
    ----------
    data : dict
        parameters (name, value) to add to the parameter file
    filepath : str, path-like
        path to parameter file where values will be saved
    """

    def _type_converter(d, d2):
        new_d = d2.copy()
        for k, v in d.items():
            if isinstance(v, (np.float64, np.float32)):
                new_d[k] = float(v)
            elif isinstance(v, np.ndarray):
                new_d[k] = v.tolist()
            elif isinstance(v, UnitArr):
                new_d[k] = {"unit": str(v.units).strip("[]"), "value": v.tolist()}
            elif isinstance(v, tuple):
                new_d[k] = list(v)
            elif isinstance(v, dict):
                try:
                    new_d[k] = _type_converter(v, new_d[k])
                except KeyError:
                    new_d[k] = _type_converter(v, {})
            else:
                new_d[k] = d[k]
        return new_d

    with open(filepath, "r+") as f:
        _data_list = list(yaml.safe_load_all(f))
        # skip the first block, which consists of the user-defined parameters
        if len(_data_list) == 1:
            _data_list.append(data)
        # update values: will update all blocks after the first
        _data_list[1] = _type_converter(data, _data_list[1])
        f.seek(0)
        lines = f.readlines()
        f.seek(0)
        for line in lines:
            f.write(line)
            # we have reached the end of the parameter section
            if line.strip() == "...":
                break
        f.write("\n")
        s = yaml.dump_all(
            _data_list[1:],
            explicit_end=True,
            explicit_start=True,
            Dumper=ScientificDumper,
        )
        f.write(s)
        f.write("\n")
        f.truncate()


def overwrite_parameter_file(f, contents):
    """
    Overwrite a .yml parameter file, with only the first document being written
    if there are multiple .yml documents in the file. Explicit endings ('...')
    are always printed.

    Parameters
    ----------
    f : TextIOWrapper
        file pointer to the file to overwrite
    contents : str
        contents to write to file
    """
    # write the new contents
    f.seek(0)
    f.write(contents)
    f.truncate()
    # remove calculated quantities
    f.seek(0)
    lines = f.readlines()
    f.seek(0)
    f.truncate()
    for line in lines:
        f.write(line)
        if line == "...\n":
            break
    else:
        f.write("...\n")


def to_json(obj, fname):
    """
    Convert a .py parameter file to a .json representation

    Parameters
    ----------
    obj : dict
        object to serialise
    fname : str, path-like
        file name to save to
    """
    d = {}
    for k, v in obj.items():
        if k[:2] != "__":
            if isinstance(v, np.ndarray):
                v = v.tolist()
            d[k] = v
    with open(fname, "w") as f:
        json.dump(d, f, indent=4)


def read_simulation_parameters(snapdir, *p, parfile=None):
    """
    Read parameters used to run a Gadget-style simulation.

    Parameters
    ----------
    snapdir : str
        simulation output directory
    *p : str
        parameter names to read from file. Entries may be plain names or
        regex patterns (matched against each parameter name with
        `re.fullmatch`), e.g. "Omega.*" will match all of "Omega0",
        "OmegaLambda", "OmegaBaryon", etc.

    Returns
    -------
    par_dict : dict
        dict of parameters with their values. Numerical parameters are converted to float.
    """
    par_dict = {}
    potential_parfiles = ["../parameters-usedvalues", "../paramfile-usedvalues"]
    if parfile is not None:
        potential_parfiles.insert(0, parfile)
    for pp in potential_parfiles:
        parfile = os.path.join(snapdir, pp)
        if os.path.exists(parfile):
            break
    patterns = {_p: re.compile(_p) for _p in p}
    matched_patterns = set()
    with open(parfile, "r") as f:
        params = f.readlines()
        for param in params:
            parts = param.split(None, 1)
            if len(parts) != 2:
                # skip blank or malformed lines
                continue
            k, v = parts[0], parts[1].strip()
            for _p, pattern in patterns.items():
                if pattern.fullmatch(k):
                    matched_patterns.add(_p)
                    try:
                        par_dict[k] = float(v)
                    except ValueError:
                        par_dict[k] = v
    try:
        assert matched_patterns == set(p)
    except AssertionError:
        missing_keys = [_p for _p in p if _p not in matched_patterns]
        _logger.exception(
            f"Not all simulation parameters found! {missing_keys} are missing."
        )
        raise
    return par_dict
