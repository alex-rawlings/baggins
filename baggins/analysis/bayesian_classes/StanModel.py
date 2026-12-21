from abc import ABC, abstractmethod
from copy import copy, deepcopy
import os
from operator import itemgetter
from itertools import groupby, chain
import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import collections, patches, ticker
from datetime import datetime, timezone
import cmdstanpy
import xarray as xr
import arviz as az
import yaml
from baggins.plotting import savefig, NormedColours, plot_hdi
from baggins.env_config import figure_dir, TMPDIRs, _cmlogger, fig_ext
from baggins.utils import get_mod_time, get_files_in_dir, get_cpu_count

__all__ = [
    "_StanModel",
    "HierarchicalModel_1D",
    "HierarchicalModel_2D",
    "FactorModel_2D",
]

_logger = _cmlogger.getChild(__name__)


class _StanModel(ABC):
    def __init__(self, model_file, prior_file, figname_base, rng=None) -> None:
        """
        Class to set up, run, and plot key plots of a stan model.

        Parameters
        ----------
        model_file : str
            path to .stan file specifying the likelihood model
        prior_file : str
            path to .stan file specifying the prior model
        figname_base : str
            path-like base name that all plots will share
        rng :  np.random._generator.Generator, optional
            random number generator, by default None (creates a new instance)
        """
        self._model_file = model_file
        self._prior_file = prior_file
        self.figname_base = figname_base
        if rng is None:
            self._rng = np.random.default_rng()
        else:
            self._rng = rng
        self.stan_data = None
        self._model = None
        self._fit = None
        self._inference_data = None
        self._prior_model = None
        self._prior_fit = None
        self._exec_file = None

        # number of observations, hierarchical groups, etc
        # note these may be set in a child class
        self._num_obs = None
        self._num_OOS = None
        self._num_groups = None
        self._num_groups_OOS = None

        # helper generators to name figures
        self.gen_diag_plot_name = self.make_figname_generator("diagnosis")
        self.gen_gq_plot_name = self.make_figname_generator("GQ")
        self.gen_hiergroup_plot_name = self.make_figname_generator("HierGroup")
        self.gen_corner_plot_name = self.make_figname_generator("corner")
        self.gen_postpred_plot_name = self.make_figname_generator("post-pred")
        self.gen_priorpred_plot_name = self.make_figname_generator("prior-pred")
        self.gen_postOOS_plot_name = self.make_figname_generator("post-OOS")

        self._trace_plot_cols = None
        self._observation_mask = True
        self._plot_obs_data_kwargs = {
            "marker": ".",
            "mew": 0.2,
            "mec": "k",
            "cmap": "PuRd",
            "zorder": 2,
            "ls": "",
        }
        self._default_hdi_levels = [0.25, 0.5, 0.8]
        self.hdi_col_mapper = NormedColours(0.2, 1.2, cmap="PuRd_r")

        self._loaded_from_file = False
        self._generated_quantities = None
        self._obs = None
        self._num_obs_collapsed = None
        self._sample_diagnosis = None
        self._obs_collapsed = {}
        self._obs_collapsed_names = []
        self._input_data_file_count = 0
        self._input_data_and_pars = {
            "input_files": {},
            "OOS_opts": None,
            "data_opts": None,
        }
        self._input_data_yml_file = None

        # ArviZ labellers
        self._x_labeller = None
        self._y_labeller = None
        self._labeller_latent = None
        self._labeller_latent_posterior = None
        self._labeller_latent_OOS = None

        # properties which are defined in child classes
        self._latent_qtys = None
        self._latent_qtys_labs = None
        self._latent_qtys_posterior = None
        self._latent_qtys_posterior_labs = None
        self._latent_qtys_OOS = None
        self._independent_qtys = None
        self._independent_qtys_OOS = None
        self._dependent_qtys = None
        self._dependent_qtys_prior = None
        self._dependent_qtys_posterior = None
        self._dependent_qtys_OOS = None
        self.independent_qtys_labs = None
        self.dependent_qtys_labs = None

    # ----------------------------------------------------------------------
    # Properties
    # ----------------------------------------------------------------------

    @property
    def num_OOS(self):
        return self._num_OOS

    @property
    def model_file(self):
        return self._model_file

    @property
    def prior_file(self):
        return self._prior_file

    @property
    def observation_mask(self):
        return self._observation_mask

    @observation_mask.setter
    def observation_mask(self, m):
        self._observation_mask = m

    @property
    def obs(self):
        return self._obs

    @obs.setter
    def obs(self, d):
        self._check_observation_validity(d, True)
        # set categorical label
        # access the first value of the dict
        v = next(iter(d.values()))
        while v[0].ndim > 1:
            v = next(iter(d.values()))
        self._num_groups = len(v)
        _label = []
        for j, vv in enumerate(v, start=1):
            _label.append(np.repeat(j, vv.shape[-1]))
        self._num_obs = sum(len(sublist) for sublist in _label)
        d["label"] = _label
        self._obs = d

    @property
    def obs_collapsed(self):
        return self._obs_collapsed

    @property
    def num_obs(self):
        return self._num_obs

    @property
    def num_obs_collapsed(self):
        return self._num_obs_collapsed

    @property
    def num_groups(self):
        return self._num_groups

    @property
    def points_per_group(self):
        return [len(o) for o in self.obs["label"]]

    @property
    def generated_quantities(self):
        return self._generated_quantities

    @property
    def figname_base(self):
        return self._figname_base

    @figname_base.setter
    def figname_base(self, f):
        self._figname_base = os.path.join(figure_dir, f)
        os.makedirs(os.path.dirname(self._figname_base), exist_ok=True)

    @property
    def sample_diagnosis(self):
        return self._sample_diagnosis

    @property
    def stan_data(self):
        return self._stan_data

    @stan_data.setter
    def stan_data(self, d):
        try:
            if isinstance(d, dict):
                self._stan_data.update(d)
            elif d is None:
                self._stan_data = {}
            else:
                raise AssertionError
        except AssertionError:
            _logger.exception(
                "Input to property 'stan_data' must be a dict!", exc_info=True
            )
            raise

    @property
    def inference_data(self):
        return self._inference_data

    # ----------------------------------------------------------------------
    # Abstract interface
    # ----------------------------------------------------------------------

    @abstractmethod
    def set_stan_data(self):
        """
        Set the data the Stan model is conditioned on.
        """
        pass

    @abstractmethod
    def _set_stan_data_OOS(self, N):
        """
        Set the data for out-of-sample generated quantities. Note that the dependent quantity values can change, however the number cannot.

        Parameters
        ----------
        N : int
            Number of OOS points to use if not loaded from file

        Returns
        -------
        : number of OOS points
        """
        if self._loaded_from_file:
            with open(self._input_data_yml_file, "r+") as f:
                data = yaml.safe_load(f)["OOS_opts"]
            self._num_OOS = data["N_OOS"]
            _logger.info(f"Previous fit means that N_OOS is set to {self.num_OOS}")
            return data
        else:
            self._num_OOS = N
            return {"N_OOS": self._num_OOS}

    @abstractmethod
    def extract_data(self):
        """
        Extract data for the Stan model (parsed to set_stan_data()).
        """
        pass

    # ----------------------------------------------------------------------
    # Figure helpers
    # ----------------------------------------------------------------------

    def make_figname_generator(self, s, N=20):
        """
        Generator to easily make sequential figure names.

        Parameters
        ----------
        s : str
            common string to all generator outputs
        N : int, optional
            maximum number of iterations, by default 20

        Yields
        ------
        : str
            figure name (with prepending path)
        """
        i = 0
        while i < N:
            fit_type = self._active_group()
            yield os.path.join(
                os.path.dirname(self.figname_base),
                f"{os.path.basename(self.figname_base)}_{fit_type}_{s}{i}.{fig_ext}",
            )
            i += 1

    # ----------------------------------------------------------------------
    # Data directory helper
    # ----------------------------------------------------------------------

    def _get_data_files(self, p):
        """
        Get the observed data directories for a Stan model

        Parameters
        ----------
        d : path-like, list
            (list of) path(s) to data, by default None

        Returns
        -------
        d : path-like, list
            observed data directories
        """
        _files = []
        if self._loaded_from_file:
            for k, f in self._input_data_and_pars["input_files"].items():
                _files.append(f["path"])
            return _files
        else:
            try:
                assert p is not None
                return p
            except AssertionError:
                _logger.exception(
                    "Data directory must be given if not loaded from file!",
                    exc_info=True,
                )
                raise

    # ----------------------------------------------------------------------
    # Input observation helpers
    # ----------------------------------------------------------------------

    def _check_observation_validity(self, d, set_categorical=False):
        """
        Ensure that an observation is numerically valid: it is a dict, no NaN
        values, and each member of the dict is mutable to the same shape

        Parameters
        ----------
        d : any
            proposed value to set the observations to. Should be a dict, but an
            error is thrown if it is not.
        set_categorical : bool, optional
            set the categorical variable to distinguish groups, by default False
        """
        try:
            assert isinstance(d, dict)
        except AssertionError:
            _logger.exception(
                f"Observational data must be a dict! Current type is {type(d)}",
                exc_info=True,
            )
            raise
        for i, (k, v) in enumerate(d.items()):
            if set_categorical:
                try:
                    assert k != "label"
                except AssertionError:
                    _logger.exception("Keyword 'label' is reserved!", exc_info=True)
                    raise
            try:
                assert isinstance(v, list)
            except AssertionError:
                _logger.exception(
                    f"Data format must be a list! Currently '{k}' type {type(v)}",
                    exc_info=True,
                )
                raise
            for j, vv in enumerate(v):
                try:
                    assert isinstance(vv, (list, np.ndarray))
                    if isinstance(vv, list):
                        d[k][j] = np.array(vv)
                except AssertionError:
                    _logger.exception(
                        f"Observed variable {k} element {j} is not list-like, but type {type(vv)}",
                        exc_info=True,
                    )
                    raise
                try:
                    assert not np.any(np.isnan(d[k][j]))
                except AssertionError:
                    _logger.exception(
                        f"NaN values detected in observed variable {k} item {j}! This can lead to undefined behaviour.",
                        exc_info=True,
                    )
                    raise

    def transform_obs(self, key, newkey, func):
        """
        Apply a transformation to an observed quantity, saving the result to the
        data frame.

        Parameters
        ----------
        key : str, tuple, list
            observation dictionary key for transformation of a single variable,
            or tuple-like for a transformation involving a number of
            independent observations
        newkey : str
            dictionary key for transformed quantity
        func : function
            transformation

        Raises
        ------
        ValueError
            when proposed dictionary key is a reserved keyword
        """
        if newkey in self.obs.keys():
            _logger.warning(
                f"Requested key {newkey} already exists! Transformation will not be reapplied --> Skipping."
            )
        else:
            _logger.debug(f"Applying transformation designated by {newkey}")
            self.obs[newkey] = []
            if isinstance(key, str):
                for v in self.obs[key]:
                    self.obs[newkey].append(func(v))
            else:
                vs = list(map(self.obs.get, key))
                try:
                    dims = [o.shape for v in vs for o in v]
                    dims = np.reshape(dims, (len(vs), self.num_groups))
                    assert (dims == dims[0]).all()
                except AssertionError:
                    _logger.exception(
                        f"Observation transformation failed for keys {key}: differing dimensions: {dims}",
                        exc_info=True,
                    )
                    raise
                extract = lambda i: list(map(itemgetter(i), vs))
                for i in range(len(vs[0])):
                    _vs = extract(i)
                    self.obs[newkey].append(func(*_vs))
            self._check_observation_validity(self.obs)

    def print_obs_summary(self):
        """
        Print a shape summary of the observations in the model
        """
        print("General:")
        print(f"  Total observations: {self.num_obs}")
        print("Observations  [groups]  [points/group]:")
        for k, v in self.obs.items():
            vv_shape = []
            for vv in v:
                vv_shape.append(vv.shape)
            print(f"  {k}:  {len(v)}:  {vv_shape}")
        print("Collapsed Observations:")
        for k, v in self.obs_collapsed.items():
            print(f"  {k}:  {v.shape}")

    def collapse_observations(self, obs_names, order="F"):
        """
        Collapse a 2D observed quantity to a 1D representation.

        Parameters
        ----------
        obs_name : list
            observation(s) to collapse
        order : str
            concatenation order for numpy, by default "F"
        """
        if "label" not in obs_names:
            obs_names.append("label")
        dim = {}
        order = order.upper()
        for obs_name in obs_names:
            try:
                assert obs_name not in self._obs_collapsed_names
                self._obs_collapsed_names.append(obs_name)
                dim[obs_name] = self.obs[obs_name][0].ndim
            except AssertionError:
                _logger.exception(
                    f"Observation {obs_name} has already been collapsed! Cannot collapse again!",
                    exc_info=True,
                )
                raise
            except IndexError:
                _logger.exception(f"Error collapsing {obs_name}, {self.obs[obs_name]}")
                raise
        try:
            assert max(dim.values()) < 3
        except AssertionError:
            _logger.exception(
                f"Error collapsing observation {max(dim, key=dim.get)}: data cannot have more than 2 dimensions",
                exc_info=True,
            )
            raise
        if max(dim.values()) == 1:
            # all observations are 1D, can just concatenate
            for k, v in self.obs.items():
                if k not in obs_names:
                    _logger.debug(f"Observation {k} will not be collapsed.")
                    continue
                self._obs_collapsed[k] = np.concatenate(v)
                _logger.debug(f"Collapsing variable {k}")
        else:
            # collapse the desired variable
            # need to collapse 2D variables first so we know how many tiles to
            # make of 1D variables
            dim = dict(sorted(dim.items(), key=lambda item: item[1], reverse=True))
            reps = [
                v.shape[0 if order == "F" else 1] for v in self.obs[list(dim.keys())[0]]
            ]
            for obs_name, ndim in dim.items():
                if ndim == 2:
                    self._obs_collapsed[obs_name] = np.concatenate(
                        [v.flatten(order=order) for v in self.obs[obs_name]]
                    )
                else:
                    self._obs_collapsed[obs_name] = np.concatenate(
                        [np.tile(vv, r) for vv, r in zip(self.obs[obs_name], reps)]
                    )
                _logger.debug(f"Collapsing variable {obs_name}")
        self._num_obs_collapsed = len(self.obs_collapsed[obs_name])
        # data consistency checks
        try:
            for k, v in self._obs_collapsed.items():
                assert v.shape == self._obs_collapsed[obs_names[0]].shape
        except AssertionError:
            _logger.exception(
                f"Data lengths are inconsistent in collapsed observations! Observation '{k}' has shape {v.shape}, must have shape {self._obs_collapsed[obs_names[0]].shape}",
                exc_info=True,
            )
            raise

    def reset_obs_collapsed(self):
        """
        Reset the obs_collapsed attribute.
        """
        self._obs_collapsed = {}
        self._obs_collapsed_names = []

    def thin_observations(self, spacing):
        """
        Thin the observations for large datasets

        Parameters
        ----------
        spacing : int
            Spacing between successive observations per group
        """
        for k, v in self.obs.items():
            for i in range(len(v)):
                idxs = np.r_[np.arange(0, len(v[i]), spacing, dtype=int)]
                self.obs[k][i] = v[i][idxs]
        self._num_obs = sum(self.points_per_group)
        # need to re-collapse observations that have been previously collapsed
        self._obs_collapsed = {}
        obs_names = self._obs_collapsed_names
        self._obs_collapsed_names = []
        self.collapse_observations(obs_names)

    def _check_num_groups(self, pars):
        """
        Ensure a mininmum number of groups exist

        Parameters
        ----------
        pars : dict
            analysis parameters (with 'stan' block)
        """
        try:
            assert self.num_groups >= pars["stan"]["min_num_samples"]
        except AssertionError:
            _logger.exception(
                f"There are not enough groups to form a valid hierarchical model. Minimum number of groups is {pars['stan']['min_num_samples']}, and we have {self.num_groups}!",
                exc_info=True,
            )
            raise

    # ----------------------------------------------------------------------
    # Input data book-keeping
    # ----------------------------------------------------------------------

    def _add_input_data_file(self, f):
        """
        Save the path to the input data file used in the sampling

        Parameters
        ----------
        f : path-like
            path to data file
        """
        self._input_data_and_pars["input_files"].update(
            {
                f"file{self._input_data_file_count:03d}": {
                    "path": f,
                    "created": os.path.getmtime(f),
                }
            }
        )
        self._input_data_file_count += 1

    def _get_timestamp_from_csv(self, csvfile):
        """
        Get the timestamp from a CSV file.

        Parameters
        ----------
        csvfile : str
            path to csv file

        Returns
        -------
        : str
            timestamp
        """
        return os.path.basename(csvfile).split("-")[-1].split("_")[0]

    def _write_input_data_yml(self, csvfile):
        """
        Save list of data files used to .yml file

        Parameters
        ----------
        csvfile : path-like
            a stan output csv file
        """
        d = os.path.dirname(csvfile)
        tstamp = self._get_timestamp_from_csv(csvfile)
        self._input_data_yml_file = os.path.join(d, f"input_data-{tstamp}.yml")
        try:
            assert not os.path.exists(self._input_data_yml_file)
        except AssertionError:
            _logger.exception(
                f"Input data .yml file {self._input_data_yml_file} exists!",
                exc_info=True,
            )
            raise
        with open(self._input_data_yml_file, "w") as f:
            yaml.dump(self._input_data_and_pars, f)

    def _add_OOS_pars_for_saving(self, d):
        """
        Add OOS options to the dictionary of information to be saved so models can be restored from saved .csv files.

        Parameters
        ----------
        d : dict
            OOS parameters to be saved
        """
        if not self._loaded_from_file:
            self._input_data_and_pars["OOS_opts"] = deepcopy(d)
        else:
            _logger.debug(
                "Model instantiated from file, cannot set OOS parameters again"
            )

    # ----------------------------------------------------------------------
    # Arviz - xarray helpers
    # ----------------------------------------------------------------------

    def _active_group(self):
        """
        Return the name of the currently active InferenceData group
        ('posterior' if only the posterior has been sampled, otherwise 'prior').

        Returns
        -------
        : str
            name of active group
        """
        if self._inference_data is None:
            raise RuntimeError(
                "No fit available. Run sample_model() or sample_prior() first."
            )
        return "posterior" if "/posterior" in self._inference_data.groups else "prior"

    def _expand_dimension(self, varnames, dim):
        """
        Expand dimensions of variables to match another dimension

        Parameters
        ----------
        varnames : list, tuple
            variables to expand
        dim : str
            dimension name to expand to
        """
        try:
            assert isinstance(varnames, (list, tuple))
        except AssertionError:
            _logger.exception(
                f"Expanding variables requires first arugment to be a list or tuple, not {type(varnames)}",
                exc_info=True,
            )
            raise
        group = self._active_group()
        for k in varnames:
            self._inference_data[group][k] = self._inference_data[group][k].expand_dims(
                {dim: np.arange(self._inference_data[group].dims[dim])}, axis=-1
            )

    def _make_xy_labellers(self):
        """
        Make the independent and dependent variable labellers, for use with az.plot_lm().
        """
        self._x_labeller = az.labels.MapLabeller(
            dict(
                zip(
                    chain(self._independent_qtys, self._independent_qtys_OOS),
                    chain(self.independent_qtys_labs, self.independent_qtys_labs),
                )
            )
        )
        self._y_labeller = az.labels.MapLabeller(
            dict(
                zip(
                    chain(self._independent_qtys, self._independent_qtys_OOS),
                    chain(self.dependent_qtys_labs, self.dependent_qtys_labs),
                )
            )
        )

    def _make_latent_labellers(self):
        """
        Make the labeller for latent parameters
        """
        self._labeller_latent = az.labels.MapLabeller(
            dict(zip(self._latent_qtys, self._latent_qtys_labs))
        )
        self._labeller_latent_posterior = az.labels.MapLabeller(
            dict(zip(self._latent_qtys_posterior, self._latent_qtys_posterior_labs))
        )
        if self._latent_qtys_OOS is not None:
            self._labeller_latent_OOS = az.labels.MapLabeller(
                dict(zip(self._latent_qtys_OOS, self._latent_qtys_posterior_labs))
            )

    def calculate_mode(self, v):
        """
        Determine the mode of a Stan variable, following the method defined in
        arviz.plot_utils package.

        Parameters
        ----------
        v : str
            stan variable to determine the mode for

        Returns
        -------
        : float
            mode of variable
        """
        x, dens = az.kde(self.generated_quantities.stan_variables()[v])
        return x[np.nanargmax(dens)]

    def access_independent_qty(self, q, as_xarray=False):
        """
        Access the data associated with an independent quantity.

        Parameters
        ----------
        q : str
            name of quantity
        as_xarray : bool, optional
            return as an xarray DataArray, by default False

        Returns
        -------
        x : np.array | xr.DataArray
            independent quantity
        """
        if q in self._independent_qtys:
            x = self._inference_data["constant_data"][q]
        else:
            x = self._inference_data["predictions_constant_data"][q]
        if as_xarray:
            return x
        else:
            return x.to_numpy()

    # ----------------------------------------------------------------------
    # Sampling
    # ----------------------------------------------------------------------

    def _check_needed_variables_set(self):
        """
        Ensure that all needed variables that are defined in child classes are set.
        """
        needed_vars = [
            self._latent_qtys,
            self._latent_qtys_labs,
            self._latent_qtys_posterior,
            self._latent_qtys_posterior_labs,
            self._independent_qtys,
            self._independent_qtys_OOS,
            self._dependent_qtys,
            self._dependent_qtys_prior,
            self._dependent_qtys_posterior,
            self._dependent_qtys_OOS,
            self.independent_qtys_labs,
            self.dependent_qtys_labs,
        ]
        for v in needed_vars:
            try:
                assert v is not None
            except AssertionError:
                _logger.exception(
                    f"Class attribute {v} must not be None!", exc_info=True
                )
                raise

    def _sampler(self, prior=False, sample_kwargs=None, diagnose=True, pathfinder=True):
        """
        Sample a stan model

        Parameters
        ----------
        prior : bool, optional
            run sampler for prior model, by default False
        sample_kwargs : dict, optional
            kwargs to be passed to CmdStanModel.sample(), by default None.
            If 'threads_per_chain' is not given (posterior sampling), it
            defaults to the available CPUs divided between the chains,
            capped at 4
        diagnose : bool, optional
            diagnose the fit (should always be done), by default True
        pathfinder : bool, optional
            use pathfinder algorithm to optimise chain initialisation, by
            default True

        Returns
        -------
        cmdstanpy.CmdStanMCMC
            container output from stan sampling
        """
        self._check_needed_variables_set()
        if self._loaded_from_file:
            _logger.warning(
                "Instance instantiated from file: sampling the model again is not possible --> Skipping."
            )
            self._sample_diagnosis = self._fit.diagnose()
            return self._fit
        else:
            # copy: callers pass a shared mutable default ({}) that the
            # setdefault() calls below would otherwise modify
            sample_kwargs = {} if sample_kwargs is None else dict(sample_kwargs)
            sample_kwargs.setdefault("chains", 4)
            sample_kwargs.setdefault("iter_sampling", 2000)
            sample_kwargs.setdefault("show_progress", True)
            sample_kwargs.setdefault("max_treedepth", 12)
            if not prior:
                # share the allocated CPUs between the chains (at most 4
                # threads per chain)
                sample_kwargs.setdefault(
                    "threads_per_chain",
                    min(4, max(1, get_cpu_count() // sample_kwargs["chains"])),
                )
            else:
                # protect against inability to parallelise, for prior model
                # this shouldn't be so expensive anyway
                sample_kwargs.setdefault("force_one_process_per_chain", True)
            if "output_dir" in sample_kwargs:
                os.makedirs(sample_kwargs["output_dir"], exist_ok=True)
            start_time = datetime.now()
            if prior:
                fit = self._prior_model.sample(self.stan_data, **sample_kwargs)
            else:
                _logger.debug(f"exe info: {self._model.exe_info()}")
                try:
                    if pathfinder:
                        pf = self._model.pathfinder(
                            data=self.stan_data, show_console=False
                        )
                        inits = pf.create_inits()
                    else:
                        inits = None
                except (RuntimeError, ValueError) as e:
                    _logger.warning(
                        f"Stan pathfinder failed: normal initialisation will be used! Reason: {e}"
                    )
                    inits = None
                fit = self._model.sample(self.stan_data, inits=inits, **sample_kwargs)
                self._write_input_data_yml(fit.runset.csv_files[0])
            _logger.info(f"Sampling completed in {datetime.now()-start_time}")
            _logger.info(
                f"Number of threads used: {os.environ.get('STAN_NUM_THREADS', 'n/a')}"
            )
            if diagnose:
                self._sample_diagnosis = fit.diagnose()
                _logger.info(f"\n{fit.summary(sig_figs=4)}")
                _logger.info(f"\n{self.sample_diagnosis}")
            else:
                _logger.warning("No diagnosis will be done on fit!")
            return fit

    def build_executable(self, prior=False):
        """
        Build the stan model

        Parameters
        ----------
        prior : bool, optional
            build prior model, by default False
        """
        if prior:
            self._prior_model = cmdstanpy.CmdStanModel(stan_file=self._prior_file)
        else:
            self._model = cmdstanpy.CmdStanModel(
                stan_file=self._model_file,
            )

    @abstractmethod
    def sample_model(self, sample_kwargs=None, diagnose=True, pathfinder=True):
        """
        Wrapper function around _sampler() to sample a stan likelihood model.

        Parameters
        ----------
        data : dict
            stan data values
        sample_kwargs : dict, optional
             kwargs to be passed to CmdStanModel.sample(), by default None
        diagnose : bool, optional
            diagnose the fit (should always be done), by default True
        pathfinder : bool, optional
            use pathfinder algorithm to optimise chain initialisation, by
            default True
        """
        if self._model is None and not self._loaded_from_file:
            self.build_executable()
        self._fit = self._sampler(
            sample_kwargs=sample_kwargs, diagnose=diagnose, pathfinder=pathfinder
        )
        try:
            coords = {
                "N_obs": np.arange(self._num_obs),
                "N_OOS": np.arange(self._num_OOS),
                "N_groups": np.arange(self.num_groups),
            }
            if self._num_groups_OOS is not None:
                coords.update({"N_groups_OOS": np.arange(self._num_groups_OOS)})
            dims = {}
            # independent/dependent in-sample vars: N_obs dimension
            for k in chain(self._independent_qtys, self._dependent_qtys):
                dims[k] = ["N_obs"]
            # posterior predictive (in-sample replications): N_obs
            for k in self._dependent_qtys_posterior:
                dims[k] = ["N_obs"]
            # OOS independent vars: N_OOS
            for k in chain(self._independent_qtys_OOS, self._dependent_qtys_OOS):
                dims[k] = ["N_OOS"]
            # log_lik is indexed over observations
            dims["log_lik"] = ["N_obs"]
            # latent parameters
            for k in chain(self._latent_qtys, self._latent_qtys_posterior):
                if len(self._fit.draws_xr(k).dims) > 2:
                    dims[k] = ["N_groups"]
            for k in self._latent_qtys_OOS:
                try:
                    if len(self._fit.draws_xr(k).dims) > 2:
                        dims[k] = ["N_groups_OOS"]
                except KeyError:
                    continue
            kwargs = {
                "posterior": self._fit,
                "log_likelihood": "log_lik",
                # TODO remove OOS from below?
                "constant_data": {
                    k: self.stan_data[k]
                    for k in chain(self._independent_qtys, self._independent_qtys_OOS)
                },
                "posterior_predictive": self._dependent_qtys_posterior,
                "predictions_constant_data": {
                    k: self.stan_data[k] for k in self._independent_qtys_OOS
                },
                "predictions": self._dependent_qtys_OOS,
                "dims": dims,
                "coords": coords,
            }
            observed_data = {}
            for k in self._dependent_qtys:
                try:
                    observed_data[k] = self.stan_data[k]
                except KeyError:
                    _logger.debug(f"'{k}' is not in stan_data. Skipping")
                    continue
            kwargs.update({"observed_data": observed_data})

            self._inference_data = az.from_cmdstanpy(**kwargs)
        except ValueError as e:
            _logger.error(e)
            kwargs.pop("log_likelihood", None)
            self._inference_data = az.from_cmdstanpy(**kwargs)
        if diagnose:
            self.diagnose_sample()

    def sample_prior(self, sample_kwargs=None, diagnose=True):
        """
        Wrapper function around _sampler() to sample a stan prior model.

        Parameters
        ----------
        data : dict
            stan data values
        sample_kwargs : dict, optional
            kwargs to be passed to CmdStanModel.sample(), by default None
        diagnose : bool, optional
            diagnose the fit (should always be done), by default True
        """
        if self._prior_model is None and not self._loaded_from_file:
            self.build_executable(prior=True)
        self._prior_fit = self._sampler(
            sample_kwargs=sample_kwargs, prior=True, diagnose=diagnose
        )
        coords = {
            "N_obs": np.arange(self._num_obs),
        }
        dims = {}
        # independent/dependent in-sample vars: N_obs dimension
        for k in chain(self._independent_qtys, self._dependent_qtys):
            dims[k] = ["N_obs"]
        # prior predictive (in-sample replications): N_obs
        for k in self._dependent_qtys_prior:
            dims[k] = ["N_obs"]
        kwargs = {
            "prior": self._prior_fit,
            "constant_data": {k: self.stan_data[k] for k in self._independent_qtys},
            "prior_predictive": self._dependent_qtys_prior,
            "dims": dims,
            "coords": coords,
        }
        observed_data = {}
        for k in self._dependent_qtys:
            try:
                observed_data[k] = self.stan_data[k]
            except KeyError:
                _logger.debug(f"'{k}' is not in stan_data. Skipping")
                continue
        kwargs.update({"observed_data": observed_data})
        self._inference_data = az.from_cmdstanpy(**kwargs)

    @abstractmethod
    def diagnose_sample(self, var_names):
        """
        Diagnose a MCMC sample with prior-sense to determine sensitivity of fit.

        Parameters
        ----------
        var_names : list
            variable names to assess sensitivity for
        """
        lprior = self._fit.draws_xr("lprior")
        for d in lprior.dims:
            lprior = lprior.dropna(dim=d)

        # Build a flat Dataset with one named variable per parameter
        log_prior_vars = {}
        for x in lprior.coords["lprior_dim_0"].values:
            da = (
                lprior["lprior"]  # extract the DataArray from the Dataset
                .sel(lprior_dim_0=x)
                .drop_vars("lprior_dim_0", errors="ignore")
            )
            # Fix chain indexing: re-index from 1-based to 0-based
            da = da.assign_coords(chain=da.coords["chain"] - 1)
            log_prior_vars[var_names[x]] = da

        log_prior_ds = xr.Dataset(log_prior_vars)

        # Replace any previously attached log_prior group
        if "log_prior" in self._inference_data.groups:
            del self._inference_data.log_prior
        self._inference_data["log_prior"] = xr.DataTree(log_prior_ds)

        try:
            priorsens = az.psense_summary(
                self._inference_data,
                var_names=var_names,
                likelihood_var_names="log_lik",
            )
            _logger.info(f"CJS distance for latent variables:\n {priorsens}")
        except TypeError as e:
            _logger.error(f"{e} --  no diagnosis will be performed.")

    def _choose_model_fit_for_GQ(self):
        # determine if we should use the prior or posterior model
        if self._active_group() == "prior":
            _logger.debug("Generated quantities will be taken from the prior model")
            return self._prior_model, self._prior_fit
        else:
            _logger.debug("Generated quantities will be taken from the posterior model")
            return self._model, self._fit

    def sample_generated_quantity(self, gq, force_resample=False, as_xarray=False):
        """
        Sample the 'generated quantities' block of a Stan model. If the model has had both the prior and posterior distributions sampled, the posterior sample will be used.

        Parameters
        ----------
        gq : str
            stan variable to sample
        force_resample : bool, optional
            run the generate_quantities method() again even if already run, by
            default False
        as_xarray : bool, optional
            return the data as an xarray Dataset, by default False

        Returns
        -------
        np.ndarray or xarray.Dataset
            set of draws for the variable gq
        """
        try:
            if self.generated_quantities is None or force_resample:
                _model, _fit = self._choose_model_fit_for_GQ()
                self._generated_quantities = _model.generate_quantities(
                    data=self.stan_data, previous_fit=_fit
                )
            else:
                _logger.debug(
                    "Generated quantities already exist and will not be resampled"
                )
            # reading gq here also validates it is accessible; a ValueError
            # triggers the fallback below, which resamples into a fresh
            # output directory
            result = self.generated_quantities.stan_variable(gq)
        except ValueError as e:
            _model, _fit = self._choose_model_fit_for_GQ()
            TMPDIRs.make_new_dir()
            _logger.error(
                f"{e}\n > Value error trying to read generated quantities data: creating temporary directory {TMPDIRs.register[-1]}"
            )
            self._generated_quantities = _model.generate_quantities(
                data=self.stan_data,
                previous_fit=_fit,
                gq_output_dir=TMPDIRs.register[-1],
            )
            result = self.generated_quantities.stan_variable(gq)
        if as_xarray:
            ds = self.generated_quantities.draws_xr(gq)
            if gq in self._dependent_qtys_OOS:
                ds = ds.rename_dims({f"{gq}_dim_0": "N_OOS"})
            elif gq in self._dependent_qtys_posterior:
                ds = ds.rename_dims({f"{gq}_dim_0": "N_obs"})
            return ds
        else:
            return result

    def sample_generated_quantity_custom_OOS(self, gq, data, as_xarray=False):
        """
        Similar method to 'sample_generated_quantity' but returns the sampled GQ variable directly, given a custom OOS data dictionary. This leaves the original OOS draws and stan_data variable untouched.

        Parameters
        ----------
        gq : str
            variable to draw
        data : dict
            OOS update values (updates a copy of stan_data)
        as_xarray : bool, optional
            return the data as an xarray Dataset, by default False

        Returns
        -------
        : np.array or xarray.DataSet
            posterior draw of quantity
        """
        _stan_data = copy(self.stan_data)
        _stan_data.update(data)
        _model, _fit = self._choose_model_fit_for_GQ()
        _gen_quans = _model.generate_quantities(data=_stan_data, previous_fit=_fit)
        if as_xarray:
            return _gen_quans.draws_xr(gq)
        else:
            return _gen_quans.stan_variable(gq)

    # ----------------------------------------------------------------------
    # Plots
    # ----------------------------------------------------------------------

    def _parameter_corner_plot(
        self,
        var_names,
        figsize=None,
        labeller=None,
        levels=None,
        divergences=True,
        combine_dims=None,
        **kwargs,
    ):
        """
        Base method to create parameter corner plots. This method should not be
        called directly.

        Parameters
        ----------
        var_names : list
            variable names to plot
        figsize : tuple, optional
            figure size, by default None
        labeller : arviz.MapLabeller, optional
            mapping from variable names to labels, by default None
        levels : list, optional
            HDI intervals to plot, by default None
        combine_dims : set-like, optional
            dimensions to reduce, by default None
        divergences : bool, optional
            plot divergences, by default True

        Returns
        -------
        pc : arviz.PlotCollection
            corner plot
        """
        if levels is None:
            levels = copy(self._default_hdi_levels)
        # sorted copy, so a caller's list is not modified
        levels = sorted(levels)
        # show divergences on plots where no dimension combination has
        # occurred: combining dimensions changes the length of boolean mask
        # "diverging_mask" in arviz --> index mismatch error
        group = self._active_group()
        if group == "prior":
            divergences = False
        if combine_dims is not None:
            sample_dims = ["chain", "draw"]
            sample_dims.extend(combine_dims)
        else:
            sample_dims = None
        num_vars = len(var_names)
        visuals = kwargs.pop("visuals", {})
        visuals.setdefault("scatter", False)
        # filled contour bands run from the outermost HDI level to the
        # innermost, so the colours are ordered by descending level. The
        # colour map is dark for small levels, so the innermost band is darkest
        band_cols = [self.hdi_col_mapper.get_colour(lev) for lev in levels[::-1]]
        contourf_kwargs = visuals.get("contourf", True)
        if contourf_kwargs is True:
            contourf_kwargs = {}
        if contourf_kwargs is not False:
            contourf_kwargs = dict(contourf_kwargs)
            contourf_kwargs.setdefault("color", band_cols)
            contourf_kwargs.setdefault("cmap", None)
            visuals["contourf"] = contourf_kwargs
        # marginal KDEs match the innermost (darkest) contour band
        dist_kwargs = visuals.get("dist", {})
        if dist_kwargs is not False:
            dist_kwargs = dict(dist_kwargs)
            dist_kwargs.setdefault("color", band_cols[-1])
            visuals["dist"] = dist_kwargs
        visuals["divergence"] = divergences
        kwargs["visuals"] = visuals
        with az.rc_context({"plot.max_subplots": num_vars**2}):
            pp_kwargs = dict(
                dt=self._inference_data,
                group=group,
                var_names=var_names,
                labeller=labeller,
                triangle="lower",
                marginal=True,
                marginal_kind="kde",
                levels=levels,
                sample_dims=sample_dims,
            )
            pc = az.plot_pair(**pp_kwargs, **kwargs)
        return pc

    def parameter_corner_plot(
        self,
        var_names,
        figsize=None,
        labeller=None,
        levels=None,
        combine_dims=None,
        **kwargs,
    ):
        """
        See docs for _parameter_corner_plot()
        """
        pc = self._parameter_corner_plot(
            var_names,
            figsize=figsize,
            labeller=labeller,
            levels=levels,
            divergences=False,
            combine_dims=combine_dims,
            **kwargs,
        )
        return pc

    def parameter_diagnostic_plots(
        self, var_names, figsize=None, labeller=None, levels=None
    ):
        """
        Plot key pair plots and diagnostics of a Stan likelihood model.

        Parameters
        ----------
        var_names : list
            variable names to plot
        figsize : tuple, optional
            size of figures, by default (9.0, 6.75)
        labeller : arviz.MapLabeller, optional
            mapping from variable names to labels, by default None
        levels : list, optional
            HDI intervals to plot, by default None
        """
        # XXX: LaTeX labels will not render if the label is longer than the
        # plotting axis
        try:
            assert len(var_names) > 1
        except AssertionError:
            _logger.exception(
                "Pair plot requires at least two variables!", exc_info=True
            )
            raise

        # set trace colour scheme
        if self._trace_plot_cols is None:
            cmapper = NormedColours(
                0, len(self._inference_data.posterior["chain"]), cmap="managua"
            )
            self._trace_plot_cols = [
                cmapper.get_colour(x) for x in self._inference_data.posterior["chain"]
            ]
        # limit to 4 variables per plot: figures will be saved with an
        # additional index in the name, e.g. 0-0.png
        num_var_per_plot = 3 if len(var_names) == 5 else 4
        for i in range(0, len(var_names), num_var_per_plot):
            # plot trace
            pc = az.plot_trace(
                self._inference_data,
                var_names=var_names[i : i + num_var_per_plot],
                # visuals={"trace": {"color": self._trace_plot_cols, "alpha":0.9}},
                # aes_by_visuals={"trace":"color"},
                color=self._trace_plot_cols,
                labeller=labeller,
            )
            fig = pc.viz["figure"].item()
            savefig(next(self.gen_diag_plot_name), fig=fig)
            plt.close(fig)

            # plot rank
            pc = az.plot_rank(
                self._inference_data,
                var_names=var_names[i : i + num_var_per_plot],
                labeller=labeller,
                color=self._trace_plot_cols,
            )
            fig = pc.viz["figure"].item()
            savefig(next(self.gen_diag_plot_name), fig=fig)
            plt.close(fig)

        # plot pair
        pc = self._parameter_corner_plot(
            var_names=var_names, figsize=figsize, labeller=labeller, levels=levels
        )
        fig = pc.viz["figure"].item()
        savefig(next(self.gen_diag_plot_name), fig=fig)
        plt.close(fig)

    def group_parameter_plot(
        self,
        var_names,
        figsize=None,
        levels=None,
        xlabel="Factor",
        ylabels=None,
        xticklabels=None,
    ):
        """
        Plot group parameter variation as a sequence of shaded regions.

        Parameters
        ----------
        var_names : list
            variable names to plot
        figsize : tuple, optional
            figure size, by default None
        levels : list, optional
            HDI intervals to plot, by default None
        xlabel : str, optional
            x axis label, by default "Factor"
        ylabels : list, optional
            y axis labels, by default None
        xticklabels : list, optional
            label of each group on the x axis, by default None (integer group
            indices)
        """
        num_vars = len(var_names)
        if levels is None:
            levels = copy(self._default_hdi_levels)
        # sorted copy, so a caller's list is not modified
        levels = sorted(levels)
        fig, ax = plt.subplots(num_vars, 1, sharex="all", figsize=figsize)
        ax[-1].set_xlabel(xlabel)
        # loop through variables
        for i, v in enumerate(var_names):
            # loop through HDI levels
            for j, level in enumerate(levels):
                p = []
                da = self._inference_data[self._active_group()].get(v)
                hdi = az.hdi(da, prob=level, skipna=True)
                if isinstance(hdi, xr.Dataset):
                    hdi = hdi[v]
                # select the HDI bounds by dimension name: positional indexing
                # would select along the group dimension instead. The name of
                # the bound dimension depends on the arviz version, but it is
                # the only dimension not in the input
                (bound_dim,) = [d for d in hdi.dims if d not in da.dims]
                lower = np.atleast_1d(hdi.isel({bound_dim: 0}).to_numpy())
                upper = np.atleast_1d(hdi.isel({bound_dim: 1}).to_numpy())
                # loop through each group
                for k, (ll, uu) in enumerate(zip(lower, upper)):
                    r = patches.Rectangle((k - 0.5, ll), 1, uu - ll)
                    p.append(r)
                ax[i].add_collection(
                    collections.PatchCollection(
                        p, fc=self.hdi_col_mapper.get_colour(level)
                    )
                )
            ax[i].autoscale_view()
            for j in range(len(lower) - 1):
                ax[i].axvline(j + 0.5, c="k", alpha=0.4, lw=0.5)
            if ylabels is not None:
                ax[i].set_ylabel(ylabels[i])
        if xticklabels is None:
            ax[-1].xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        else:
            ax[-1].set_xticks(np.arange(len(xticklabels)))
            ax[-1].set_xticklabels(xticklabels)
        ax[-1].set_xlim(-0.5, len(lower) - 0.5)
        for i, axi in enumerate(ax):
            if i == num_vars - 1:
                break
            axi.tick_params(axis="x", which="both", bottom=False)
        self.add_hdi_colorbar(location="top", ax=ax[0])
        savefig(
            next(self.gen_hiergroup_plot_name),
            fig=fig,
        )
        plt.close(fig)

    def add_hdi_colorbar(self, **kwargs):
        """
        Add a colour bar for the HDI levels. The colour bar does not extend
        beyond an HDI of 1, even though the colour mapping does (so that the
        HDI = 1 colour is not too faint).

        Parameters
        ----------
        **kwargs :
            passed to matplotlib.pyplot.colorbar()

        Returns
        -------
        : matplotlib.colorbar.Colorbar
            colour bar
        """
        kwargs.setdefault("label", "HDI")
        kwargs.setdefault("boundaries", np.linspace(self.hdi_col_mapper.vmin, 1.0, 257))
        # boundaries would otherwise give tick labels at awkward values
        kwargs.setdefault("ticks", ticker.MaxNLocator(nbins=5))
        return plt.colorbar(self.hdi_col_mapper.sm, **kwargs)

    def plot_generated_quantity_dist(self, var_names, **kwargs):
        """
        Plot the distribution of a generated quantity variable.

        Parameters
        ----------
        var_names : list or str
            variables to plot

        Returns
        -------
        pc : arviz.PlotCollection
            plotting collection
        """
        visuals = kwargs.pop("visuals", {})
        visuals.setdefault(
            "dist", {"color": self.hdi_col_mapper.get_colour(self.hdi_col_mapper.vmin)}
        )
        kwargs["visuals"] = visuals
        pc = az.plot_dist(
            self._inference_data,
            var_names=var_names,
            group=self._active_group(),
            **kwargs,
        )
        return pc

    # ----------------------------------------------------------------------
    # Sampling diagnosis
    # ----------------------------------------------------------------------

    def determine_loo(self, stan_log_lik="log_lik"):
        """
        Determine Leave-One Out Statistics (wrapper for arviz method)

        Parameters
        ----------
        stan_log_lik : str, optional
            name of log-likelihood variable in stan code, by default "log_lik"

        Returns
        -------
        loo : arviz.ELPDData
            elpd data object from arviz
        """
        if self.generated_quantities is None:
            self.sample_generated_quantity(stan_log_lik)
        if "log_likelihood" not in self._inference_data:
            self.sample_generated_quantity(stan_log_lik)
            self._inference_data.add_groups(
                {"log_likelihood": self.generated_quantities.draws_xr(stan_log_lik)}
            )
        loo = az.loo(self._inference_data)
        print(loo)
        return loo

    def print_parameter_percentiles(self, vars):
        """
        Print a simple table with the 5%, 50%, and 95% percentiles for some
        variables.

        Parameters
        ----------
        vars : list
            variables in the CmdStanMCMC object to print
        """
        quantiles = [0.05, 0.25, 0.50, 0.75, 0.95]
        qvals = (
            self._inference_data[self._active_group()]
            .ds[vars]
            .quantile(quantiles)
            .to_dataframe()
        )
        vars = vars.copy()
        vars.insert(0, "Variable")
        max_str_len = max([len(v) for v in vars]) + 1
        head_str = (
            f"\n{vars[0]:>{max_str_len}}          5%        50%        95%        IQR  "
        )
        print(head_str)
        dashes = ["-" for _ in range(len(head_str))]
        print("".join(dashes))
        for v in vars[1:]:
            _iqr = qvals.loc[0.75, v] - qvals.loc[0.25, v]
            print(
                f"{v:>{max_str_len}}:  {qvals.loc[0.05,v]:>+.2e}  {qvals.loc[0.50,v]:>+.2e}  {qvals.loc[0.95,v]:>+.2e}  {_iqr:>+.2e}"
            )
        print()

    # ----------------------------------------------------------------------
    # Class methods
    # ----------------------------------------------------------------------

    @classmethod
    def load_fit(
        cls, fit_files, figname_base, rng=None, model_file=None, prior_file=None
    ):
        """
        Restore a stan model from a previously-saved set of csv files. Accepts either a glob pattern or a directory. In the latter case, the most recent fits will be used.

        Parameters
        ----------
        fit_files : str, path-like
            path to previously saved csv files (may be a directory)
        figname_base : str
            path-like base name that all plots will share
        rng : np.random._generator.Generator, optional
            random number generator, by default None (creates a new instance)
        model_file : str, optional
            path to .stan file specifying the likelihood model, by default None.
            Only required for subclasses whose __init__() does not already
            hardcode model_file/prior_file internally.
        prior_file : str, optional
            path to .stan file specifying the prior model, by default None.
            See model_file.
        """
        # initiate a class instance
        init_kwargs = {"figname_base": figname_base, "rng": rng}
        if model_file is not None:
            init_kwargs["model_file"] = model_file
        if prior_file is not None:
            init_kwargs["prior_file"] = prior_file
        C = cls(**init_kwargs)

        # set up the model, be aware of changes between sampling and loading
        C.build_executable()

        # handle if a directory is given instead of a glob pattern
        def _get_prefix(fname):
            _match = re.match(r"(.*)_\d+\.csv", fname)
            return _match.group(1) if _match else fname

        if os.path.isdir(fit_files):
            file_list = get_files_in_dir(fit_files, ".csv")
            fit_prefix, fit_files = [
                (prefix, list(group))
                for prefix, group in groupby(file_list, key=_get_prefix)
            ][-1]
            _logger.warning(f"Using the most recent Stan run, prefix is: {fit_prefix}")

        C._fit = cmdstanpy.from_csv(fit_files)
        fit_time = datetime.strptime(
            C._fit.metadata.cmdstan_config["start_datetime"], "%Y-%m-%d %H:%M:%S %Z"
        ).replace(tzinfo=timezone.utc)
        model_build_time = datetime.fromtimestamp(
            get_mod_time(C._model.exe_file), tz=timezone.utc
        )
        if model_build_time.timestamp() > fit_time.timestamp():
            print("==========================================")
            _logger.error(
                f"Stan executable {C._model.exe_file} has been modified since sampling was performed! This could be due to `git checkout`. Check the file update time with `git log -- {C.model_file}`. Proceed with caution!\n  --> Compile time: {model_build_time} UTC\n  --> Sample time:  {fit_time}"
            )
            print("==========================================")

        # load path to observation data
        try:
            # assume a glob pattern was parsed
            tstamp = (
                os.path.basename(fit_files).split("-")[-1].split("_")[0].split("*")[0]
            )
            dir_name = os.path.dirname(fit_files)
        except TypeError:
            # actually a list of files was parsed
            tstamp = os.path.basename(fit_files[0]).split("-")[-1].split("_")[0]
            dir_name = os.path.dirname(fit_files[0])
        C._input_data_yml_file = os.path.join(dir_name, f"input_data-{tstamp}.yml")
        with open(C._input_data_yml_file, "r") as f:
            C._input_data_and_pars = yaml.safe_load(f)
        for k, v in C._input_data_and_pars["input_files"].items():
            if os.path.getmtime(v["path"]) > v["created"]:
                _logger.error(
                    f"HMQ file {v['path']} has been modified since the Stan model was run, proceed with caution!"
                )
        C._loaded_from_file = True
        return C


class HierarchicalModel_1D(_StanModel):
    def __init__(self, model_file, prior_file, figname_base, rng=None) -> None:
        """
        Hierarchical model for 1-dimensional models.
        See the __init__ documentation for StanModel()
        """
        super().__init__(model_file, prior_file, figname_base, rng)

    @abstractmethod
    def extract_data(self):
        return super().extract_data()

    @abstractmethod
    def set_stan_data(self):
        return super().set_stan_data()

    @abstractmethod
    def _set_stan_data_OOS(self):
        return super()._set_stan_data_OOS()

    @abstractmethod
    def sample_model(self, sample_kwargs={}, diagnose=True):
        return super().sample_model(sample_kwargs, diagnose=diagnose)

    @abstractmethod
    def sample_generated_quantity(self, gq, force_resample=False, state="pred"):
        return super().sample_generated_quantity(gq, force_resample, state)

    def _plot_predictive(
        self,
        xmodel,
        state,
        xobs=None,
        xobs_err=None,
        levels=None,
        ax=None,
        collapsed=True,
    ):
        """
        Plot a predictive check for a 1D Stan model.

        Parameters
        ----------
        xmodel :str
            dictionary key for modelled independent variable
        state : str
            return generated quantities for predictive checks or out-of-sample
            quantities
        xobs :str
            dictionary key for observed independent variable
        xobs_err : str, optional
             dictionary key for observed independent variable scatter, by
             default None
        levels : list, optional
            HDI intervals to plot, by default None
        ax : matplotlib.axes.Axes, optional
            axis to plot to, by default None (creates new instance)
        collapsed : bool, optional
            plotting collapsed observations?, by default True

        Returns
        -------
        ax : matplotlib.axes.Axes
            plotting axis
        """
        if levels is None:
            levels = self._default_hdi_levels
        # levels are fractions (e.g. 0.8), not percentages: lev/200 collapsed
        # every interval onto the median
        quantiles = [0.5 - lev / 2 for lev in levels]
        quantiles.extend([0.5 + lev / 2 for lev in levels])
        quantiles.sort()
        if ax is None:
            fig, ax = plt.subplots(1, 1, squeeze=False)
        obs = self.obs_collapsed if collapsed else self.obs
        xs = self.sample_generated_quantity(xmodel, state=state)
        az.plot_dist(xs, quantiles=quantiles, ax=ax)
        # overlay data
        if xobs_err is None:
            ax.scatter(
                obs[xobs],
                np.zeros(len(obs[xobs])),
                c=obs["label"],
                **self._plot_obs_data_kwargs,
            )
        else:
            colvals = np.unique(obs["label"])
            ncols = len(colvals)
            cmapper = NormedColours(
                np.min(colvals),
                np.max(colvals),
                cmap=self._plot_obs_data_kwargs["cmap"],
            )
            for i, c in enumerate(colvals):
                col = cmapper.get_colour(c)
                mask = obs["label"] == c
                ys = np.zeros(len(obs[xobs][mask]))
                ax.scatter(
                    obs[xobs][mask],
                    np.zeros(len(obs[xobs][mask])),
                    color=col,
                    **self._plot_obs_data_kwargs,
                )
                ax.errorbar(
                    obs[xobs][mask],
                    ys,
                    xerr=obs[xobs_err][mask],
                    c=col,
                    zorder=20,
                    fmt=".",
                    label=("Sims." if i == ncols - 1 else ""),
                )
        # callers use the returned axis
        return ax

    def plot_predictive(
        self,
        xmodel,
        xobs,
        xobs_err=None,
        levels=None,
        ax=None,
        collapsed=True,
        save=True,
    ):
        """
        Predictive plot.
        See docs for _plot_predictive()
        """
        ax = self._plot_predictive(
            xmodel=xmodel,
            state="pred",
            xobs=xobs,
            xobs_err=xobs_err,
            levels=levels,
            collapsed=collapsed,
        )
        fig = ax.get_figure()
        if save:
            savefig(next(self.gen_postpred_plot_name), fig=fig)
        return ax

    def posterior_OOS_plot(
        self, xmodel, levels=None, ax=None, collapsed=True, save=True
    ):
        """
        Posterior out-of-sample plot, observed data is not added to plot.
        See docs for _plot_predictive()
        """
        ax = self._plot_predictive(
            xmodel=xmodel, state="OOS", levels=levels, collapsed=collapsed
        )
        fig = ax.get_figure()
        if save:
            savefig(next(self.gen_postOOS_plot_name), fig=fig)
        return ax


class HierarchicalModel_2D(_StanModel):
    def __init__(self, model_file, prior_file, figname_base, rng=None) -> None:
        """
        Hierarchical model for 2-dimensional models (e.g. regression models).
        See the __init__ documentation for StanModel()
        """
        super().__init__(model_file, prior_file, figname_base, rng)

    # ----------------------------------------------------------------------
    # Abstract interface
    # ----------------------------------------------------------------------

    @abstractmethod
    def extract_data(self):
        return super().extract_data()

    @abstractmethod
    def set_stan_data(self):
        return super().set_stan_data()

    @abstractmethod
    def _set_stan_data_OOS(self, N):
        return super()._set_stan_data_OOS(N)

    @abstractmethod
    def sample_model(self, **kwargs):
        return super().sample_model(**kwargs)

    @abstractmethod
    def diagnose_sample(self, var_names):
        return super().diagnose_sample(var_names)

    # ----------------------------------------------------------------------
    # Arviz helpers
    # ----------------------------------------------------------------------

    def reduce_obs_between_groups(self, ivar, key, newkey, func):
        """
        Apply a reduction algorithm element-wise between groups. This only
        makes sense for regression data, where we might have N observations of
        a dependent variable y at the same independent variable x, and want for
        example the mean of those points.

        Parameters
        ----------
        ivar : str
            indepedent variable name
        key : str
            variable to reduce
        newkey : str
            new variable name
        func : callable
            reduction function
        """
        if newkey in self.obs.keys():
            _logger.warning(
                f"Requested key {newkey} already exists! Transformation will not be reapplied --> Skipping."
            )
        else:
            try:
                assert isinstance(key, str)
            except AssertionError:
                _logger.exception(
                    f"'key' must be a str, not {type(key)}", exc_info=True
                )
                raise
            try:
                for i in range(1, self._num_groups):
                    assert np.allclose(self.obs[ivar][0], self.obs[ivar][i])
            except AssertionError:
                _logger.exception(
                    "Independent variable arrays must all have the same shape and be element-wise equal",
                    exc_info=True,
                )
                raise
            self.obs[f"{ivar}_reduced"] = self.obs[ivar][0]
            self.obs[newkey] = np.full_like(self.obs[f"{ivar}_reduced"], np.nan)
            for i in range(len(self.obs[key][0])):
                self.obs[newkey][i] = func(
                    [self.obs[key][n][i] for n in range(self._num_groups)]
                )
            for k in (f"{ivar}_reduced", newkey):
                self.obs[k] = np.atleast_2d(self.obs[k])

    # ----------------------------------------------------------------------
    # Plotting
    # ----------------------------------------------------------------------

    def _plot_predictive(self, x, y, group, **kwargs):
        """
        Plot predictive-regression like data.

        Parameters
        ----------
        x : str
            x variable to plot. Must be in 'group'.
        y : str
            y variable to plot. Must be in 'group'.
        group : str
            DataTree inference group

        Returns
        -------
        pc : arviz.PlotCollection
            plotting collection
        """
        # sorted copy, so neither the caller's list nor the defaults change
        kwargs["ci_prob"] = sorted(kwargs.get("ci_prob", self._default_hdi_levels))
        kwargs.setdefault("stats", {"credible_interval": {"skipna": True}})
        kwargs.setdefault("smooth", False)
        kwargs.setdefault("xlabeller", self._x_labeller)
        kwargs.setdefault("ylabeller", self._y_labeller)
        kwargs.setdefault("point_estimate", "median")
        visuals = kwargs.pop("visuals", {})
        visuals.setdefault(
            "ci_band",
            {"color": [self.hdi_col_mapper.get_colour(c) for c in kwargs["ci_prob"]]},
        )
        visuals.setdefault(
            "pe_line",
            {"lw": 0.5},
        )
        kwargs["visuals"] = visuals
        try:
            pc = az.plot_lm(
                self._inference_data,
                x=x,
                y=y,
                group=group,
                alpha=0.8,
                **kwargs,
            )
        except KeyError:
            _logger.exception(
                f"Arviz DataTree has groups: {self._inference_data.groups}",
                exc_info=True,
            )
            raise
        return pc

    @abstractmethod
    def plot_posterior_predictive(self, **kwargs):
        """
        Base method for plotting the posterior predictive distribution.

        Returns
        -------
        pc : arviz.PlotCollection
            plotting collection
        """
        pc = self._plot_predictive(
            x=self._independent_qtys,
            y=self._dependent_qtys_posterior,
            group="posterior_predictive",
            **kwargs,
        )
        return pc

    @abstractmethod
    def plot_prior_predictive(self, **kwargs):
        pc = self._plot_predictive(
            x=self._independent_qtys,
            y=self._dependent_qtys_prior,
            group="prior_predictive",
            **kwargs,
        )
        return pc

    @abstractmethod
    def plot_posterior_OOS(self, **kwargs):
        """
        Base method for plotting the posterior OOS distribution.

        Returns
        -------
        pc : arviz.PlotCollection
            plotting collection
        """
        visuals = kwargs.pop("visuals", {})
        visuals.setdefault("observed_scatter", False)
        kwargs["visuals"] = visuals
        pc = self._plot_predictive(
            x=self._independent_qtys_OOS,
            y=self._dependent_qtys_OOS,
            group="predictions",
            **kwargs,
        )
        return pc

    def add_data_to_predictive_plot(
        self, ax, xobs=None, yobs=None, yobs_err=None, collapsed=True
    ):
        """
        Add data a model has been conditioned on to a plot.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            axis to plot to
        xobs : str, optional
            dictionary key for observed independent variable, by default None
        yobs : str, optional
            dictionary key for observed dependent variable, by default None
        yobs_err : str, optional
             dictionary key for observed dependent variable scatter, by default
             None
        collapsed : bool, optional
            plotting collapsed observations?, by default True

        Returns
        -------
        ax : matplotlib.axes.Axes
            axis plotted to
        """
        if xobs is None:
            xobs = self._independent_qtys[0]
        if yobs is None:
            yobs = self._dependent_qtys[0]
        plot_kwargs = deepcopy(self._plot_obs_data_kwargs)
        # overlay data
        obs = self.obs_collapsed if collapsed else self.obs
        if self._num_groups < 2:
            plot_kwargs["cmap"] = "Set1_r"

        # helper function
        def helper_plotting_func():
            colvals = np.unique(obs["label"])
            ncols = len(colvals)
            cmapper = NormedColours(
                np.min(colvals),
                np.max(colvals),
                cmap=plot_kwargs.pop("cmap"),
            )
            for i, c in enumerate(colvals):
                col = cmapper.get_colour(c)
                mask = obs["label"] == c
                label = "Sims." if i == ncols - 1 else ""
                yield mask, col, label

        helper = helper_plotting_func()
        if yobs_err is None:
            for mask, col, label in helper:
                ax.plot(
                    obs[xobs][mask], obs[yobs][mask], c=col, label=label, **plot_kwargs
                )
        else:
            fmt = plot_kwargs.pop("marker")
            for mask, col, label in helper:
                ax.errorbar(
                    obs[xobs][mask],
                    obs[yobs][mask],
                    yerr=obs[yobs_err][mask],
                    c=col,
                    fmt=f"{fmt}-",
                    label=label,
                    **plot_kwargs,
                )
        return ax


class FactorModel_2D(_StanModel):
    def __init__(self, model_file, prior_file, figname_base, rng=None) -> None:
        """
        Hierarchical model for 2-dimensional factor models.
        These models are for when the exchangeability principle of latent
        parameters is not satisfied.
        See the __init__ documentation for StanModel()
        """
        super().__init__(model_file, prior_file, figname_base, rng)

    @abstractmethod
    def extract_data(self):
        return super().extract_data()

    @abstractmethod
    def set_stan_data(self):
        return super().set_stan_data()

    @abstractmethod
    def _set_stan_data_OOS(self):
        return super()._set_stan_data_OOS()

    @abstractmethod
    def sample_model(self, sample_kwargs={}):
        return super().sample_model(sample_kwargs)

    @abstractmethod
    def sample_generated_quantity(self, gq, force_resample=False, state="pred"):
        return super().sample_generated_quantity(gq, force_resample, state)

    def _set_factor_context_idxs(self, k):
        """
        Determine the factor and context indexing based off the dependent
        quantity being modelled.

        Parameters
        ----------
        k : str
            dependent variable used in the factor modelling
        """
        factor_idx = np.full(self.stan_data["N_contexts"], -99)
        idxf0, idxf1 = 0, 0
        context_idx = np.full(self.num_obs_collapsed, -99)
        idxc0, idxc1, last_idxc = 0, 0, 0
        for i, v in enumerate(self.obs[k], start=1):
            try:
                assert v.ndim == 2
            except AssertionError:
                _logger.exception(
                    f"Dependent quantity to be modelled must be two dimensional! Currently has {v.ndim} dimensions.",
                    exc_info=True,
                )
                raise
            idxf1 += v.shape[0]
            factor_idx[idxf0:idxf1] = i
            idxc1 += np.dot(*v.shape)
            _idxc = np.arange(1, v.shape[0] + 1) + last_idxc
            last_idxc = _idxc[-1]
            context_idx[idxc0:idxc1] = np.repeat(_idxc, v.shape[1])
            idxc0 = idxc1
            idxf0 = idxf1
        self.stan_data.update(dict(factor_idx=factor_idx, context_idx=context_idx))

    def _plot_predictive(
        self,
        xmodel,
        ymodel,
        state,
        xobs=None,
        yobs=None,
        yobs_err=None,
        levels=None,
        ax=None,
        collapsed=True,
        show_legend=True,
    ):
        if levels is None:
            levels = copy(self._default_hdi_levels)
        # sorted copy, so a caller's list is not modified
        levels = sorted(levels)
        if ax is None:
            fig, ax = plt.subplots(self.num_groups, 1, sharex="all", sharey="all")
        else:
            ax = ax.flatten()
        ys = self.sample_generated_quantity(ymodel, state=state)
        obs_to_factor = np.full(self.num_obs_collapsed, 0)
        for i in range(self.num_obs_collapsed):
            obs_to_factor[i] = (
                self.stan_data["factor_idx"][self.stan_data["context_idx"][i] - 1] - 1
            )
        for i in range(self.num_groups):
            _logger.info(f"Creating HDI predictive for factor {i}")
            mask = obs_to_factor == i
            _ys = ys[:, mask]
            for lev in levels:
                _logger.debug(f"Fitting level {lev}")
                # levels are fractions, not percentages
                label = f"{lev*100:.0f}% HDI" if i == 0 else ""
                # TODO will this indexing work for GQ values in posterior pred?
                plot_hdi(
                    self.stan_data[xmodel][..., mask],
                    _ys,
                    hdi_prob=lev,
                    ax=ax[i],
                    plot_kwargs={"c": self.hdi_col_mapper.get_colour(lev)},
                    fill_kwargs={
                        "color": self.hdi_col_mapper.get_colour(lev),
                        "alpha": 0.8,
                        "label": label,
                        "edgecolor": None,
                    },
                    smooth=False,
                    hdi_kwargs={"skipna": True},
                )
        if xobs is not None and yobs is not None:
            # overlay data
            obs = self.obs_collapsed if collapsed else self.obs
            if self._num_groups < 2:
                self._plot_obs_data_kwargs["cmap"] = "Set1"
            if yobs_err is None:
                ax.scatter(
                    obs[xobs], obs[yobs], c=obs["label"], **self._plot_obs_data_kwargs
                )
            else:
                colvals = np.unique(obs["label"])
                ncols = len(colvals)
                cmapper = NormedColours(
                    np.min(colvals),
                    np.max(colvals),
                    cmap=self._plot_obs_data_kwargs["cmap"],
                )
                for i, c in enumerate(colvals):
                    col = cmapper.get_colour(c)
                    mask = obs["label"] == c
                    ax.errorbar(
                        obs[xobs][mask],
                        obs[yobs][mask],
                        yerr=obs[yobs_err][mask],
                        c=col,
                        zorder=20,
                        fmt=".",
                        label=("Sims." if i == ncols - 1 else ""),
                    )
        if show_legend:
            ax[0].legend()
        return ax
