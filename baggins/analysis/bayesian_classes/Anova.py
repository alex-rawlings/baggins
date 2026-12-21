import os
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from baggins.analysis.bayesian_classes.StanModel import (
    _StanModel,
    HierarchicalModel_1D,
)
from baggins.env_config import _cmlogger, baggins_dir
from baggins.plotting import savefig

__all__ = ["AnovaModel"]

_logger = _cmlogger.getChild(__name__)


def get_stan_file(f):
    return os.path.join(baggins_dir, f"stan/anova/{f.replace('.stan', '')}.stan")


class AnovaModel(HierarchicalModel_1D):
    def __init__(self, figname_base, rng=None, ylabel=r"$y$", positive=False):
        """
        Bayesian one-way ANOVA: determine whether the means of N samples
        (each of which may have a different number of elements) are the same.

        The observations of each group are modelled with a Student-t
        likelihood with a group-specific location (theta) and scale (sigma),
        so equal variances are not assumed. The group locations and the group
        log-scales are partially pooled. Means are compared via the posterior
        distribution of the pairwise differences between the group means,
        together with a region of practical equivalence (ROPE).

        For strictly-positive quantities (e.g. timescales), set positive=True:
        the model is then fit to log(y), so all HDIs of the group locations
        and of the predictions are strictly positive. The group locations
        theta are then geometric means (the medians of each group), groups
        are compared through the ratio of their geometric means, and the
        scales tau and sigma are on the log(y) scale.

        Parameters
        ----------
        figname_base : str
            path-like base name that all plots will share
        rng : np.random._generator.Generator, optional
            random number generator, by default None (creates a new instance)
        ylabel : str, optional
            label of the observed quantity, by default r"$y$"
        positive : bool, optional
            the observed quantity is strictly positive: fit log(y), by default
            False. A model restored with load_fit() uses the value of the
            original fit.
        """
        super().__init__(
            model_file=get_stan_file("anova"),
            prior_file=get_stan_file("anova_prior"),
            figname_base=figname_base,
            rng=rng,
        )
        self._group_names = None
        self._positive = bool(positive)
        self._independent_qtys = ["group"]
        self._independent_qtys_OOS = ["group_OOS"]
        self.independent_qtys_labs = ["Group"]
        self._dependent_qtys = ["y"]
        self._dependent_qtys_posterior = [
            f"{v}_posterior" for v in self._dependent_qtys
        ]
        self._dependent_qtys_prior = [f"{v}_prior" for v in self._dependent_qtys]
        self._dependent_qtys_OOS = [f"{v}_OOS" for v in self._dependent_qtys]
        self.dependent_qtys_labs = [ylabel]
        self._make_xy_labellers()
        # order must match the 'lprior' array in the Stan model
        self._latent_qtys = [
            "mu_std",
            "tau_std",
            "z",
            "log_sigma_mu",
            "log_sigma_tau",
            "log_sigma_z",
            "nu",
        ]
        self._latent_qtys_labs = [
            r"$\mu'$",
            r"$\tau'$",
            r"$z$",
            r"$\mu_{\log\sigma'}$",
            r"$\tau_{\log\sigma'}$",
            r"$z_{\log\sigma}$",
            r"$\nu$",
        ]
        self._latent_qtys_posterior = [
            "mu",
            "tau",
            "theta",
            "sigma",
            "sigma_theta",
            "nu",
        ]
        self._latent_qtys_posterior_labs = [
            r"$\mu$",
            r"$\tau$",
            r"$\theta$",
            self._sigma_label,
            r"$\sigma_\theta$",
            r"$\nu$",
        ]
        self._latent_qtys_OOS = []
        self._make_latent_labellers()

    # ----------------------------------------------------------------------
    # Properties
    # ----------------------------------------------------------------------

    @property
    def latent_qtys(self):
        return self._latent_qtys

    @property
    def latent_qtys_posterior(self):
        return self._latent_qtys_posterior

    @property
    def group_names(self):
        return self._group_names

    @property
    def positive(self):
        return self._positive

    @property
    def _sigma_label(self):
        return r"$\sigma_{\ln y}$" if self.positive else r"$\sigma$"

    def _resolve_group_names(self, group_names=None):
        """
        Determine the group names to use, e.g. in a plot.

        Parameters
        ----------
        group_names : list, optional
            names of the groups, by default None (the names set in
            extract_data())

        Returns
        -------
        : list
            group names
        """
        if group_names is None:
            return self.group_names
        try:
            assert len(group_names) == self.num_groups
        except AssertionError:
            _logger.exception(
                f"There are {len(group_names)} group names for {self.num_groups} groups!",
                exc_info=True,
            )
            raise
        return [str(g) for g in group_names]

    # ----------------------------------------------------------------------
    # Data methods
    # ----------------------------------------------------------------------

    def extract_data(self, samples=None, group_names=None):
        """
        Set the observed samples. The samples are saved alongside the Stan
        output, so calling this method without arguments on a model restored
        with load_fit() will use the original samples.

        Parameters
        ----------
        samples : list, tuple, dict, optional
            the N samples to compare: a sequence of 1D array-likes (lengths
            may differ), or a dict mapping group name to array-like, by
            default None
        group_names : list, optional
            names of the groups, by default None (the dict keys if samples is
            a dict, otherwise "Group 1", "Group 2", ...)
        """
        if self._loaded_from_file:
            data_opts = self._input_data_and_pars["data_opts"]
            samples = data_opts["samples"]
            group_names = data_opts["group_names"]
            self._positive = data_opts.get("positive", False)
            # the labels depend on the value of positive in the original fit
            self._latent_qtys_posterior_labs[
                self._latent_qtys_posterior.index("sigma")
            ] = self._sigma_label
            self._make_latent_labellers()
        else:
            try:
                assert samples is not None
            except AssertionError:
                _logger.exception(
                    "Samples must be given if not loaded from file!", exc_info=True
                )
                raise
            if isinstance(samples, dict):
                if group_names is None:
                    group_names = [str(k) for k in samples.keys()]
                samples = list(samples.values())
        samples = [np.asarray(s, dtype=float).ravel() for s in samples]
        try:
            assert len(samples) >= 2
        except AssertionError:
            _logger.exception(
                f"At least two samples are required, but {len(samples)} given!",
                exc_info=True,
            )
            raise
        for i, s in enumerate(samples):
            try:
                assert s.size > 0
                assert np.all(np.isfinite(s))
            except AssertionError:
                _logger.exception(
                    f"Sample {i} is empty or contains non-finite values!",
                    exc_info=True,
                )
                raise
        if self.positive:
            try:
                assert all(np.all(s > 0) for s in samples)
            except AssertionError:
                _logger.exception(
                    "All observations must be strictly positive if positive=True!",
                    exc_info=True,
                )
                raise
        try:
            y_all = np.concatenate(samples)
            assert np.std(np.log(y_all) if self.positive else y_all) > 0
        except AssertionError:
            _logger.exception(
                "All observations are identical: the model cannot be fit!",
                exc_info=True,
            )
            raise
        if group_names is None:
            group_names = [f"Group {i}" for i in range(1, len(samples) + 1)]
        try:
            assert len(group_names) == len(samples)
        except AssertionError:
            _logger.exception(
                f"There are {len(group_names)} group names for {len(samples)} samples!",
                exc_info=True,
            )
            raise
        self._group_names = list(group_names)
        if not self._loaded_from_file:
            # save the data so the model can be restored with load_fit()
            self._input_data_and_pars["data_opts"] = dict(
                samples=[s.tolist() for s in samples],
                group_names=self._group_names,
                positive=self.positive,
            )
        self.reset_obs_collapsed()
        self.obs = {"y": samples}
        self.collapse_observations(["y"])
        _logger.info(
            f"Set {self.num_obs} observations in {self.num_groups} groups: {self.points_per_group}"
        )

    def _set_stan_data_OOS(self):
        """
        Set the out-of-sample Stan data variables: one prediction per group.
        """
        self._num_OOS = self.num_groups
        self.stan_data.update(
            {
                "N_OOS": self.num_OOS,
                "group_OOS": np.arange(1, self.num_groups + 1, dtype=int),
            }
        )

    def set_stan_data(self):
        """
        Set the Stan data dictionary used for sampling.
        """
        if self.stan_data is None:
            self.stan_data = {}
        self.stan_data.update(
            {
                "N_obs": self.num_obs_collapsed,
                "N_groups": self.num_groups,
                "group": self.obs_collapsed["label"].astype(int),
                "y": self.obs_collapsed["y"],
                "positive": int(self.positive),
            }
        )
        self._set_stan_data_OOS()

    # ----------------------------------------------------------------------
    # Sampling
    # ----------------------------------------------------------------------

    def sample_model(self, sample_kwargs=None, diagnose=True, pathfinder=True):
        """
        Sample the posterior. See _StanModel.sample_model().
        """
        if not self.stan_data:
            self.set_stan_data()
        _StanModel.sample_model(
            self,
            sample_kwargs=sample_kwargs,
            diagnose=diagnose,
            pathfinder=pathfinder,
        )

    def sample_prior(self, sample_kwargs=None, diagnose=True):
        """
        Sample the prior. See _StanModel.sample_prior().
        """
        if not self.stan_data:
            self.set_stan_data()
        super().sample_prior(sample_kwargs=sample_kwargs, diagnose=diagnose)

    def sample_generated_quantity(self, gq, force_resample=False, as_xarray=False):
        """
        See _StanModel.sample_generated_quantity().
        """
        return _StanModel.sample_generated_quantity(
            self, gq, force_resample=force_resample, as_xarray=as_xarray
        )

    def diagnose_sample(self):
        return super().diagnose_sample(self.latent_qtys)

    # ----------------------------------------------------------------------
    # Mean comparison
    # ----------------------------------------------------------------------

    def _draws(self, v):
        """
        Posterior (or prior, if only the prior has been sampled) draws of a
        variable, with the chains flattened.

        Parameters
        ----------
        v : str
            variable name

        Returns
        -------
        : np.ndarray
            draws, with shape (draws, ...)
        """
        if self._active_group() == "posterior":
            return self._fit.stan_variable(v)
        else:
            return self._prior_fit.stan_variable(v)

    def _pair_draws(self):
        """
        Draws of the pairwise differences between group means, and of the
        corresponding standardised effect sizes. If the model is fit with
        positive=True, the differences are the log ratios of the geometric
        means, log(theta[j] / theta[k]).

        Returns
        -------
        pairs : list
            (j, k) group index pairs
        diff : np.ndarray
            draws of theta[j] - theta[k] (or log(theta[j] / theta[k])), with
            shape (draws, pairs)
        eff : np.ndarray
            draws of the effect size (theta[j] - theta[k]) /
            sqrt((sigma[j]^2 + sigma[k]^2) / 2), with shape (draws, pairs)
        abs_diff : np.ndarray
            draws of theta[j] - theta[k] in the units of the data (the same
            as diff unless positive=True), with shape (draws, pairs)
        """
        theta = self._draws("theta")
        pairs = list(combinations(range(self.num_groups), 2))
        j, k = (np.array(x) for x in zip(*pairs))
        abs_diff = theta[:, j] - theta[:, k]
        if self.positive:
            diff = np.log(theta[:, j]) - np.log(theta[:, k])
        else:
            diff = abs_diff
        sigma = self._draws("sigma")
        eff = diff / np.sqrt(0.5 * (sigma[:, j] ** 2 + sigma[:, k] ** 2))
        return pairs, diff, eff, abs_diff

    def _select_rope(self, diff, eff, abs_diff, rope, rope_abs, rope_effect_size):
        """
        Determine which quantity the ROPE is applied to.

        Parameters
        ----------
        diff, eff, abs_diff : np.ndarray
            output of _pair_draws()
        rope, rope_abs, rope_effect_size : float, tuple, None
            see compare_means()

        Returns
        -------
        lo, hi : float
            ROPE bounds
        test : np.ndarray
            draws of the quantity the ROPE is applied to
        rope_on : str
            name of the quantity the ROPE is applied to
        """
        try:
            assert rope is None or rope_abs is None
        except AssertionError:
            _logger.exception(
                "Only one of 'rope' and 'rope_abs' may be given!", exc_info=True
            )
            raise
        if rope_abs is not None:
            return (*self._rope_bounds(rope_abs), abs_diff, "abs_diff")
        if rope is not None:
            return (*self._rope_bounds(rope), diff, "diff")
        return (*self._rope_bounds(rope_effect_size), eff, "effect_size")

    @staticmethod
    def _rope_bounds(rope):
        if np.isscalar(rope):
            return -abs(rope), abs(rope)
        return tuple(sorted(rope))

    def compare_means(
        self,
        rope=None,
        rope_effect_size=0.1,
        hdi_prob=0.95,
        group_names=None,
        rope_abs=None,
    ):
        """
        Compare the means of each pair of groups.

        A pair is declared "different" if the HDI of the difference lies
        entirely outside the region of practical equivalence (ROPE),
        "equivalent" if the HDI lies entirely inside the ROPE, and "undecided"
        otherwise (Kruschke 2018, AMPPS 1, 270).

        If the model is fit with positive=True, the "diff" columns are the log
        ratio of the geometric means, log(theta_a / theta_b), and "ratio"
        columns giving theta_a / theta_b, and "abs_diff" columns giving
        theta_a - theta_b in the units of the data, are added.

        Parameters
        ----------
        rope : float, tuple, optional
            ROPE on the difference of means, in the units of the data (or on
            the log ratio if positive=True, e.g. 0.05 for ~5%): either a
            half-width or (low, high) bounds, by default None (the ROPE is
            instead applied to the standardised effect size)
        rope_effect_size : float, tuple, optional
            ROPE on the standardised effect size, used if rope and rope_abs
            are None, by default 0.1
        hdi_prob : float, optional
            HDI probability, by default 0.95
        group_names : list, optional
            names of the groups to use in place of those set in
            extract_data(), by default None
        rope_abs : float, tuple, optional
            ROPE on the difference of the group locations, theta_a - theta_b,
            in the units of the data, also if positive=True (e.g. 0.01 for
            10 Myr if the data are in Gyr), by default None. Cannot be given
            with rope.

        Returns
        -------
        : pd.DataFrame
            one row per pair of groups
        """
        names = self._resolve_group_names(group_names)
        pairs, diff, eff, abs_diff = self._pair_draws()
        lo, hi, test, rope_on = self._select_rope(
            diff, eff, abs_diff, rope, rope_abs, rope_effect_size
        )
        diff_hdi = self._hdi(diff, hdi_prob)
        eff_hdi = self._hdi(eff, hdi_prob)
        abs_diff_hdi = self._hdi(abs_diff, hdi_prob)
        test_hdi = {
            "diff": diff_hdi,
            "effect_size": eff_hdi,
            "abs_diff": abs_diff_hdi,
        }[rope_on]
        rows = []
        for i, (j, k) in enumerate(pairs):
            t_lo, t_hi = test_hdi[i]
            if t_lo > hi or t_hi < lo:
                decision = "different"
            elif t_lo >= lo and t_hi <= hi:
                decision = "equivalent"
            else:
                decision = "undecided"
            row = {
                "group_a": names[j],
                "group_b": names[k],
                "diff_mean": np.mean(diff[:, i]),
                "diff_hdi_low": diff_hdi[i, 0],
                "diff_hdi_high": diff_hdi[i, 1],
            }
            if self.positive:
                row.update(
                    {
                        "ratio_median": np.exp(np.median(diff[:, i])),
                        "ratio_hdi_low": np.exp(diff_hdi[i, 0]),
                        "ratio_hdi_high": np.exp(diff_hdi[i, 1]),
                        "abs_diff_mean": np.mean(abs_diff[:, i]),
                        "abs_diff_hdi_low": abs_diff_hdi[i, 0],
                        "abs_diff_hdi_high": abs_diff_hdi[i, 1],
                    }
                )
            row.update(
                {
                    "effect_size_mean": np.mean(eff[:, i]),
                    "effect_size_hdi_low": eff_hdi[i, 0],
                    "effect_size_hdi_high": eff_hdi[i, 1],
                    "P(a>b)": np.mean(diff[:, i] > 0),
                    "P(in ROPE)": np.mean((test[:, i] > lo) & (test[:, i] < hi)),
                    "decision": decision,
                }
            )
            rows.append(row)
        df = pd.DataFrame(rows)
        df.attrs.update({"rope": (lo, hi), "rope_on": rope_on, "hdi_prob": hdi_prob})
        return df

    @staticmethod
    def _hdi(x, hdi_prob):
        """
        Highest density interval of each column of x.

        Parameters
        ----------
        x : np.ndarray
            draws, with shape (draws, n)
        hdi_prob : float
            HDI probability

        Returns
        -------
        : np.ndarray
            HDI bounds, with shape (n, 2)
        """
        xs = np.sort(x, axis=0)
        n = xs.shape[0]
        m = int(np.floor(hdi_prob * n))
        widths = xs[m:] - xs[: n - m]
        idx = np.argmin(widths, axis=0)
        cols = np.arange(xs.shape[1])
        return np.column_stack([xs[idx, cols], xs[idx + m, cols]])

    def test_equal_means(
        self,
        rope=None,
        rope_effect_size=0.1,
        hdi_prob=0.95,
        group_names=None,
        rope_abs=None,
    ):
        """
        Omnibus test of whether all group means are the same.

        Parameters
        ----------
        rope : float, tuple, optional
            ROPE on the difference of means, in the units of the data (or on
            the log ratio if positive=True), by default None (see
            compare_means())
        rope_effect_size : float, tuple, optional
            ROPE on the standardised effect size, used if rope and rope_abs
            are None, by default 0.1
        hdi_prob : float, optional
            HDI probability, by default 0.95
        group_names : list, optional
            names of the groups to use in place of those set in
            extract_data(), by default None
        rope_abs : float, tuple, optional
            ROPE on the difference of the group locations, theta_a - theta_b,
            in the units of the data, also if positive=True (e.g. 0.01 for
            10 Myr if the data are in Gyr), by default None. Cannot be given
            with rope.

        Returns
        -------
        : dict
            P_all_equivalent: probability that every pairwise difference lies
                in the ROPE (i.e. all means are practically the same)
            P_any_different: 1 - P_all_equivalent
            sigma_theta_mean, sigma_theta_hdi: posterior of the standard
                deviation of the group means
            pairwise: output of compare_means()
        """
        _, diff, eff, abs_diff = self._pair_draws()
        lo, hi, test, _ = self._select_rope(
            diff, eff, abs_diff, rope, rope_abs, rope_effect_size
        )
        all_in = np.all((test > lo) & (test < hi), axis=1)
        sigma_theta = self._draws("sigma_theta")
        res = {
            "P_all_equivalent": np.mean(all_in),
            "P_any_different": 1 - np.mean(all_in),
            "sigma_theta_mean": np.mean(sigma_theta),
            "sigma_theta_hdi": tuple(self._hdi(sigma_theta[:, None], hdi_prob)[0]),
            "pairwise": self.compare_means(
                rope=rope,
                rope_effect_size=rope_effect_size,
                hdi_prob=hdi_prob,
                group_names=group_names,
                rope_abs=rope_abs,
            ),
        }
        return res

    def print_summary(self, **kwargs):
        """
        Print the result of test_equal_means(). Keyword arguments are passed
        to test_equal_means().
        """
        res = self.test_equal_means(**kwargs)
        df = res["pairwise"]
        lo, hi = df.attrs["rope"]
        hdi_prob = df.attrs["hdi_prob"]
        print(
            f"\nBayesian ANOVA: {self.num_groups} groups, {self.num_obs} observations"
        )
        print(f"  ROPE on {df.attrs['rope_on']}: [{lo:.3g}, {hi:.3g}]")
        print(
            f"  SD of group means: {res['sigma_theta_mean']:.3g} "
            f"({100 * hdi_prob:.0f}% HDI: {res['sigma_theta_hdi'][0]:.3g}, {res['sigma_theta_hdi'][1]:.3g})"
        )
        print(f"  P(all means practically equal): {res['P_all_equivalent']:.3f}")
        print(f"  P(at least one mean differs):   {res['P_any_different']:.3f}")
        with pd.option_context("display.max_columns", None, "display.width", 200):
            print(df.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
        print()
        return res

    # ----------------------------------------------------------------------
    # Plotting methods
    # ----------------------------------------------------------------------

    def plot_group_means(self, levels=None, figsize=None, group_names=None):
        """
        Plot the HDIs of the group means and scales.

        Parameters
        ----------
        levels : list, optional
            HDI intervals to plot, by default None
        figsize : tuple, optional
            figure size, by default None
        group_names : list, optional
            names of the groups to use in place of those set in
            extract_data(), by default None
        """
        self.group_parameter_plot(
            ["theta", "sigma"],
            figsize=figsize,
            levels=levels,
            xlabel="Group",
            ylabels=[r"$\theta$", self._sigma_label],
            xticklabels=self._resolve_group_names(group_names),
        )

    def plot_pairwise_differences(
        self,
        rope=None,
        rope_effect_size=0.1,
        hdi_prob=0.95,
        ax=None,
        save=True,
        group_names=None,
        rope_abs=None,
    ):
        """
        Forest plot of the pairwise differences between group means, with the
        ROPE shaded.

        Parameters
        ----------
        rope : float, tuple, optional
            ROPE on the difference of means, by default None (see
            compare_means())
        rope_effect_size : float, tuple, optional
            ROPE on the standardised effect size, by default 0.1
        hdi_prob : float, optional
            HDI probability, by default 0.95
        ax : matplotlib.axes.Axes, optional
            plotting axis, by default None (creates new instance)
        save : bool, optional
            save the figure, by default True
        group_names : list, optional
            names of the groups to use in place of those set in
            extract_data(), by default None
        rope_abs : float, tuple, optional
            ROPE on the difference of the group locations, theta_a - theta_b,
            in the units of the data, also if positive=True (e.g. 0.01 for
            10 Myr if the data are in Gyr), by default None. Cannot be given
            with rope.

        Returns
        -------
        ax : matplotlib.axes.Axes
            plotting axis
        """
        df = self.compare_means(
            rope_abs=rope_abs,
            rope=rope,
            rope_effect_size=rope_effect_size,
            hdi_prob=hdi_prob,
            group_names=group_names,
        )
        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=(5, 0.4 * len(df) + 1.5))
        if df.attrs["rope_on"] == "effect_size":
            col, xlabel = "effect_size", "Standardised effect size"
        elif df.attrs["rope_on"] == "abs_diff" and self.positive:
            col, xlabel = "abs_diff", r"$\theta_a-\theta_b$"
        else:
            col = "diff"
            xlabel = (
                r"$\ln(\theta_a/\theta_b)$" if self.positive else "Difference of means"
            )
        lo, hi = df.attrs["rope"]
        ax.axvspan(lo, hi, fc="0.85", ec="none", zorder=0, label="ROPE")
        ax.axvline(0, c="k", lw=0.5, zorder=1)
        cols = {"different": "tab:red", "equivalent": "tab:blue", "undecided": "0.4"}
        ys = np.arange(len(df))[::-1]
        for y, (_, row) in zip(ys, df.iterrows()):
            c = cols[row["decision"]]
            ax.plot([row[f"{col}_hdi_low"], row[f"{col}_hdi_high"]], [y, y], c=c, lw=2)
            ax.plot(row[f"{col}_mean"], y, "o", c=c, mec="k", mew=0.5)
        ax.set_yticks(ys)
        ax.set_yticklabels([f"{a} - {b}" for a, b in zip(df["group_a"], df["group_b"])])
        ax.set_xlabel(f"{xlabel} ({100 * hdi_prob:.0f}% HDI)")
        ax.legend(loc="best")
        if save:
            savefig(next(self.gen_gq_plot_name), fig=ax.get_figure())
        return ax

    def plot_predictive(self, levels=None, ax=None, save=True, group_names=None):
        """
        Plot the observations of each group over the predictive distribution
        of a new observation from that group. The median of each predictive
        distribution is shown as a white line. If the model is fit with
        positive=True, the HDIs are determined for log(y), the scale on which
        the model is fit, and transformed back to y: they are strictly
        positive and contain the median.

        Parameters
        ----------
        levels : list, optional
            HDI intervals to plot, by default None
        ax : matplotlib.axes.Axes, optional
            plotting axis, by default None (creates new instance)
        save : bool, optional
            save the figure, by default True
        group_names : list, optional
            names of the groups to use in place of those set in
            extract_data(), by default None

        Returns
        -------
        ax : matplotlib.axes.Axes
            plotting axis
        """
        group_names = self._resolve_group_names(group_names)
        if levels is None:
            levels = self._default_hdi_levels
        levels = sorted(levels)
        if ax is None:
            fig, ax = plt.subplots(1, 1)
        if self._active_group() == "posterior":
            # one draw per group from the out-of-sample predictions
            pred = self._draws(self._dependent_qtys_OOS[0])
            gen_name = self.gen_postpred_plot_name
        else:
            # prior predictive for each observation, pooled within each group
            yp = self._draws(self._dependent_qtys_prior[0])
            labels = self.obs_collapsed["label"]
            pred = [yp[:, labels == k].ravel() for k in range(1, self.num_groups + 1)]
            gen_name = self.gen_priorpred_plot_name
        for k in range(self.num_groups):
            p = pred[:, k] if isinstance(pred, np.ndarray) else pred[k]
            for lev in levels[::-1]:
                if self.positive:
                    # the model is symmetric in log(y): HDIs of the skewed
                    # distribution of y would sit below the median
                    lo, hi = np.exp(self._hdi(np.log(p)[:, None], lev)[0])
                else:
                    lo, hi = self._hdi(p[:, None], lev)[0]
                ax.fill_between(
                    [k - 0.3, k + 0.3],
                    lo,
                    hi,
                    fc=self.hdi_col_mapper.get_colour(lev),
                    ec="none",
                    zorder=1,
                )
            # median of the predictive distribution
            med = np.median(p)
            ax.plot(
                [k - 0.3, k + 0.3],
                [med, med],
                c="w",
                lw=1.5,
                solid_capstyle="butt",
                path_effects=[pe.Stroke(linewidth=3, foreground="k"), pe.Normal()],
                zorder=1.5,
            )
            yk = self.obs["y"][k]
            ax.plot(
                k + self._rng.uniform(-0.15, 0.15, size=yk.size),
                yk,
                marker=".",
                ls="",
                mec="k",
                mew=0.2,
                c="k",
                zorder=2,
            )
        ax.set_xticks(np.arange(self.num_groups))
        ax.set_xticklabels(group_names)
        ax.set_xlabel(self.independent_qtys_labs[0])
        ax.set_ylabel(self.dependent_qtys_labs[0])
        self.add_hdi_colorbar(ax=ax)
        if save:
            savefig(next(gen_name), fig=ax.get_figure())
        return ax

    def all_prior_plots(self, group_names=None):
        """
        Prior plots generally required for prior predictive checks.

        Parameters
        ----------
        group_names : list, optional
            names of the groups to use in place of those set in
            extract_data(), by default None
        """
        self.plot_predictive(group_names=group_names)
        pc = self.plot_generated_quantity_dist(
            self.latent_qtys_posterior, labeller=self._labeller_latent_posterior
        )
        savefig(next(self.gen_gq_plot_name), fig=pc.viz["figure"].item())

    def all_posterior_plots(
        self,
        rope=None,
        rope_effect_size=0.1,
        hdi_prob=0.95,
        group_names=None,
        rope_abs=None,
    ):
        """
        Posterior plots generally required for predictive checks, parameter
        convergence, and comparing the means.

        Parameters
        ----------
        rope : float, tuple, optional
            ROPE on the difference of means, by default None (see
            compare_means())
        rope_effect_size : float, tuple, optional
            ROPE on the standardised effect size, by default 0.1
        hdi_prob : float, optional
            HDI probability, by default 0.95
        group_names : list, optional
            names of the groups to use in place of those set in
            extract_data(), by default None
        rope_abs : float, tuple, optional
            ROPE on the difference of the group locations, theta_a - theta_b,
            in the units of the data, also if positive=True (e.g. 0.01 for
            10 Myr if the data are in Gyr), by default None. Cannot be given
            with rope.
        """
        self.parameter_diagnostic_plots(
            ["mu", "tau", "sigma_theta", "nu"],
            labeller=self._labeller_latent_posterior,
        )
        self.plot_predictive(group_names=group_names)
        self.plot_group_means(group_names=group_names)
        self.plot_pairwise_differences(
            rope=rope,
            rope_effect_size=rope_effect_size,
            hdi_prob=hdi_prob,
            group_names=group_names,
            rope_abs=rope_abs,
        )
