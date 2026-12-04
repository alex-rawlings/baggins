import os.path
from functools import cached_property
from tqdm import tqdm
import numpy as np
import h5py
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.interpolate import griddata, RectBivariateSpline
import pygad
from baggins.env_config import _cmlogger
from baggins.analysis.analyse_snap import (
    hardening_radius,
    influence_radius,
    get_inner_rho_and_sigma,
    find_individual_bound_particles,
)
from baggins.mathematics import radial_separation, fit_ellipse, eccentricity, iqr
from baggins.plotting import extract_contours_from_plot
from baggins.utils import get_snapshots_in_dir

_logger = _cmlogger.getChild(__name__)

__all__ = ["PotentialFitter"]


class PotentialFitter:
    def __init__(self, snapfile, oblate=False, major_axis="x", mask=None):
        """
        Class to fit an elliptical potential to a snapshot, and determine the other quantities such as stellar density and velocity dispersion, required to create the analytical expectation for a sinking SMBH binary.

        Parameters
        ----------
        snapfile : path-like, list
            path to snapshot or list of snapshots
        oblate : bool, optional
            use an oblate system, by default False
        major_axis : str, optional
            major axis of ellipse, by default "x"
        mask : pygad.Mask, optional
            mask to be applied to snapshot, by default None
        """
        if isinstance(snapfile, (list, tuple)):
            # list of snapshots (os.path.isfile() raised on a list)
            self.snapfile = self._get_bound_binary_snap(list(snapfile))
        elif os.path.isfile(snapfile):
            self.snapfile = snapfile
        else:
            self.snapfile = self._get_bound_binary_snap(get_snapshots_in_dir(snapfile))
        if self.snapfile is None:
            raise ValueError("No snapshot with a bound SMBH binary found!")
        _logger.info(f"Fitting potential to {self.snapfile}")
        self.oblate = oblate
        self.major_axis = major_axis
        snap = pygad.Snapshot(self.snapfile, physical=True)
        if mask is not None:
            snap = snap[mask]
        _logger.debug(f"There are {len(snap)} particles")
        pygad.Translation(-pygad.analysis.center_of_mass(snap.bh)).apply(snap)
        self.rinfl = list(influence_radius(snap, combined=True).values())[0]
        self.a_hard = hardening_radius(snap.bh["mass"], self.rinfl).view(np.ndarray)
        bh_sep = pygad.utils.geo.dist(np.diff(snap.bh["pos"], axis=0))
        _logger.info(f"BH separation is {bh_sep}")
        _logger.debug(f"Influence radius is {self.rinfl}")
        _logger.debug(f"Hardening radius is {self.a_hard}")

        # grid the potential from those stars that are in the plane
        # perpendicular to the angular momentum vector of the BH binary
        L = np.cross(np.diff(snap.bh["pos"], axis=0), np.diff(snap.bh["vel"], axis=0))
        Lhat = (L / np.linalg.norm(L))[0]
        self.stars = snap.stars[abs(np.dot(snap.stars["pos"], Lhat)) < 1e-2]
        # in-plane basis (e_a, e_b); reduces to (x, z) when L is along +y, which
        # the previous hard-coded pos[:, [0, 2]] gridding assumed
        ref = np.array([1.0, 0.0, 0.0]) if abs(Lhat[0]) < 0.9 else np.array([0, 0, 1.0])
        e_a = ref - np.dot(ref, Lhat) * Lhat
        e_a /= np.linalg.norm(e_a)
        e_b = np.cross(e_a, Lhat)
        self._plane_basis = np.stack((e_a, e_b), axis=-1)
        self.bh_sep = float(bh_sep)
        if self.bh_sep > self.rinfl:
            _logger.warning("BH separation is larger than the binary influence radius!")
        assert len(self.stars) > 10
        self.ellipse_angle = None
        self._fitted_ellipse = None

    @property
    def e_spheroid(self):
        return self._e_spheroid

    @e_spheroid.setter
    def e_spheroid(self, v):
        self._e_spheroid = v
        for k in ("_e2s", "A1", "A3"):
            self.__dict__.pop(k, None)

    @cached_property
    def _e2s(self):
        return self.e_spheroid**2

    @cached_property
    def A1(self):
        if self.oblate:
            return (
                np.sqrt(1 - self._e2s)
                / self._e2s
                * (
                    np.arcsin(self.e_spheroid) / self.e_spheroid
                    - np.sqrt(1 - self._e2s)
                )
            )
        else:
            return (
                (1 - self._e2s)
                / self._e2s
                * (
                    1 / (1 - self._e2s)
                    - 1
                    / (2 * self.e_spheroid)
                    * np.log((1 + self.e_spheroid) / (1 - self.e_spheroid))
                )
            )

    @cached_property
    def A3(self):
        if self.oblate:
            return (
                2
                * np.sqrt(1 - self._e2s)
                / self._e2s
                * (
                    1 / np.sqrt(1 - self._e2s)
                    - np.arcsin(self.e_spheroid) / self.e_spheroid
                )
            )
        else:
            return (
                2
                * (1 - self._e2s)
                / self._e2s
                * (
                    1
                    / (2 * self.e_spheroid)
                    * np.log((1 + self.e_spheroid) / (1 - self.e_spheroid))
                    - 1
                )
            )

    @property
    def X(self):
        return self._X

    @property
    def Y(self):
        return self._Y

    @property
    def R(self):
        return radial_separation(
            np.stack((self.X.flatten(), self.Y.flatten()), axis=-1)
        )

    @property
    def pot(self):
        return self._pot

    @property
    def pot_analytic(self):
        return self.A3 * self.X**2 + self.A1 * self.Y**2

    def __str__(self):
        s = f"{self.__class__.__name__}: e_spheroid={self.e_spheroid:.3f}, oblate={self.oblate}, phi={np.degrees(self.ellipse_angle):.3f}"
        return s

    def _get_bound_binary_snap(self, sl):
        # returns None if no snapshot has a bound binary
        for i, sf in enumerate(sl):
            snap = pygad.Snapshot(sf, physical=True)
            bound_ids = find_individual_bound_particles(snap)
            if len(set(snap.bh["ID"]).intersection(set(bound_ids))) > 0:
                return sf
            snap.delete_blocks()
            pygad.gc_full_collect()
        return None

    def _get_last_snap_with_binary(self, sl):
        """
        Determine which snapshot in a series is the last to have a SMBH binary.

        Parameters
        ----------
        sl : list
            list of snapshots

        Returns
        -------
        : str
            snapshot name
        """
        for i, sf in enumerate(sl):
            with h5py.File(sf, "r") as f:
                if len(f["/PartType5/ParticleIDs"][:]) < 2:
                    return sl[i - 1]
        else:
            _logger.warning(
                "All snapshots have at least two BHs! Returning last snapshot..."
            )
            return sl[-1]

    def _set_default_contour_kwargs(self, dt, da):
        """
        Set default contour keyword arguments for plots.

        Parameters
        ----------
        dt : dict
            kwargs for the true potential
        da : dict
            kwargs for the analytical potential

        Returns
        -------
        : tuple
            kwarg dictionaries
        """
        for d in (dt, da):
            # for the true potential
            d.setdefault(
                "levels",
                lambda p: np.sort(np.geomspace(np.nanmin(p), np.nanmax(p), 20)),
            )
            d.setdefault("linestyles", "-")
            d.setdefault("linewidths", 0.5)
        dt.setdefault("colors", "k")
        da.setdefault("colors", "r")
        return dt, da

    def _rotate(self, x, y, phi):
        """
        Rotate the potential anticlockwise by some angle from the +x axis.

        Parameters
        ----------
        x : float, array-like
            x coordinate
        y : float, array-like
            y coordinate
        phi : float, array-like
            rotation angle

        Returns
        -------
        : tuple
            new x-y coordinates for rotation
        """
        xr = np.cos(phi) * x - np.sin(phi) * y
        yr = np.cos(phi) * y + np.sin(phi) * x
        return xr, yr

    def fit_potential(self, extent=1, levels=None):
        """
        Fit the potential of a snapshot in a thin plane about the SMBH binary.

        Parameters
        ----------
        extent : float, optional
            spatial extent of snapshot, by default 1
        levels : int, foat, or str, optional
            contour levels, by default None

        Returns
        -------
        e_spheroid_vals : list
            eccentricity of ellipsoids
        phi_vals : list
            rotation angle of ellipsoids
        """
        grid1d = np.linspace(-extent, extent, 400)
        self._X, self._Y = np.meshgrid(grid1d, grid1d)
        # coordinates in the plane perpendicular to L
        xy = np.asarray(self.stars["pos"]) @ self._plane_basis
        self._pot = np.array(griddata(xy, self.stars["Epot"], (self.X, self.Y)))
        if levels is None:
            # take the potential at the BH separation. The spline cannot take
            # the NaNs griddata returns outside the convex hull, so fill those
            # with nearest values; transpose as meshgrid uses 'xy' indexing
            # (pot[i, j] is at x_j, y_i)
            pot_filled = self.pot.copy()
            nan_mask = np.isnan(pot_filled)
            if np.any(nan_mask):
                pot_filled[nan_mask] = griddata(
                    xy,
                    self.stars["Epot"],
                    (self.X[nan_mask], self.Y[nan_mask]),
                    method="nearest",
                )
            pot_interp = RectBivariateSpline(grid1d, grid1d, pot_filled.T)
            ecc_to_try = np.arange(0, 1, 0.1)
            pot_vals = np.full((len(ecc_to_try), 100), np.nan)
            a = min(self.rinfl, 0.5 * self.bh_sep)
            _logger.debug(f"Trial ellipse semimajor axis set to {a:.2e} kpc")
            # determine different ellipticities, find the one with the least variance
            for i, ecc in tqdm(
                enumerate(ecc_to_try),
                total=pot_vals.shape[0],
                desc="Trialling ellipticities",
            ):
                t = np.linspace(0, 2 * np.pi, pot_vals.shape[1])
                # centre-origin ellipse (the focus-origin form was used before,
                # but the potential is centred on the BH centre of mass)
                rth = a * np.sqrt(1 - ecc**2) / np.sqrt(1 - (ecc * np.cos(t)) ** 2)
                pot_vals[i, :] = pot_interp.ev(rth * np.cos(t), rth * np.sin(t))
            best_e_idx = np.argmin(iqr(pot_vals, axis=1))
            _logger.debug(
                f"Ellipse with e={ecc_to_try[best_e_idx]} has minimum potential IQR"
            )
            # median potential along the ellipse described by r
            levels = [np.nanmedian(pot_vals[best_e_idx, :])]
        elif levels == "median":
            levels = [np.nanmedian(self.pot)]
        else:
            try:
                assert isinstance(levels, (list, int))
            except AssertionError:
                _logger.exception(
                    f"levels must be a list, an int, or 'median', not {levels}",
                    exc_info=True,
                )
                raise
        _logger.debug(f"Using level {levels}")
        _fig, _ax = plt.subplots()  # plot to a temporary figure
        p = _ax.contour(self.X, self.Y, self.pot, levels=levels)
        plt.close(_fig)
        xc, yc = extract_contours_from_plot(p=p)
        try:
            assert xc
        except AssertionError:
            _logger.exception(
                "No contours fit! Try changing 'level' parameter.", exc_info=True
            )
            raise
        e_spheroid_vals = []
        phi_vals = []
        for i, (x, y) in enumerate(zip(xc, yc)):
            ellip, a, b, phi = fit_ellipse(x, y)
            e_spheroid_vals.append(eccentricity(a, b))
            phi_vals.append(phi)
        if len(e_spheroid_vals) == 1:
            self.e_spheroid = e_spheroid_vals[0]
            self.ellipse_angle = phi_vals[-1] + (
                np.pi / 2 if self.major_axis == "y" else 0
            )
            self._fitted_ellipse = ellip
        return e_spheroid_vals, phi_vals

    def get_galaxy_properties(self):
        """
        Determine the density and velocity dispersion interior to the hardening radius.
        # TODO should this be for just stars, or DM as well?

        Returns
        -------
        : tuple
            density and velocity dispersion
        """
        snap = pygad.Snapshot(self.snapfile, physical=True)
        pygad.Translation(-pygad.analysis.center_of_mass(snap.bh)).apply(snap)
        return get_inner_rho_and_sigma(
            snap.stars, extent=pygad.UnitScalar(self.a_hard, units=snap["r"].units)
        )

    def plot(self, ax=None, tpkwargs=None, apkwargs=None):
        """
        Plot the true and analytical potentials.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            plotting axes, by default None
        tpkwargs : dict, optional
            true potential kwargs, by default None
        apkwargs : dict, optional
            analytical potential kwargs, by default None

        Returns
        -------
        ax : matplotlib.axes.Axes
            plotting axes
        """
        if ax is None:
            fig, ax = plt.subplots()
        # copies: the defaults were shared dicts whose "levels" got replaced by
        # the first call's arrays
        tpkwargs = {} if tpkwargs is None else dict(tpkwargs)
        apkwargs = {} if apkwargs is None else dict(apkwargs)
        self._set_default_contour_kwargs(tpkwargs, apkwargs)
        Xr, Yr = self._rotate(self.X, self.Y, -self.ellipse_angle)
        if callable(tpkwargs["levels"]):
            tpkwargs["levels"] = tpkwargs["levels"](self.pot)
        cpr = ax.contour(Xr, Yr, self.pot, **tpkwargs)
        if self._fitted_ellipse is not None:
            ax.plot(
                *self._rotate(*self._fitted_ellipse, -self.ellipse_angle),
                lw=1,
                c="tab:purple",
                label="Fitted ellipse",
            )

        if callable(apkwargs["levels"]):
            apkwargs["levels"] = apkwargs["levels"](self.pot_analytic)
        cpa = ax.contour(
            self.X, self.Y, self.pot_analytic, label="Analytic", **apkwargs
        )
        ax.set_title(f"es = {self.e_spheroid:.3f}")
        ax.legend()
        handles, labels = ax.get_legend_handles_labels()
        for cp, lab in zip((cpr, cpa), ("True", "Analytic")):
            # ContourSet.collections was removed in matplotlib 3.10
            _cpc = cp.collections[0] if not hasattr(cp, "get_paths") else cp
            proxyline = Line2D(
                [0],
                [0],
                c=np.atleast_2d(_cpc.get_edgecolor())[0],
                lw=np.atleast_1d(_cpc.get_linewidth())[0],
            )
            handles.append(proxyline)
            labels.append(lab)
        ax.legend(handles, labels)
        return ax

    def plot_potential_1D(self, ax=None):
        """
        Plot the potential as a function of radius.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            plotting axes, by default None

        Returns
        -------
        ax : matplotlib.axes.Axes
            plotting axes, by default None
        """
        if ax is None:
            fig, ax = plt.subplots()
            ax.set_xlabel("r/kpc")
            ax.set_ylabel("-Potential")
        ax.loglog(self.R, -self.pot.flatten(), marker=".", ls="", markersize=1)
        return ax
