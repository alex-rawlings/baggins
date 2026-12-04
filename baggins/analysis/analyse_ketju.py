import copy
import numpy as np
import scipy.spatial.distance
import scipy.signal
import scipy.optimize
import scipy.integrate
import ketjugw
from baggins.analysis.helpers import KetjuMergerInfo
from baggins.general.list_ops import get_idx_in_array
from baggins.general import units
from baggins.mathematics import (
    radial_separation,
    angle_between_vectors,
    project_orthogonal,
    equal_tail_indices,
)
from baggins.env_config import _cmlogger

__all__ = [
    "find_pericentre_time",
    "interpolate_particle_data",
    "get_bh_particle_pair",
    "get_bound_binary",
    "get_binary_before_bound",
    "get_bh_after_merger",
    "linear_fit_get_H",
    "linear_fit_get_K",
    "analytic_evolve_peters_quinlan",
    "determine_merger_timescale",
    "get_hard_timespan",
    "find_idxs_of_n_periods",
    "impact_parameter",
    "move_to_centre_of_mass",
    "deflection_angle",
    "first_major_deflection_angle",
]

_logger = _cmlogger.getChild(__name__)

# common units
myr = 1e6 * ketjugw.units.yr
kpc = 1e3 * ketjugw.units.pc


def find_pericentre_time(bh1, bh2, height=-10, return_sep=False, **kwargs):
    """
    Determine the time (in Myr) of pericentre passages of the BHs with the
    scipy.signals.find_peaks() function

    Parameters
    ----------
    bh1 : ketjugw.Particle
        ketju bh
    bh2 : ketjugw.Particle
        ketju bh
    height : float, optional
        peaks required to have a height greater than this, by default -10
    return_sep : bool, optional
        return the positional-separation array, by default False
    kwargs: other keyword arguments for scipy.signal.find_peaks()

    Returns
    -------
    : float
        time of pericentre passages
    peak_idxs : np.ndarray
        index position of pericentre passage in BH Particle attribute arrays
    sep : np.ndarray, optional
        separation between the BHs as a function of time
    """
    sep = radial_separation(bh1.x / kpc, bh2.x / kpc)
    # pericentre is found by negating the separation, and identifying those
    # peaks close to 0
    peak_idxs = scipy.signal.find_peaks(-sep, height=height, **kwargs)[0]
    if return_sep:
        return bh1.t[peak_idxs], peak_idxs, sep * kpc
    else:
        return bh1.t[peak_idxs], peak_idxs


def interpolate_particle_data(p_old, t):
    """
    Interpolate the attributes of particle bhold to the times specifed by t.

    Parameters
    ----------
    p_old : ketjugw.Particle
        object to do the interpolation for
    t : np.ndarray
        times to interpolate data to

    Returns
    -------
    p_new : ketjugw.Particle
        object with interpolated data
    """
    # initialise the new particle object
    p_new = ketjugw.Particle(t=-1, m=-1, x=np.full(3, np.nan), v=np.full(3, np.nan))
    setattr(p_new, "t", t)
    for k, v in p_old.__dict__.items():
        v = np.asarray(v)
        if v.ndim == 1:
            interpolated = np.interp(t, p_old.t, v, left=np.nan, right=np.nan)
        elif v.ndim == 2:
            # np.interp only accepts 1-D fp, so interpolate column-by-column
            # for vector attributes (x, v, spin, ...) of shape (N, M)
            interpolated = np.column_stack(
                [
                    np.interp(t, p_old.t, v[:, i], left=np.nan, right=np.nan)
                    for i in range(v.shape[1])
                ]
            )
        else:
            raise ValueError(f"Cannot interpolate attribute '{k}' with shape {v.shape}")
        setattr(p_new, k, interpolated)
    _logger.debug(
        f"Interpolated particle: t0 {p_old.t[0]} -> {p_new.t[0]}, tf {p_old.t[-1]} -> {p_new.t[-1]}, len {len(p_old)} -> {len(p_new)}"
    )
    return p_new


def _get_tmax_helper(p1, p2):
    """
    Return the maximum time shared between two particles.

    Parameters
    ----------
    p1 : ketjugw.Particle
        particle 1
    p2 : ketjugw.Particle
        particle 2

    Returns
    -------
    : float
        maximum common time
    """
    return min(p1.t[-1], p2.t[-1])


def get_bh_particle_pair(ketju_file, ids=None, interp=False):
    """
    Return the bh particles in the (usually-named) ketju_bhs.hdf5 file.
    This is really just a wrapper that ensures:
    - the BHs are still separate particles (if a merger occurs, the time
    series of one particle will be longer than the other)
    - the BHs have the same time domain (Gadget-only integration will
    generally produce bh1.t[i] != bh2.t[i], causing problems for later
    calculations). Interpolation is performed to overcome this, if
    necessary.

    Parameters
    ----------
    ketju_file : str
        path to ketju_bhs.hdf5 file to analyse
    ids : list, optional
        BH ids to include in the pair, by default None (raises an error of more than 2 BHs present)
    interp : bool, optional
        iterpolate particle data to consistent time domain, by default False

    Returns
    -------
    bh1 : ketjugw.Particle
        bh particle with (maybe interpolated) consistent time data
    bh2 : ketjugw.Particle
        bh particle with (maybe interpolated) consistent time data
    """
    bhs = ketjugw.data_input.load_hdf5(ketju_file)
    if ids is None:
        assert len(bhs) == 2
        bh1, bh2 = bhs.values()
    else:
        bh1 = bhs[ids[0]]
        bh2 = bhs[ids[1]]

    # perform interpolation if needed
    if interp:
        _logger.warning(
            "Particle time series may not be consistent with each other: linear interpolation will be performed"
        )
        t_for_interp = np.arange(
            max(bh1.t[0], bh2.t[0]),
            _get_tmax_helper(bh1, bh2),
            min([np.min(np.diff(bh.t)) for bh in (bh1, bh2)]),
        )
        bh1 = interpolate_particle_data(bh1, t_for_interp)
        bh2 = interpolate_particle_data(bh2, t_for_interp)
    tmax = _get_tmax_helper(bh1, bh2)
    return bh1[bh1.t < tmax], bh2[bh2.t < tmax]


def get_bound_binary(ketju_file, **kwargs):
    """
    Return the data from the ketju_bhs.hdf5 file corresponding to when the
    binary becomes (and remains) bound.

    Parameters
    ----------
    ketju_file : str
        path to ketju_bhs.hdf5 file to analyse
    kwargs :
        other options parsed to get_bh_particle_pair()

    Returns
    -------
    bh1 : ketjugw.Particle
        object for bh1, where the particle has the same time domain as bh2
    bh2 : ketjugw.Particle
        same as bh1, but for bh2
    """
    kwargs.setdefault("interp", False)
    bh1, bh2 = get_bh_particle_pair(ketju_file, **kwargs)
    idx1, idx2 = equal_tail_indices(bh1.t, bh2.t)
    _logger.debug(
        f"BH particles have equal time arrays from indices {idx1} (BH1) and {idx2} (BH2)."
    )
    try:
        bh1, bh2 = list(
            ketjugw.find_binaries(
                [bh1[idx1:], bh2[idx2:]], remove_unbound_gaps=True
            ).values()
        )[0]
        if len(bh1) == 1 or len(bh2) == 1:
            raise AssertionError("Length of 'bound binary' is 1")
    except Exception as e:
        # leave reporting of the traceback to the caller, which may handle it
        _logger.debug(f"No binaries found in {ketju_file}: {e!r}")
        raise
    return bh1, bh2


def get_binary_before_bound(ketju_file, **kwargs):
    """
    Return the data from the ketju_bhs.hdf5 file corresponding to before when
    the binary becomes (and remains) bound.

    Parameters
    ----------
    ketju_file : str
        path to ketju_bhs.hdf5 file to analyse

    Returns
    -------
    bh1 : ketjugw.Particle
        object for bh1, where the particle has the same time domain as bh2
    bh2 : ketjugw.Particle
        same as bh1, but for bh2
    bound_state : str
        how binary is behaving
    """
    kwargs["interp"] = True
    bh1, bh2 = get_bh_particle_pair(ketju_file, **kwargs)
    energy_mask = ketjugw.orbital_energy(bh1, bh2) > 0
    unbound_idxs = np.flatnonzero(energy_mask)
    if len(unbound_idxs) == 0:
        bound_state = "always"
        try:
            raise AssertionError("Binary system is never unbound!")
        except AssertionError:
            _logger.exception("Binary system is never unbound!", exc_info=True)
            raise
    elif energy_mask[-1]:
        # data ends unbound: use all data (a slice end of -1 dropped the last
        # sample before)
        bound_idx = None
        if np.all(energy_mask):
            _logger.warning(
                "Binary system has not become bound! We will use all data from the BH particles."
            )
            bound_state = "never"
        else:
            _logger.warning(
                "Binary system is oscillating between bound and unbound, and data ends at an unbound point. We will use all data from the BH particles."
            )
            bound_state = "oscillate"
    else:
        # up to (and including) the last unbound sample
        bound_idx = unbound_idxs[-1] + 1
        bound_state = "normal"
    return bh1[:bound_idx], bh2[:bound_idx], bound_state


def get_bh_after_merger(ketju_file):
    """
    Convenenience method to get the post-merger BH data.

    Parameters
    ----------
    ketju_file : str
        path to ketju_bhs.hdf5 file to analyse

    Returns
    -------
    bh : ketjugw.Particle
        remnant BH particle
    """
    bhs = ketjugw.data_input.load_hdf5(ketju_file)
    assert len(bhs) == 2
    # TODO generalise this to more than two BHs
    merger = KetjuMergerInfo(ketju_file)
    tmax = _get_tmax_helper(*bhs.values())
    # merger fields are length-1 arrays and ketjugw keys are strings
    bh = bhs[str(int(np.ravel(merger.ID_remnant)[0]))]
    return bh[bh.t > tmax]


def _do_linear_fitting(t, y, t0, tspan, return_idxs=False):
    """
    Wrapper around scipy's curve_fit, with start and end indices of the values
    to fit from an array also calculated.

    Parameters
    ----------
    t : np.ndarray
        times, a subset of which the linear fit will be performed over
    y : np.ndarray
        corresponding y data, such that y = f(t)
    t0 : float
        time to begin the fit (must be same units as t)
    tspan : float
        duration over which the fit should be performed
    return_idxs : bool, optional
        return the array indices corresponding to t0 and t0+tspan, by default
        False

    Returns
    -------
    popt : np.ndarray
        optimal parameter values [a,b], such that y = a*t+b
    idxs : list, optional
        indices corresponding to [t0, t0+tspan] if return_idxs is True
    """
    # determine index of t0 in t
    t0idx = np.argmax(t0 < t)
    tfidx = np.argmax(t0 + tspan < t)
    # error when t0+tspan==t[-1]
    if t0 + tspan >= t[-1]:
        tfidx = -1
        _logger.warning(
            "Analytical fit to binary evolution done to the end of the time data -> proceed with caution!"
        )
    # assume dy/dt is a approx. linear
    popt, pcov = scipy.optimize.curve_fit(
        lambda x, a, b: a * x + b, t[t0idx:tfidx], y[t0idx:tfidx]
    )
    if return_idxs:
        return popt, [t0idx, tfidx]
    else:
        return popt


def linear_fit_get_H(t, a, t0, tspan, Gps):
    """
    Determine the hardening rate H by performing a linear fit to the time
    derivative of the inverse of the semimajor axis. The equation can be found
    in Merritt 2013, Eq, 8.15.

    Parameters
    ----------
    t : np.ndarray
        times corresponding to the orbital parameters [yr]
    a : np.ndarray
        semimajor axis values [pc]
    t0 : float
        time to start the linear fit
    tspan : float
        "duration" of linear fit
    Gps : float
        quantity G*rho/sigma in [1 / (pc * yr)]

    Returns
    -------
    : float
        hardening coefficient H
    """
    grad, c = _do_linear_fitting(t, 1 / a, t0, tspan)
    return grad / Gps


def linear_fit_get_K(t, e, t0, tspan, H, Gps, a):
    """
    Determine the constant K in the evolution of eccentricity. The equation can
    be found in Merritt 2013 Eq. 8.32, or in a nicer form in Mannerkoski 2019
    Eq. 15.

    Parameters
    ----------
    t : np.ndarray
        times corresponding to the orbital parameters [yr]
    e : np.ndarray
        eccentricity values
    t0 : float
        time to start the linear fit
    tspan : float
        "duration" of linear fit
    H : float
        hardening coefficient
    Gps : float
        constant G * density / sigma  [(pc * yr)^-1]
    a : np.ndarray
        semimajor axis values

    Returns
    -------
    : float
        eccentricity evolution constant K
    """
    popt, idxs = _do_linear_fitting(t, e, t0, tspan, return_idxs=True)
    delta_e = popt[0] * tspan  # A * t1 + B - (A * t0 + B)
    integral_a = scipy.integrate.trapezoid(a[idxs[0] : idxs[1]], t[idxs[0] : idxs[1]])
    return delta_e / (Gps * H * integral_a)


def analytic_evolve_peters_quinlan(a0, e0, t0, tf, m1, m2, HGp_s, K, N_orbits=2):
    """
    Analytically evolve a BH binary assuming hardening due to both stellar
    scattering and GW emission

    Parameters
    ----------
    a0 : float
        initial semimajor axis
    e0 : float
        initial eccentricty
    t0 : float
        initial time of integration
    tf : float
        final time of integration
    m1 : float
        mass of particle 1
    m2 : float
        mass of particle 2
    HGp_s : float
        hardening constant * G * density / sigma  [(pc * yr)^-1]
    K : float
        eccentricity constant
    N_orbits : float, optional
        number of orbits to store values for, by default 2

    Returns
    -------
    tp : np.ndarray
        sampled integration times
    ap : np.ndarray
        integrated semimajor axis
    ep : np.ndarray
        integrated semimajor axis
    """
    # convert Gps to units used by ketjugw
    HGp_s = HGp_s / (ketjugw.units.pc * ketjugw.units.yr)

    def quinlan_derivatives(a, e, m1, m2):
        dadt = -(a**2) * HGp_s
        dedt = -dadt / a * K
        return dadt, dedt

    propagate_time = 8 * (tf - t0) + t0
    ap, ep, _, _, tp = ketjugw.orbit.peters_evolution(
        a0=a0,
        e0=e0,
        m1=m1,
        m2=m2,
        ts=(t0, propagate_time, N_orbits),
        ext_derivs=quinlan_derivatives,
    )
    return tp, ap, ep


def determine_merger_timescale(
    a0, e0, t0, tf, m1, m2, HGp_s, K, atol=1e-3, N_orbits=2, etol=1e-3, nrep=1000
):
    """
    Determine the merger timescale for a system. If the system mergers over a period longer than the Hubble time, the merger time is set to infinity.
    Parameters are as function `analytic_evolve_peters_quinlan()` with the addition of:

    Parameters
    ----------
    atol : float, optional
        semimajor axis below which merger assumed [pc], by default 1e-3
    etol : float, optional
        eccentricity below which merger assumed, by default 1e-3

    Returns
    -------
    : float
        merger timescale in Myr
    """
    try:
        assert nrep > 0
    except AssertionError:
        _logger.exception(
            "Number of search repetitions must be greater than 0!", exc_info=True
        )
        raise
    af = np.inf
    ef = np.inf
    n = 0
    # af is in pc below, so atol stays in pc (was converted to ketjugw units)
    while af > atol and ef > etol and n < nrep:
        tp, ap, ep = analytic_evolve_peters_quinlan(
            a0=a0,
            e0=e0,
            t0=t0,
            tf=tf,
            m1=m1,
            m2=m2,
            HGp_s=HGp_s,
            K=K,
            N_orbits=N_orbits,
        )
        af = ap[-1] / ketjugw.units.pc
        ef = ep[-1]
        if tp[-1] / units.Gyr > 14:
            return np.inf
        n += 1
        tf *= 2
    try:
        assert n < nrep
    except AssertionError:
        _logger.exception(
            f"Merger timescale has not converged: system has final a={af:.3e} and e={ef:.3e}",
            exc_info=True,
        )
        raise
    return tp[-1] / units.Myr


def get_hard_timespan(t, a, t_s, ah_s):
    """
    Determine for how long a binary is hard, e.g. the binary semimajor axis is
    less than the hardening radius. Linear interpolation is used to find values of a between snapshot measurements.

    Parameters
    ----------
    t : array-like
        time where the binary is bound (E<0)
    a : array-like
        semimajor axis of the binary
    t_s : list
        time of snapshots where binary is bound (same units as t)
    ah_s : list
        semimajor axis of binary at snapshot times (same units as a)

    Returns
    -------
    float
        time duration where the binary is hard
    int
        array index corresponding to when the binary first becomes hard
    """
    bool_arr = a < np.interp(t, t_s, ah_s)
    return np.sum(bool_arr) * (t[1] - t[0]), get_idx_in_array(1, bool_arr)


def find_idxs_of_n_periods(
    tval, tarr, sep, num_periods=1, max_iter=100, strict_mode=False
):
    """
    Find the indices of a time series array corresponding to a given number of
    periods about a desired time. Note the periods are taken to go from
    pericentre to pericentre. Only odd-numbered num_periods values are
    implemented for symmetry reasons, thus an even value of num_periods is the
    same as calling the function with num_periods+1.
    The method can also be used for any approximately monotonic series `tarr`,
    such as for example semimajor axis, provided the interval between data
    points is reasonably short.

    Parameters
    ----------
    tval : float
        time value around which the number of periods will be determined
    tarr : array-like
        time array to search for tval within, must be of same units
    sep : array-like
        radial separation of BH binary as a time series
    num_periods : int, optional
        number of periods about tval to search for, by default 1
    max_iter : int, optional
        maximum number of allowed iterations in period search, be default 100
    strict_mode : bool, optional
        raise an error if insufficent number of periods are found, by default
        False

    Returns
    -------
    idx : int
        index of tval in tarr
    end_idxs : list
        start and end indices of the orbital periods centred about the period
        within which tval is
    """
    num_periods = int(num_periods)
    if num_periods % 2 == 0:
        _logger.warning(
            f"Only odd values of <num_periods> implemented, we will search for {num_periods+1} periods."
        )
    end_idxs = [0, 0]
    # find the index of the time we want in the time series
    idx = get_idx_in_array(tval, tarr)
    # convert time series so pericentre passages have a value of 2 (apocentre
    # have a value of -2)
    y = np.diff(np.sign(np.diff(sep)))
    found_peaks = False
    multiplier = 1
    max_idx = len(y) - 1
    # gradually increase search bracket for efficiency
    iter_n = 0
    while not found_peaks:
        idxs = np.r_[
            max(0, idx - 10 * multiplier) : min(max_idx, idx + 10 * multiplier)
        ]
        peaks = np.where(y[idxs] == 2)[0]
        _logger.debug(f"Number of peaks: {len(peaks)}")
        if len(peaks) > 2 * num_periods or iter_n == max_iter:
            if iter_n == max_iter:
                _logger.error(
                    f"Maximum number of iterations ({max_iter}) reached, and only {int(len(peaks)/2)}/{num_periods} have been found!"
                )
                try:
                    assert not strict_mode
                except AssertionError:
                    _logger.exception(
                        "Maximum iterations reached in determining orbital periods!",
                        exc_info=True,
                    )
                    raise
            # have the number of orbits we want, return indices
            found_peaks = True
            peaks_rel = idxs[0] + peaks - idx
            # orbits are not of all same period, as orbit is shrinking
            # sometimes there are not num_orbits//2 orbits before the desired index, thus the first entry to end_idxs could be negative. Protect against this by ensuring the first index is always >=0, and truncating the number of periods used
            _idx0 = (
                np.where(peaks_rel < 0, peaks_rel, -np.inf).argmax() - num_periods // 2
            )
            if _idx0 < 0:
                _idx1 = -_idx0
                _idx0 = 0
                try:
                    assert not strict_mode
                    _logger.warning(
                        f"Not enough complete orbits before desired time! Number of orbits used will be truncated to {_idx1}"
                    )
                except AssertionError:
                    _logger.exception(
                        "Not enough complete orbits before desired time!",
                        exc_info=True,
                    )
                    raise
            else:
                _idx1 = min(
                    np.where(peaks_rel >= 0, peaks_rel, np.inf).argmin()
                    + num_periods // 2,
                    len(peaks_rel) - 1,
                )
            end_idxs[0] = peaks_rel[_idx0] + idx
            end_idxs[1] = peaks_rel[_idx1] + idx
            try:
                assert end_idxs[0] < end_idxs[1]
            except AssertionError:
                _logger.exception(
                    f"Period start index is greater than or equal to the period end index: {end_idxs}. An error has occurred in the calculation! Search mutlitplier was {multiplier}, central index was {idx}, and {len(peaks)} peaks have been identified.",
                    exc_info=True,
                )
                raise
        else:
            # expand search bracket
            multiplier *= 2
            iter_n += 1
    return idx, end_idxs


def impact_parameter(bh1, bh2):
    """
    Determine the impact parameter as a function of time for two BHs

    Parameters
    ----------
    bh1 : ketjugw.Particle
        bh 1
    bh2 : ketjugw.Particle
        bh 2

    Returns
    -------
    b : array-like
        impact parameter
    theta : array-like
        angle between position vector and impact parameter vector
    """
    x = bh1.x - bh2.x
    v = bh1.v - bh2.v
    # v_hat = v / radial_separation(v)[:,np.newaxis]
    # b = x - v_hat * np.sum(x*v_hat, axis=-1)[:,np.newaxis]
    b = project_orthogonal(x, v)
    theta = angle_between_vectors(x, b)
    return b, theta


def move_to_centre_of_mass(bh1, bh2):
    """
    Determine centre of mass of two BHs. This implementation is taken from the
    ketjugw package.

    Parameters
    ----------
    bh1 : ketjugw.Particle
        BH 1
    bh2 : ketjugw.Particle
        BH 2

    Returns
    -------
    bh1 : ketjugw.Particle
        BH 1 in CoM frame
    bh2 : ketjugw.Particle
        BH 2 in CoM frame
    """
    M = bh1.m + bh2.m
    x_CM = (bh1.m[:, np.newaxis] * bh1.x + bh2.m[:, np.newaxis] * bh2.x) / M[
        :, np.newaxis
    ]
    v_CM = (bh1.m[:, np.newaxis] * bh1.v + bh2.m[:, np.newaxis] * bh2.v) / M[
        :, np.newaxis
    ]
    # shallow copies with new arrays, so the inputs are not modified
    bh1, bh2 = copy.copy(bh1), copy.copy(bh2)
    bh1.x = bh1.x - x_CM
    bh1.v = bh1.v - v_CM
    bh2.x = bh2.x - x_CM
    bh2.v = bh2.v - v_CM
    return bh1, bh2


def deflection_angle(bh1, bh2, peri_idx=None):
    """
    Determine the deflection angle due to scattering during a two-body encounter

    Parameters
    ----------
    bh1 : ketjugw.Particle
        bh 1
    bh2 : ketjugw.Particle
        bh 2
    peri_idx : int, optional
        indices of pericentre, by default None (calculates new)

    Returns
    -------
    array-like
        deflection angle (in radians)
    """
    M = bh1.m + bh2.m
    L = radial_separation(ketjugw.orbital_angular_momentum(bh1, bh2))
    E = ketjugw.orbital_energy(bh1, bh2)
    if peri_idx is None:
        _logger.warning(
            "Determining pericentre times using default inputs to `find_pericentre_time()`"
        )
        _, peri_idx = find_pericentre_time(bh1, bh2)
    return 2 * np.arctan(M[peri_idx] / (L[peri_idx] * np.sqrt(2 * E[peri_idx])))


def first_major_deflection_angle(angles, threshold=np.pi / 6):
    """
    Determine the value of the first major deflection

    Parameters
    ----------
    angles : array-like
        deflection angles at pericentre
    threshold : float, optional
        minimum angle for a 'major' deflection, by default np.pi/6

    Returns
    -------
    : float
        first major deflection angle
    idx : int
        which deflection angle is the first major angle
    """
    if np.any(angles > threshold):
        idx = np.argmax(angles > threshold)
        return angles[idx], idx
    else:
        _logger.warning(
            f"No deflection angles were greater than the threshold value of {threshold:.3f}! Largest is {np.max(angles):.3f}"
        )
        return np.nan, None
