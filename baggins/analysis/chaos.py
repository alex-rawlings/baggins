from tqdm import tqdm
import numpy as np
import pygad
from baggins.env_config import _cmlogger

__all__ = ["lyapunov_estimator"]

_logger = _cmlogger.getChild(__name__)


def lyapunov_estimator(snaplist1, snaplist2):
    """
    Estimate the Lyapunov timescale for chaotic divergence between two series of snapshots. All particles in the snapshots are used, provided a particle with a given ID exists in both series.

    Parameters
    ----------
    snaplist1 : list
        series of snapshots
    snaplist2 : list
        series of snapshots

    Returns
    -------
    : float
        Lyapunov exponent
    t : list
        times of snapshots
    distances : list
        distance metric for each time
    """
    Nsnap = min(len(snaplist1), len(snaplist2))

    def _move_to_centre(s):
        x = pygad.analysis.center_of_mass(s)
        v = pygad.analysis.mass_weighted_mean(s, "vel")
        pygad.Translation(-x).apply(s)
        pygad.Boost(-v).apply(s)

    # single pass: accumulate the global variances and the squared phase-space
    # separations together (previously two passes, and the second pass did
    # not re-centre the snapshots)
    sum_r2 = sum_v2 = 0.0
    p_count = 0
    t = np.full(Nsnap, np.nan)
    dr2 = np.full(Nsnap, np.nan)
    dv2 = np.full(Nsnap, np.nan)
    for i, (f1, f2) in tqdm(
        enumerate(zip(snaplist1, snaplist2)), total=Nsnap, desc="Calculating divergence"
    ):
        snap1 = pygad.Snapshot(f1, physical=True)
        snap2 = pygad.Snapshot(f2, physical=True)
        _move_to_centre(snap1)
        _move_to_centre(snap2)
        try:
            assert np.abs(snap1.time - snap2.time) < 1e-6
        except AssertionError:
            _logger.exception(
                f"Snapshots {i} are at inconsistent times!", exc_info=True
            )
            raise
        t[i] = snap1.time
        # pair particles by ID: particle order can differ between runs, so an
        # IDMask (which keeps each snapshot's own order) is not enough
        _, i1, i2 = np.intersect1d(
            np.asarray(snap1["ID"]),
            np.asarray(snap2["ID"]),
            assume_unique=True,
            return_indices=True,
        )
        r1 = np.asarray(snap1["pos"])[i1]
        r2 = np.asarray(snap2["pos"])[i2]
        v1 = np.asarray(snap1["vel"])[i1]
        v2 = np.asarray(snap2["vel"])[i2]
        sum_r2 += np.sum(r1 * r1) + np.sum(r2 * r2)
        sum_v2 += np.sum(v1 * v1) + np.sum(v2 * v2)
        p_count += r1.size + r2.size
        dr2[i] = np.sum((r1 - r2) ** 2)
        dv2[i] = np.sum((v1 - v2) ** 2)
        snap1.delete_blocks()
        snap2.delete_blocks()
        del snap1, snap2
        pygad.gc_full_collect()

    var_r = sum_r2 / p_count
    var_v = sum_v2 / p_count
    distances = np.sqrt(dr2 / var_r + dv2 / var_v)

    # exponent is the slope of ln(d) against t (sum(ln d)/dt scaled with the
    # number of snapshots)
    good = np.isfinite(distances) & (distances > 0)
    if np.sum(good) < 2:
        return np.nan, t, distances
    slope, _ = np.polyfit(t[good], np.log(distances[good]), deg=1)
    return slope, t, distances
