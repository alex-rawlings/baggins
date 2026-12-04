"""Quickly check SMBH binary parameters for several KETJU runs."""

import argparse
import os.path
from datetime import datetime
from typing import NamedTuple, Optional

import numpy as np
import matplotlib.pyplot as plt
import dask
import baggins as bgs
import ketjugw

MYR = bgs.general.units.Myr
KPC = bgs.general.units.kpc


class LoadedBinary(NamedTuple):
    bh1: object
    bh2: object
    op: object


class LoadResult(NamedTuple):
    """Outcome of loading one ketju file in a worker process.

    Messages are returned rather than logged, as the script logger is not
    guaranteed to be configured inside worker processes.
    """

    data: Optional[LoadedBinary]
    merged: bool
    message: str = ""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Quickly check SMBH binary parameters for several runs",
        allow_abbrev=False,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(type=str, help="path to directory", dest="path", nargs="+")
    parser.add_argument(
        "--timef",
        type=float,
        help="mask to times less than this (Myr)",
        default=-1,
        dest="tf",
    )
    parser.add_argument(
        "--time0",
        type=float,
        help="mask to times greater than this (Myr)",
        default=0,
        dest="t0",
    )
    parser.add_argument(
        "-i",
        "--interp",
        action="store_true",
        dest="interp",
        help="interpolate BH data if needed",
    )
    parser.add_argument(
        "--no-save", action="store_false", dest="no_save", help="do not save figure"
    )
    parser.add_argument(
        "--publish", action="store_true", dest="publish", help="use publishing format"
    )
    parser.add_argument(
        "--orbits", action="store_true", dest="orbits", help="plot binary orbits"
    )
    parser.add_argument(
        "--logt", "-logt", action="store_true", dest="logt", help="log time axis"
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=20000,
        dest="max_points",
        help="approximate maximum number of samples kept per binary (<= 0: keep all)",
    )
    parser.add_argument(
        "-n",
        "--nproc",
        type=int,
        default=min(8, os.cpu_count() or 1),
        dest="nproc",
        help="number of worker processes for loading data (1: serial)",
    )
    parser.add_argument(
        "-v",
        "--verbosity",
        type=str,
        default="INFO",
        choices=bgs.VERBOSITY,
        dest="verbosity",
        help="set verbosity level",
    )
    return parser.parse_args()


def _thin_indices(t, max_points, logt=False, tail_frac=0.1):
    """
    Choose roughly `max_points` sample indices from the time series `t`.

    The final `tail_frac` of the point budget is kept at full resolution so
    that the late (possibly rapid, e.g. just before merger) evolution is not
    lost. The rest is spaced uniformly in time index, or logarithmically in
    time if `logt` is set (to match a log time axis).
    """
    n = len(t)
    if max_points <= 0 or n <= max_points:
        return np.arange(n)
    n_tail = max(1, int(max_points * tail_frac))
    n_body = max(2, max_points - n_tail)
    if logt and t[0] > 0:
        body = np.searchsorted(t, np.geomspace(t[0], t[-1], n_body))
    else:
        body = np.linspace(0, n - 1, n_body).astype(int)
    idx = np.union1d(np.clip(body, 0, n - 1), np.arange(n - n_tail, n))
    return idx


def _load_binary_data(kf, interp, t0, tf, max_points, logt) -> LoadResult:
    """Load one ketju file, thin it, and compute its orbital parameters."""
    try:
        bh1, bh2 = bgs.analysis.get_bound_binary(kf, interp=interp)
        merged = bgs.analysis.KetjuMergerInfo(kf).merged
    except (IndexError, AssertionError, KeyError) as e:
        return LoadResult(
            None, False, f"No usable binary in: {kf} ({e!r}) --> skipping..."
        )

    t_myr = bh1.t / MYR
    time_mask = t_myr >= t0
    if tf >= 0:
        time_mask &= t_myr <= tf
    in_window = np.flatnonzero(time_mask)
    if len(in_window) < 2:
        return LoadResult(
            None,
            merged,
            f"Fewer than 2 data points in time window for {kf} --> skipping...",
        )
    # apply the time window and thinning as a single selection, so that the
    # particle data are only copied once
    sel = in_window[_thin_indices(bh1.t[in_window], max_points, logt)]
    bh1 = bh1[sel]
    bh2 = bh2[sel]
    op = ketjugw.orbital_parameters(bh1, bh2)
    return LoadResult(LoadedBinary(bh1, bh2, op), merged)


def load_all(kfs, args, SL):
    """
    Load every ketju file in `kfs` in parallel.

    Worker processes are forked (not spawned), so they do not re-import
    baggins; this must be called before any figures are created.
    """
    tasks = [
        dask.delayed(_load_binary_data)(
            kf, args.interp, args.t0, args.tf, args.max_points, args.logt
        )
        for kf in kfs
    ]
    nproc = max(1, min(args.nproc, len(kfs)))
    SL.debug(f"Loading {len(kfs)} files with {nproc} process(es)")
    if nproc == 1:
        results = dask.compute(*tasks, scheduler="synchronous")
    else:
        with dask.config.set({"multiprocessing.context": "fork"}):
            results = dask.compute(*tasks, scheduler="processes", num_workers=nproc)
    for kf, res in zip(kfs, results):
        if res.message:
            SL.warning(res.message)
        if res.merged:
            SL.info(f"Merger in {kf}")
        if res.data is not None:
            SL.debug(f"Loaded {kf}: {len(res.data.bh1)} samples kept")
    return [res.data for res in results]


def _plot_orbit(ax2, bh1, bh2, color):
    """Plot relative position/velocity orbit for one binary."""
    pos = (bh1.x - bh2.x) / KPC
    vel = (bh1.v - bh2.v) / ketjugw.units.km_per_s
    for axidx, q in enumerate((pos, vel)):
        ax2[axidx, 0].plot(
            q[:, 0], q[:, 2], c=color, alpha=0.7, markevery=[-1], marker="o"
        )
        ax2[axidx, 1].plot(
            q[:, 0], q[:, 1], c=color, alpha=0.7, markevery=[-1], marker="o"
        )


def _run_label(kf, d):
    """Label for a single run: the first path component of kf below d."""
    parts = os.path.relpath(kf, d).split(os.sep)
    return parts[0] if len(parts) > 1 else os.path.basename(d)


def plot_directory(
    d, j, kfs, results, *, ax, ax2, args, cols, linestyles, num_dirs, labels
):
    """Plot the loaded binaries `results` of directory `d`. Returns count plotted."""
    line_count = 0
    for data, kf in zip(results, kfs):
        if data is None:
            continue

        ls = linestyles[(line_count // len(cols)) % len(linestyles)]
        if num_dirs == 1:
            color = cols[line_count % len(cols)]
            bgs.plotting.binary_param_plot(
                data.op,
                ax=ax,
                label=_run_label(kf, d),
                c=color,
                ls=ls,
            )
        else:
            color = cols[j % len(cols)]
            bgs.plotting.binary_param_plot(
                data.op,
                ax=ax,
                label=(labels[j] if line_count == 0 else ""),
                c=color,
                alpha=0.6,
                ls=ls,
            )

        if args.orbits:
            _plot_orbit(ax2, data.bh1, data.bh2, color)
        line_count += 1
    return line_count


def main():
    args = parse_args()
    SL = bgs.setup_logger("script", args.verbosity)

    if args.publish:
        bgs.plotting.set_publishing_style()
        legend_kwargs = {"ncol": 2, "fontsize": "x-small"}
        fig_kwargs = {"transparent": True}
    else:
        legend_kwargs = {}
        fig_kwargs = {}
    # long orbit paths otherwise overflow the Agg renderer
    plt.rcParams["agg.path.chunksize"] = 10000

    ketju_dirs = [os.path.abspath(p) for p in args.path]
    for d in ketju_dirs:
        if not os.path.exists(d):
            SL.error(f"Path {d} does not exist!")
            raise FileNotFoundError(f"Path {d} does not exist!")
    labels = None
    if len(args.path) > 1:
        SL.debug(f"Directories are: {ketju_dirs}")
        labels = bgs.general.get_unique_path_part(ketju_dirs)
        SL.debug(f"Labels are: {labels}")

    # load the files of all directories together, before any figures exist
    dir_kfs = [bgs.utils.get_ketjubhs_in_dir(d) for d in ketju_dirs]
    all_results = load_all([kf for kfs in dir_kfs for kf in kfs], args, SL)
    dir_results = []
    for kfs in dir_kfs:
        dir_results.append(all_results[: len(kfs)])
        all_results = all_results[len(kfs) :]

    fig2, ax2 = None, None
    if args.orbits:
        fig2, ax2 = plt.subplots(2, 2, sharex="row")
        for i, (s, u) in enumerate(zip(" v", ("kpc", "(km/s)"))):
            ax2[i, 0].set_xlabel(f"{s}x/{u}".lstrip())
            ax2[i, 0].set_ylabel(f"{s}z/{u}".lstrip())
            ax2[i, 1].set_xlabel(f"{s}x/{u}".lstrip())
            ax2[i, 1].set_ylabel(f"{s}y/{u}".lstrip())

    cols = bgs.plotting.mplColours()
    linestyles = bgs.plotting.mplLines()
    num_dirs = len(ketju_dirs)
    SL.debug(f"We will be plotting {num_dirs} different families...")

    ax = bgs.plotting.binary_param_plot(
        {"t": np.nan, "a_R": np.nan, "e_t": np.nan, "E": np.nan}, None
    )
    for axi in ax:
        axi.set_prop_cycle(None)

    total_sim_count = 0
    for j, (d, kfs, results) in enumerate(zip(ketju_dirs, dir_kfs, dir_results)):
        line_count = plot_directory(
            d,
            j,
            kfs,
            results,
            ax=ax,
            ax2=ax2,
            args=args,
            cols=cols,
            linestyles=linestyles,
            num_dirs=num_dirs,
            labels=labels,
        )
        total_sim_count += line_count
        if line_count == 0:
            SL.warning(f"No bound BHs present in {d}")

    if total_sim_count == 0:
        SL.error("No bound BHs found!")
        return
    fig = ax[0].get_figure()

    # one legend entry per run for a single directory, else one per directory
    n_legend_entries = total_sim_count if num_dirs == 1 else num_dirs
    legend_defaults = {
        "loc": "best",
        "ncol": max(1, n_legend_entries // 5),
        "columnspacing": 1,
    }
    ax[0].legend(**{**legend_defaults, **legend_kwargs})
    if args.logt:
        ax[0].set_xscale("log")
    if args.no_save:
        now = datetime.now().strftime("%Y%m%d_%H%M%S")
        bgs.plotting.savefig(
            os.path.join(bgs.FIGDIR, f"merger/compare_binaries_{now}.png"),
            fig=fig,
            save_kwargs=fig_kwargs,
        )
        if args.orbits:
            bgs.plotting.savefig(
                os.path.join(bgs.FIGDIR, f"merger/compare_binaries_{now}_orbit.png"),
                fig=fig2,
                save_kwargs=fig_kwargs,
            )
    plt.show()


if __name__ == "__main__":
    main()
