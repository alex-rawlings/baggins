import argparse
import os.path
import numpy as np
import scipy.stats
import matplotlib.pyplot as plt
import json
import baggins as bgs


# set up the command line options
parser = argparse.ArgumentParser(
    description="Visually compare galaxy ICs", allow_abbrev=False
)
parser.add_argument(type=str, help="path to comparison parameter file", dest="path")
args = parser.parse_args()

SL = bgs.setup_logger("script_log", console_level="INFO")
marker_kwargs = {"zorder": 10, "edgecolor": "k", "linewidth": 0.5}

# read in literature data
# BH - Bulge relation
bh_data = bgs.literature.LiteratureTables.load_sahu_2020_data()

# BH - sigma relation
BHsigmaData = bgs.literature.LiteratureTables.load_vdBosch_2016_data()

# inner DM data
fDMData = bgs.literature.LiteratureTables.load_jin_2020_data()


cols = bgs.plotting.mplColours()
alpha = 0.4
legend_font_size = "x-small"
markersz = 1
linewd = 1
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7, 3))

ax1.set_xlim(8.7, 12.5)
ax1.set_ylim(7.2, 11)
ax1.set_xlabel(r"log(M$_\mathrm{bulge}$/M$_\odot$)")
ax1.set_ylabel(r"log(M$_\bullet$/M$_\odot$)")
bh_data.scatter(
    "log_M*_sph",
    "log_Mbh",
    xerr="log_M*_sph_ERR",
    yerr="log_Mbh_ERR",
    ax=ax1,
    mask=bh_data.table.loc[:, "Cored"],
    label="Cored",
)
bh_data.scatter(
    "log_M*_sph",
    "log_Mbh",
    xerr="log_M*_sph_ERR",
    yerr="log_Mbh_ERR",
    ax=ax1,
    mask=~bh_data.table.loc[:, "Cored"],
    scatter_kwargs={"marker": "s"},
    label=r"S$\acute\mathrm{e}$rsic",
)

logmstar_seq = np.linspace(8, 12, 500)
ax1.plot(logmstar_seq, bgs.literature.Sahu19(logmstar_seq), c="k", alpha=0.4)
# ax1.set_title("Bulge - BH Mass", fontsize="small")

BHsigmaData.scatter(
    "log_sigma",
    "log_BHMass",
    xerr="e_logsigma",
    yerr=("e_logBHMass", "E_logBHMass"),
    ax=ax2,
)
# ax2.legend(fontsize=legend_font_size, loc="upper left")
ylims = list(ax2.get_ylim())
ylims[0] = 8
ax2.set_ylim(ylims)
xlims = list(ax2.get_xlim())
xlims[0] = 2
ax2.set_xlim(xlims)
ax2.set_xlabel(r"log($\sigma_*$/ km/s)")
ax2.set_ylabel(r"log(M$_\bullet$/M$_\odot$)")
# ax2.set_title("BH Mass - Stellar Dispersion", fontsize="small")

binned_fdm = scipy.stats.binned_statistic(
    fDMData.table.loc[:, "log_M*"],
    values=fDMData.table.loc[:, "f_DM"],
    bins=5,
    statistic="median",
)
fDMData.scatter("log_M*", "f_DM", ax=ax3)
fdm_radii = bgs.mathematics.get_histogram_bin_centres(binned_fdm[1])
ax3.plot(fdm_radii, binned_fdm[0], "-x", c="k", label="Median")
ax3.set_xlabel(r"log(M$_*$/M$_\odot$)")
ax3.set_ylabel(r"f$_\mathrm{DM}(r<1\,$R$_\mathrm{e})$")
# ax3.set_title("Inner DM Fraction", fontsize="small")
ax3.legend(fontsize="x-small", loc="upper left")

with open(args.path, "r") as f:
    gal_dict = json.load(f)

for lab, gal_params in gal_dict["galaxies"].items():
    SL.info(f"Reading from {gal_params}")
    galaxy = bgs.initialise.GalaxyIC(parameter_file=gal_params)
    ax1.scatter(
        galaxy.stars.log_total_mass,
        galaxy.bh.log_mass,
        marker=("o" if galaxy.parameters.stellarCored else "s"),
        label=lab,
        **marker_kwargs,
    )
    ax2.scatter(
        np.log10(galaxy.parameters.LOS_vel_dispersion),
        galaxy.bh.log_mass,
        **marker_kwargs,
    )
    ax3.scatter(
        galaxy.stars.log_total_mass,
        galaxy.parameters.inner_DM_fraction,
        **marker_kwargs,
    )
ax1.legend(fontsize="x-small", loc="upper left")
bgs.plotting.savefig(os.path.join(bgs.FIGDIR, "compic.png"), fig=fig)
plt.show()
