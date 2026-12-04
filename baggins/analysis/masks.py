import numpy as np
import pygad

__all__ = [
    "get_id_mask",
    "get_all_id_masks",
    "get_radial_mask",
    "get_all_radial_masks",
    "binding_energy_mask_generator",
    "get_cylindrical_mask",
]


def get_id_mask(snap, bhid, family="stars"):
    """
    Obtain a mask that allows filtering of particular particles. Particles are
    first filtered to the host galaxy depending on their particle ID number,
    where it is necessarily assumed that the particle ID ordering follows:
    galaxy 1 IDs --> galaxy 2 IDs
    To obtain a mask of all particles in a system, the routine can be run
    for each particle family, and the masks combined as e.g.:
    all_id_mask = star_id_mask | dm_id_mask | bh_id_mask
    #TODO should this be a separate method??

    Parameters
    ----------
    snap : pygad.Snapshot
        snapshot to mask
    bhid : int
        SMBH id number we want to find particles around
    family : str, optional
        particle type we want to mask, by default 'stars'

    Returns
    -------
    : pygad.snapshot.masks.IDMask
        object to mask future snapshots of the same simulation

    Raises
    ------
    RuntimeError
        ID ordering is not divided by galaxy
    RuntimeError
        only galaxy in the system
    """
    assert snap.phys_units_requested
    assert family in ["stars", "dm", "bh"]
    # get all the particles in the family -> less sorting to do
    subsnap = getattr(snap, family)
    subsnap_ids = np.sort(subsnap["ID"])
    # now need all particles that belong to the galaxy of the desired SMBH
    break_idx = np.where(np.diff(subsnap_ids) > 1)[0]
    if len(break_idx) > 1:
        raise RuntimeError(
            "Particles of one family expected to be organised in two continuous groups!"
        )
    elif len(break_idx) < 1:
        raise RuntimeError("There is only one galaxy in the system!")
    break_idx = break_idx[0] + 1
    if bhid == min(snap.bh["ID"]):
        ids = np.array(subsnap[subsnap["ID"] < subsnap_ids[break_idx]]["ID"])
    else:
        ids = np.array(subsnap[subsnap["ID"] >= subsnap_ids[break_idx]]["ID"])
    snap.delete_blocks()
    return pygad.IDMask(ids)


def get_all_id_masks(snap, family="stars"):
    """
    Return a dict of masks that mask the chosen particles by ID number to a
    specific galaxy, assuming each galaxy has a single SMBH in it.

    Parameters
    ----------
    snap : pygad.Snapshot
        snapshot to mask
    family : str, optional
        particle type we want to mask, by default 'stars'

    Returns
    -------
    masks: dict
    keys corresponding to the host galaxy SMBH particle ID, values to pygad.
    snapshot.masks.IDMask objects
    """
    masks = dict()
    for i, idx in enumerate(snap.bh["ID"]):
        if family == "all":
            _ids = []
            # "gas" is rejected by get_id_mask(), so it always raised before
            for fam in ["stars", "dm"]:
                try:
                    _ids.extend(get_id_mask(snap, idx, family=fam).IDs)
                except AttributeError:
                    # family not present in this snapshot
                    continue
            masks[idx] = pygad.IDMask(_ids)
        else:
            masks[idx] = get_id_mask(snap, idx, family=family)
    return masks


def get_radial_mask(radius, centre=None, id_mask=None):
    """
    Create a radial-based mask, can be either a ball or a shell. The default
    function arguments are designed for compatability with get_all_radial_masks.

    Parameters
    ----------
    radius : float, tuple
        radius to constrain the particles to - can be either a number to
        construct a ball mask, or a tuple of (inner_radius, outer_radius)
        to construct a shell mask
    centre : pygad.UnitArr, optional
        centre from which the radial measurements should be made, by default
        None
    id_mask : pygad.snapshot.masks.IDMask, optional
        ID mask to constrain particles to a given galaxy, by default None

    Returns
    -------
    mask : pygad.snapshot.masks.BallMask
        radial mask of particles

    Raises
    ------
    ValueError
        radius input is invalid
    """
    if centre is None:
        centre = pygad.UnitArr([0, 0, 0], "kpc")
    if isinstance(radius, pygad.UnitArr) and np.ndim(radius) == 0:
        # option 1a: a ball with a radius that already has units
        mask = pygad.BallMask(radius, centre)
    elif np.ndim(radius) == 0 and np.isreal(radius):
        # option 1b: in a ball (also accepts numpy scalars)
        mask = pygad.BallMask(pygad.UnitQty(float(radius), "kpc"), centre)
    elif isinstance(radius, (tuple, list)):
        # option 2: a shell
        assert radius[1] > radius[0] and len(radius) == 2
        outer_mask = pygad.BallMask(pygad.UnitQty(radius[1], "kpc"), centre)
        inner_mask = pygad.BallMask(pygad.UnitQty(radius[0], "kpc"), centre)
        mask = outer_mask & ~inner_mask
    else:
        raise ValueError(
            "Radius must be either a number (ball mask) or a tuple (shell mask)!"
        )
    if id_mask is not None:
        mask = mask & id_mask
    return mask


def get_all_radial_masks(snap, radius, centre=None, id_masks=None, family="stars"):
    """
    Return a dict of masks that mask the chosen particles by radial distance to
    the desired centre. Either a ball mask or a shell mask may be constructed.
    Additionally, the option to initially filter particles by ID to constrain
    the mask to those particles belonging to a given galaxy is possible.

    Parameters
    ----------
    snap : pygad.Snapshot
        snapshot to mask
    radius : float, tuple
        radius to constrain the particles to - can be either a number to
        construct a ball mask, or a tuple of (inner_radius, outer_radius)
        to construct a shell mask
    centre : pygad.UnitArr, optional
        centre from which the radial measurements should be made, by default
        None
    id_mask : dict, optional
        ID masks to constrain particles to a given galaxy, by default None
    family : str, optional
        particle type to construct the mask for, by default None (all particle
        used)

    Returns
    -------
    masks : dict
        pygad mask objects, with keys corresponding to the host galaxy SMBH
        particle ID number

    Raises
    ------
    ValueError
        centre method is invalid
    """
    assert snap._phys_units_requested
    assert isinstance(family, str) and family in ["stars", "dm", "bh"]
    # restrict snap to a particle type so we're dealing with smaller objects
    subsnap = getattr(snap, family)
    if centre is None:
        # default: set centre to origin
        centre = dict()
        for idx in snap.bh["ID"]:
            centre[idx] = pygad.UnitArr([0, 0, 0], "kpc")
    elif isinstance(centre, dict):
        # radial position defined from CoM dict, where keys are the BH ID
        for k in centre.keys():
            assert k in snap.bh["ID"]
    elif isinstance(centre, str) and centre == "bh":
        # radial position defined from the BH
        centre = dict()
        for idx in snap.bh["ID"]:
            centre[idx] = snap.bh["pos"][snap.bh["ID"] == idx, :][0]
    else:
        raise ValueError('parameter <centre> must be one of None, dict, or "bh"!')
    if id_masks is None:
        # select all particles of the subsnap
        id_masks = dict()
        for idx in snap.bh["ID"]:
            id_masks[idx] = pygad.IDMask(subsnap["ID"])
    masks = dict()
    for i, idx in enumerate(centre.keys()):
        # subsnap was passed positionally as `radius` before (TypeError)
        masks[idx] = get_radial_mask(radius, centre=centre[idx], id_mask=id_masks[idx])
    snap.delete_blocks()
    return masks


def binding_energy_mask_generator(snap, energy=None, id_mask=None, family=None):
    """
    Mask particles into bins of binding energy. Assumes that we are in centre of mass coordinates (including velocity): no centring is done.

    Parameters
    ----------
    snap : pygad.Snapshot
        snapshot to mask
    energy : array-like, list of tuples, optional
        energy bins to mask particles into -  can either be a regular array, in
        which a "ball" mask is created, or a list of tuples, in which a "shell"
        mask is created. By default (None) creates a "shell" type mask from the
        5% to 95% quantile of binding energy in 20 bins evenly spaced in
        logscale
    id_mask : pygad.snapshot.masks.IDMask, optional
        ID mask to constrain particles to a given galaxy, by default None
    family : str, optional
        particle type we want to mask, by default None (all)

    Yields
    ------
    mask : pygad.snapshots.mask.IDMask
        mask for that energy interval
    energy : array-like, list of tuples
        energy sequence
    : str
        energy units

    Raises
    ------
    ValueError
        invalid energy input
    """
    assert snap.phys_units_requested
    if family is not None:
        assert family in ["stars", "dm", "bh"]
        snap = getattr(snap, family)
    # determine binding energy of each particle (factor 1/2 in the kinetic
    # term was missing; consistent with analyse_snap.binding_energy())
    binding_energy = (
        -snap["mass"] * snap["pot"]
        - 0.5 * snap["mass"] * pygad.utils.geo.dist(snap["vel"]) ** 2
    )
    # set up default energy binning
    if energy is None:
        lowerq = np.nanquantile(binding_energy, 0.05)
        upperq = np.nanquantile(binding_energy, 0.95)
        temp_e = np.geomspace(lowerq, upperq, 21)
        energy = list(zip(temp_e[:-1], temp_e[1:]))
    # now determine if we use a ball or a shell
    if np.ndim(energy[0]) == 0:
        # option 1: ball
        for e in energy:
            bool_mask = binding_energy < e
            mask = pygad.IDMask(snap["ID"][bool_mask])
            if id_mask is not None:
                mask = mask & id_mask
            yield (mask, energy, str(binding_energy.units).strip("[]"))
    elif np.ndim(energy[0]) == 1:
        # option 2: shell
        for e1e2 in energy:
            assert (
                e1e2[0] < e1e2[1]
            ), f"Lower energy bound ({e1e2[0]:.3e}) must be less than upper energy bound{e1e2[1]:.3e}!"
            bool_mask = np.logical_and(
                binding_energy >= e1e2[0], binding_energy < e1e2[1]
            )
            mask = pygad.IDMask(snap["ID"][bool_mask])
            if id_mask is not None:
                mask = mask & id_mask
            yield (mask, energy, str(binding_energy.units).strip("[]"))
    else:
        raise ValueError(
            "energy must either be an array, or a list of tuple-like objects"
        )


def get_cylindrical_mask(R, proj=2, length=None, centre=None):
    """
    A cylindrical mask along an axis.

    Parameters
    ----------
    R : float
        cylinder radius
    proj : int, optional
        axis along which the long side of the cylinder is, by default 2
    length : float, optional
        half-height of cylinder (measured from the centre along `proj`), by
        default None (infinite)
    centre : array-like, optional
        centre of mask, by default None

    Returns
    -------
    mask : pygad.snapshot.ExprMask
        mask that can be parsed to snapshots
    """
    xy = list(set({0, 1, 2}).difference({proj}))
    zc = 0.0
    if centre is None:
        centre = [0.0, 0.0]
    else:
        # plain floats, so the expression string has no units/brackets
        centre = np.asarray(centre, dtype=float).ravel()
        if len(centre) == 3:
            zc = centre[proj]
            centre = centre[xy]
        else:
            assert len(centre) == 2
    if isinstance(R, pygad.UnitArr):
        # positions of physical snapshots are in kpc
        R = pygad.UnitScalar(float(R), units=R.units).in_units_of("kpc")
    R = float(R)
    mask = pygad.ExprMask(
        f"sqrt((pos[:,{xy[0]}]-{centre[0]})**2 + (pos[:,{xy[1]}]-{centre[1]})**2)<{R}"
    )
    if length is not None:
        mask = mask & pygad.ExprMask(f"abs(pos[:,{proj}]-{zc})<{float(length)}")
    return mask
