from baggins.analysis.data_classes.HDF5Base import HDF5Base
from baggins.env_config import _cmlogger
from baggins.mathematics import radial_separation

__all__ = ["BrownianData"]

_logger = _cmlogger.getChild(__name__)


class BrownianData(HDF5Base):
    def __init__(self) -> None:
        """
        A class that defines the fields which constitute the variables of
        interest for Brownian motion. These properties are accessible to all
        child classes, and also correspond to the fields which are loadable
        from a hdf5 file.
        """
        super().__init__()
        self._data_loaded = False

    # define properties
    @property
    def number_snaps(self):
        return self._number_snaps

    @property
    def bh1(self):
        return self._bh1

    @bh1.setter
    def bh1(self, v):
        self._bh_set_validator(v)
        self._bh1 = v

    @property
    def bh2(self):
        return self._bh2

    @bh2.setter
    def bh2(self, v):
        self._bh_set_validator(v)
        self._bh2 = v

    @property
    def radial_separation(self):
        return self._radial_separation

    @radial_separation.setter
    def radial_separation(self, v):
        self._radial_separation = v

    @property
    def snap_times(self):
        return self._snap_times

    @snap_times.setter
    def snap_times(self, v):
        self._snap_times = v

    # helper methods
    def _bh_set_validator(self, v):
        try:
            assert isinstance(v, dict)
        except AssertionError:
            _logger.exception("BH Data must be of type 'dict'", exc_info=True)
            raise
        try:
            for k in ("id", "xoffset", "voffset"):
                assert k in v
        except AssertionError:
            _logger.exception(f"BH Data must have key {k}", exc_info=True)
            raise

    def _offset_mag_helper(self, k):
        try:
            assert self._data_loaded
        except AssertionError:
            _logger.exception(
                "Data must be loaded before operations are performed on it!",
                exc_info=True,
            )
            raise
        return radial_separation(self.bh1[k]), radial_separation(self.bh2[k])

    # public methods
    def compute_pos_offset_magnitude(self):
        """
        Determine position offset from stellar CoM of BHs.

        Returns
        -------
        : tuple
            positional offset of BHs
        """
        return self._offset_mag_helper("xoffset")

    def compute_vel_offset_magnitude(self):
        """
        Determine velocity offset from stellar CoM of BHs.

        Returns
        -------
        : tuple
            velocity offset of BHs
        """
        return self._offset_mag_helper("voffset")

    def plot_time_series(self):
        raise NotImplementedError

    def plot_projection(self):
        raise NotImplementedError

    def load_from_file(self, f):
        raise NotImplementedError

    def print(self):
        raise NotImplementedError
