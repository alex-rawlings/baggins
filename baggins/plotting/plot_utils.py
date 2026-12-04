from datetime import datetime
from matplotlib import rc_file, rcdefaults, rcParams, use
from matplotlib.pyplot import gcf, subplots, close
from PIL import Image
import os
from baggins._backend.States import PublishingState
from baggins._backend.Introspection import outermost_caller_filename
from baggins.env_config import _cmlogger, git_hash, username, date_format, fig_ext

__all__ = [
    "savefig",
    "get_meta",
    "set_publishing_style",
    "get_figure_size",
    "make_wide_figure",
    "check_backend",
]

_logger = _cmlogger.getChild(__name__)

# state information
_PS = PublishingState()


def savefig(fname, fig=None, save_kwargs=None, force_ext=False):
    """
    Wrapper arounf pyplot's savefig() that adds some more useful meta data

    Parameters
    ----------
    fname : str or path-like
        file name to save the figure as
    fig : matplotlib.Figure, optional
        figure object to save, by default None (gets current figure)
    save_kwargs : dict, optional
        optional kwargs to pass to pyplot.savefig(), by default None
    force_ext : bool
        override config file figure extension, by default False
    """
    if fig is None:
        fig = gcf()
    if save_kwargs is None:
        save_kwargs = {}
    if _PS.is_set():
        _fig_ext = "pdf"
    else:
        _fig_ext = fig_ext
    # outermost caller on the stack (inspect.stack() was slow)
    creator = outermost_caller_filename()
    now = datetime.now()
    if _fig_ext == "png":
        now = now.strftime(date_format)
    meta_data = dict(
        Author=username, Creator=creator, CreationDate=now, Keywords=git_hash
    )
    os.makedirs(os.path.abspath(os.path.dirname(fname)), exist_ok=True)
    # save to the correct format
    if force_ext:
        fig.savefig(fname, metadata=meta_data, **save_kwargs)
        figname = fname
    else:
        fname_name, fname_ext = os.path.splitext(fname)
        # protect against cases where no extension is specified, and the
        # file name has a "." in it
        _fname = fname_name if fname_ext in (".png", ".pdf") else fname
        figname = f"{_fname}.{_fig_ext}"
        fig.savefig(figname, metadata=meta_data, **save_kwargs)
    _logger.info(f"Saved image: {figname}")


def get_meta(fname):
    """
    Return the meta data of an image

    Parameters
    ----------
    fname : str, path-like
        image to print meta data for
    """
    try:
        ext = os.path.splitext(fname)[1]
        assert ext == ".png"
    except AssertionError:
        _logger.exception(
            f"`get_meta()` only available for .png files, not type {ext}", exc_info=True
        )
        raise
    with Image.open(fname) as img:
        for k, v in img.text.items():
            print(f"{k}: {v}")


def set_publishing_style():
    """
    Set a custom matplolibrc file that is designed specifically for
    publishing-style plots. Mainly changes figure size and axis label size.
    """
    _PS.turn_on()
    rcdefaults()
    rc_file(
        os.path.join(
            os.path.dirname(os.path.realpath(__file__)), "matplotlibrc_publish"
        )
    )
    _logger.info("Publishing Matplotlib style set")


def get_figure_size(publishing=False, full=False, multiplier=[1, 1]):
    """
    Determine the figure size appropriate for publishing mode or normal mode

    Parameters
    ----------
    publishing : bool, optional
        set publishing style, by default False
    full : bool, optional
        double the width of the figure in addition to the height, by default
        False
    multiplier : list-like, optional
        scale figure axes, by default [1,1]

    Returns
    -------
    figsize : tuple or None
        figure dimensions
    """
    figsize = None
    if publishing:
        set_publishing_style()
    figsize = tuple(rcParams["figure.figsize"][i] * multiplier[i] for i in range(2))
    if full:
        m = max(figsize)
        if publishing:
            m *= 2
        figsize = (m, m)
    return figsize


def make_wide_figure(fig, multiplier=2):
    """
    Make a figure wider by multiplying the width by a given multiplier

    Parameters
    ----------
    fig : matplotlib.Figure
        figure to make wider
    multiplier : float, optional
        factor to multiply width by, by default 2
    """
    fig.set_figwidth(fig.get_figwidth() * multiplier)


def check_backend(fallback="Agg"):
    """
    Ensure that the pyplot backend is working, and switch to a default if not

    Parameters
    ----------
    fallback : str, optional
        default backend to use, by default "Agg"
    """
    try:
        fig, ax = subplots()
        close(fig)
    except:  # noqa
        _logger.error(f"Backend failed, switching to '{fallback}'")
        use(fallback)
