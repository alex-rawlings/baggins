import sys

__all__ = ["outermost_caller_filename"]


def outermost_caller_filename():
    """
    File name of the outermost stack frame (usually the running script).
    Equivalent to inspect.stack()[-1].filename, but does not read the source
    context of every frame.

    Returns
    -------
    : str
        file name
    """
    frame = sys._getframe()
    while frame.f_back is not None:
        frame = frame.f_back
    return frame.f_code.co_filename
