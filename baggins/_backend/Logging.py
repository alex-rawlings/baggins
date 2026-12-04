import logging
from logging import handlers

__all__ = ["setup_logger"]


class _ANSIColourFormatter(logging.Formatter):
    """
    Helper class to colour terminal output.
    """

    def format(self, record: logging.LogRecord):
        no_style = "\033[0m"
        yellow = "\033[93m"
        red_light = "\033[91m"
        red = "\033[31m"
        bold = "\033[1m"
        start_style = {
            "DEBUG": no_style,
            "INFO": no_style,
            "WARNING": yellow,
            "ERROR": red,
            "CRITICAL": red_light + bold,
        }.get(record.levelname, no_style)
        end_style = no_style
        return f"{start_style}{super().format(record)}{end_style}"


class CustomLogger(logging.Logger):
    """
    Custom logger class to override some methods.
    """

    def __init__(self, name: str, level=0) -> None:
        super().__init__(name, level)

    def getChild(self, suffix: str) -> "CustomLogger":
        """
        Remove the leading baggins. part from a child name.

        Parameters
        ----------
        suffix : str
            suffix to append to logger name

        Returns
        -------
        CustomLogger
            child logger
        """
        suffix = suffix.replace("baggins.", "")
        suffix = suffix.replace("analysis_classes.", "")
        return super().getChild(suffix)

    def setLevel(self, level) -> None:
        """
        Ensures a valid level is provided.

        Parameters
        ----------
        level : str or int
            logging level

        Raises
        ------
        ValueError
            if invalid level given
        """
        if isinstance(level, str):
            level = level.upper()
            if level not in ["NOTSET", "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]:
                raise ValueError(f"Logging level <{level}> invalid!")
        super().setLevel(level)


def _forward_warnings_to_logger(log: CustomLogger):
    """
    Redirect the 'py.warnings' logger output into the provided CustomLogger.
    """
    warnings_logger = logging.getLogger("py.warnings")
    warnings_logger.handlers.clear()
    warnings_logger.setLevel("DEBUG")
    warnings_logger.propagate = False

    class _ForwardHandler(logging.Handler):
        def emit(self, record):
            # Forward warning messages to the main logger
            log.handle(record)

    warnings_logger.addHandler(_ForwardHandler())


def setup_logger(
    name,
    console_level="WARNING",
    logfile=None,
    file_level="WARNING",
    capture_warnings=True,
) -> CustomLogger:
    """
    Set up a logger instance.

    Parameters
    ----------
    name : str
        name of logger
    console_level : str, optional
        logging level for console printing, by default "WARNING"
    logfile : path-like, optional
        file to print logs to, by default None
    file_level : str, optional
        logging level for file printing, by default "WARNING"
    capture_warnings : bool, optional
        redirect all warnings to the logger, by default True

    Returns
    -------
    CustomLogger
        logger
    """
    logging.setLoggerClass(CustomLogger)
    log = logging.getLogger(name)

    # formatters
    cfmt = _ANSIColourFormatter(
        "%(asctime)s: %(name)s: %(levelname)s: %(message)s", "%H:%M:%S"
    )
    ffmt = logging.Formatter(
        "%(asctime)s: %(name)s: %(levelname)s: %(message)s", "%Y-%m-%d %H:%M:%S"
    )

    # base level (capture everything)
    log.setLevel("DEBUG")
    # avoid duplicate handlers if called more than once for the same name
    for h in list(log.handlers):
        log.removeHandler(h)

    # console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(cfmt)
    log.addHandler(console_handler)

    # optional file handler
    if logfile is not None:
        file_handler = handlers.TimedRotatingFileHandler(
            logfile, when="midnight", interval=1, backupCount=10
        )
        file_handler.setLevel(file_level)
        file_handler.setFormatter(ffmt)
        log.addHandler(file_handler)

    # capture warnings and forward them to this logger
    if capture_warnings:
        logging.captureWarnings(True)
        _forward_warnings_to_logger(log)

    # prevent duplicate messages
    log.propagate = False

    return log
