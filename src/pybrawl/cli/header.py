"""The banner the commands print, in the style of BraWl's: version, logo, authors, the
BraWl authors it is based on and the start time, then the finish and execution times; and
the rule that opens each stage.

start    print the banner and the start time; returns the clock reading for `finish`
finish   print the finish time and the time taken since `start`
section  print a stage title centred in a rule of dashes
shown    a path as printed, relative to the current folder when inside it
"""

import time
from datetime import datetime
from pathlib import Path

import pybrawl

WIDTH = 72

LOGO = r"""
                   ____            _       ____
    ____  __  __  / __ )_________ | |     / / /
   / __ \/ / / / / __  / ___/ __ `/ | /| / / /
  / /_/ / /_/ / / /_/ / /  / /_/ /| |/ |/ / /
 / .___/\__, / /_____/_/   \__,_/ |__/|__/_/
/_/    /____/
"""

AUTHORS = ("Hubert J. Naguszewski",)
# pyBraWl is based on BraWl (https://github.com/ChrisWoodgate/BraWl), whose banner the logo's
# lettering and this layout come from.
BRAWL_AUTHORS = ("Hubert J. Naguszewski", "Livia B. Partay", "Christopher D. Woodgate")

# Width of a section title's rule, title included.
SECTION_WIDTH = 40


def _rule(char):
    """Print a full-width line of `char`."""
    print(char * WIDTH)


def _names(label, names):
    """Print `names` one per line, comma-separated, the first after `label`."""
    for i, name in enumerate(names):
        end = "," if i < len(names) - 1 else ""
        print(f"{label if i == 0 else '':>20} {name}{end}")


def _now():
    """Return the time and date now as text, e.g. "14:03:59 on 10.12.2026"."""
    return datetime.now().strftime("%H:%M:%S on %d.%m.%Y")


def start(program):
    """Print the banner for the command `program` and the start time.

    Parameters
    ----------
    program : str
        Name of the command, shown in the banner's title line.

    Returns
    -------
    float
        Reading of `time.perf_counter`, s, to pass to `finish`.
    """
    print()
    _rule("=")
    print(f"pyBraWl version {pybrawl.__version__}: {program}".center(WIDTH).rstrip())
    _rule("-")
    logo = LOGO.strip("\n").splitlines()
    indent = (WIDTH - max(len(line) for line in logo)) // 2
    for line in logo:
        print(" " * indent + line)
    print()
    _rule("-")
    _names("Authors:", AUTHORS)
    _rule("-")
    _names("Based on BraWl by:", BRAWL_AUTHORS)
    _rule("-")
    print(f"This run started at {_now()}".center(WIDTH).rstrip())
    _rule("=")
    print()
    return time.perf_counter()


def finish(started):
    """Print the finish time and the wall-clock time since `started`.

    Parameters
    ----------
    started : float
        Clock reading returned by `start`, s.
    """
    print()
    _rule("=")
    print(f"This run finished at {_now()}".center(WIDTH).rstrip())
    _rule("-")
    print(f"Execution time {time.perf_counter() - started:.1f} seconds".center(WIDTH).rstrip())
    _rule("=")
    print()


def section(title):
    """Print `title` centred in a rule of dashes `SECTION_WIDTH` long, to open a stage.

    Parameters
    ----------
    title : str
        Name of the stage.
    """
    print("\n")
    print(f" {title} ".center(SECTION_WIDTH, "-"))


def shown(path):
    """Return `path` as printed: relative to the current folder if inside it, else absolute.

    Parameters
    ----------
    path : path-like
        The path to print.

    Returns
    -------
    str
        The path to print.
    """
    path, here = Path(path).resolve(), Path.cwd().resolve()
    if here != Path(here.anchor) and path.is_relative_to(here):
        return str(path.relative_to(here))
    return str(path)
