"""Atomic file writes: write a sibling temp, then ``os.replace`` it into place.

A half-written file is worse than a missing one. The taxonomy pipeline learned this
the expensive way: ``raw/<episode>.json`` was written with ``Path.write_text``, so a
kill or an ENOSPC mid-write left a truncated record that (a) counted as "already
judged" and was never retried, (b) could not be parsed into a label row, and
(c) could not be removed by ``--retry-status`` because the status could not be read.
The run exited 1 forever. On this host the shared root filesystem filling up is a
recurring event, so that is not a hypothetical.

The idiom is the one already used by ``util/run_manifest.write`` -- sibling temp plus
``os.replace``, which is atomic on POSIX within a filesystem. Factored out here
because three taxonomy stages need it and ``util/_diag_common`` is not importable
from the judge stage (it pulls in ``plotting._data``).

Stdlib only, no repo imports: this module must be safe to import from anywhere.

Temp naming is load-bearing. The temp file is ``<name>.tmp`` -- an ADDED suffix, via
``with_name``, never ``with_suffix``, which would REPLACE the extension. Four call
sites glob ``*.json`` over the raw directory, and a temp file that still matched that
glob would be read back as if it were a record.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path


def temp_path_for(path: Path) -> Path:
    """The sibling temp path used for ``path``. Never matches the original glob."""
    return path.with_name(path.name + ".tmp")


def write_text_atomic(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` atomically, creating parents as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = temp_path_for(path)
    try:
        with open(tmp, "w") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        # Leave no rubble behind on ENOSPC, a kill, or anything else. The original
        # file -- if there was one -- is untouched, because os.replace never ran.
        tmp.unlink(missing_ok=True)
        raise


def write_json_atomic(path: Path, obj, **dump_kwargs) -> None:
    """``json.dump`` to ``path`` atomically. Defaults to indent=2 with a trailing newline."""
    dump_kwargs.setdefault("indent", 2)
    write_text_atomic(Path(path), json.dumps(obj, **dump_kwargs) + "\n")


@contextmanager
def open_atomic(path: Path):
    """Context manager yielding a writable handle that lands atomically on exit.

    For outputs built incrementally -- episodes.jsonl is 3,185 records and ~33 MB, and
    holding it in memory to hand to write_text_atomic would be silly. On any exception
    the temp file is removed and the previous contents of ``path`` survive intact.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = temp_path_for(path)
    fh = open(tmp, "w")
    try:
        yield fh
        fh.close()
        os.replace(tmp, path)
    except BaseException:
        fh.close()
        tmp.unlink(missing_ok=True)
        raise
