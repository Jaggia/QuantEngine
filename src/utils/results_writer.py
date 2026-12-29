from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

logger = logging.getLogger(__name__)


def unique_result_stem(
    out_dir: Path,
    stem: str,
    extensions: Sequence[str] = (".md",),
    *,
    allow_overwrite: bool = False,
) -> str:
    out_dir = Path(out_dir)
    exts = [ext if ext.startswith(".") else f".{ext}" for ext in extensions]

    def _paths(s: str) -> list[Path]:
        return [out_dir / f"{s}{ext}" for ext in exts]

    if allow_overwrite or not any(p.exists() for p in _paths(stem)):
        return stem

    n = 2
    while any(p.exists() for p in _paths(f"{stem}_run{n}")):
        n += 1
    new_stem = f"{stem}_run{n}"
    existing = sorted(str(p) for p in _paths(stem) if p.exists())
    logger.warning(
        "results collision: %s already exist for stem %r in %s -- writing stem %r instead "
        "(no silent overwrite)",
        existing,
        stem,
        out_dir,
        new_stem,
    )
    return new_stem


def write_result_text(path: Path, text: str) -> Path:
    """mkdir -p the parent of `path` and write `text` to it.

    A thin convenience wrapper -- it does not itself guard against overwrite. Callers
    pick a collision-free path first (typically via `unique_result_stem`) and pass the
    resolved path here.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path
