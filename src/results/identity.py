import hashlib
import json
import logging
import os
import subprocess
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
_SOURCE_DIRS = ("src/", "main_runner/", "config/")


def canonical_json(value) -> bytes:
    """Encode JSON deterministically and reject non-finite numbers."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")


def strict_json(data: bytes | str):
    """Read JSON without accepting non-finite values or duplicate keys."""

    def object_pairs(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate key in JSON object")
        return result

    def invalid(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    result = json.loads(data, parse_constant=invalid, object_pairs_hook=object_pairs)
    canonical_json(result)
    return result


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_id() -> str:
    return uuid4().hex


def experiment_id() -> str:
    return uuid4().hex


def protocol_fingerprint(protocol: Mapping) -> str:
    """Hash the execution context, excluding physical run and candidate identity."""
    return sha256(canonical_json(dict(protocol)))


def candidate_config(parameters: Mapping, fields: Iterable[str]) -> dict:
    """Extract declared fields from a flat mapping or a dotted nested config."""
    selected = {}
    for name in fields:
        if not isinstance(name, str) or not name or name in selected:
            raise ValueError(f"Invalid or duplicate candidate field: {name!r}")
        if name in parameters:
            selected[name] = parameters[name]
            continue
        value = parameters
        for key in name.split("."):
            if not isinstance(value, Mapping) or key not in value:
                raise ValueError(f"Missing candidate parameter: {name}")
            value = value[key]
        selected[name] = value
    return selected


def candidate_id(parameters: Mapping, fields: Iterable[str]) -> str:
    return sha256(canonical_json(candidate_config(parameters, fields)))


@dataclass(frozen=True)
class GitState:
    commit: str
    tracked_diff_sha256: str
    untracked_manifest_sha256: str
    dirty: bool


def get_git_state(
    repo_root: Path = REPO_ROOT, *, git: Callable[..., bytes] | None = None
) -> GitState:
    """Hash the tracked diff against HEAD and relevant untracked inputs.

    An injected git callable receives the Git arguments and returns stdout bytes.
    """
    root = Path(repo_root).resolve()

    def command(*args):
        return subprocess.check_output(["git", "-C", str(root), *args])

    read = git or command
    commit = read("rev-parse", "HEAD").decode("ascii").strip()
    diff = read("diff", "--no-ext-diff", "--no-textconv", "--binary", "HEAD", "--")
    untracked = read("ls-files", "--others", "--exclude-standard", "-z")
    manifest = {}
    for path in sorted(map(os.fsdecode, filter(None, untracked.split(b"\0")))):
        if not path.startswith(_SOURCE_DIRS) and path not in {
            "requirements.txt",
            "pyproject.toml",
        }:
            continue
        file = root / path
        if not file.resolve().is_relative_to(root):
            raise ValueError(f"Untracked source path escapes repository: {path}")
        if file.is_symlink():
            manifest[path] = {
                "target": os.readlink(file),
                "sha256": sha256(file.read_bytes()),
            }
        else:
            manifest[path] = {
                "sha256": sha256(file.read_bytes()),
                "mode": file.stat().st_mode & 0o777,
            }
    return GitState(
        commit, sha256(diff), sha256(canonical_json(manifest)), bool(diff or manifest)
    )
