import logging
import subprocess

import pytest

logger = logging.getLogger(__name__)


def test_canonical_identities(api, protocol):
    ids = api("identity")
    assert ids.canonical_json({"z": 2, "a": 1}) == b'{"a":1,"z":2}'
    assert ids.protocol_fingerprint(protocol) == ids.protocol_fingerprint(
        dict(reversed(list(protocol.items())))
    )
    assert ids.protocol_fingerprint(protocol) != ids.protocol_fingerprint(
        dict(protocol, role="oos")
    )
    assert ids.candidate_id(
        {"threshold": 1, "label": "a"}, ["threshold"]
    ) == ids.candidate_id({"threshold": 1, "label": "b"}, ["threshold"])
    assert ids.run_id() != ids.run_id()
    assert ids.experiment_id() != ids.experiment_id()
    with pytest.raises(ValueError, match="threshold"):
        ids.candidate_id({}, ["threshold"])
    with pytest.raises(ValueError):
        ids.canonical_json({"val": float("nan")})


def test_git_identity_changes_for_relevant_files_only(api, tmp_path):
    ids = api("identity")

    def git(*args):
        subprocess.run(
            ["git", "-C", str(tmp_path), *args], check=True, capture_output=True
        )

    git("init")
    (tmp_path / "src").mkdir()
    tracked = tmp_path / "src/x.py"
    tracked.write_text("x = 1\n")
    git("add", "src/x.py")
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-m",
        "test",
    )
    clean = ids.get_git_state(tmp_path)
    (tmp_path / "note.txt").write_text("ignore")
    assert ids.get_git_state(tmp_path) == clean
    (tmp_path / "src/y.py").write_text("y = 2\n")
    untracked = ids.get_git_state(tmp_path)
    assert untracked.dirty
    assert untracked.untracked_manifest_sha256 != clean.untracked_manifest_sha256
    tracked.write_text("x = 2\n")
    assert ids.get_git_state(tmp_path).tracked_diff_sha256 != clean.tracked_diff_sha256


def test_git_state_reports_dirty_for_tracked_edit_and_untracked_source(api, tmp_path):
    ids = api("identity")

    def git(*args):
        subprocess.run(
            ["git", "-C", str(tmp_path), *args], check=True, capture_output=True
        )

    git("init")
    (tmp_path / "src").mkdir()
    (tmp_path / "src/x.py").write_text("x = 1\n")
    git("add", "src/x.py")
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-m",
        "test",
    )
    clean = ids.get_git_state(tmp_path)
    assert clean.dirty is False

    (tmp_path / "src/x.py").write_text("x = 2\n")
    edited = ids.get_git_state(tmp_path)
    assert edited.dirty is True
    assert edited.tracked_diff_sha256 != clean.tracked_diff_sha256
    assert edited.untracked_manifest_sha256 == clean.untracked_manifest_sha256
    git("checkout", "--", "src/x.py")
    assert ids.get_git_state(tmp_path) == clean

    (tmp_path / "src/y.py").write_text("y = 2\n")
    untracked = ids.get_git_state(tmp_path)
    assert untracked.dirty is True
    assert untracked.untracked_manifest_sha256 != clean.untracked_manifest_sha256
    assert untracked.tracked_diff_sha256 == clean.tracked_diff_sha256
    (tmp_path / "src/y.py").unlink()
    assert ids.get_git_state(tmp_path) == clean


def test_injected_git_callable_drives_dirty_flag(api, tmp_path):
    ids = api("identity")
    responses = {
        ("rev-parse", "HEAD"): b"0" * 40 + b"\n",
        ("diff", "--no-ext-diff", "--no-textconv", "--binary", "HEAD", "--"): b"",
        ("ls-files", "--others", "--exclude-standard", "-z"): b"",
    }

    def git(*args):
        return responses[args]

    assert ids.get_git_state(tmp_path, git=git).dirty is False
    responses[("diff", "--no-ext-diff", "--no-textconv", "--binary", "HEAD", "--")] = (
        b"diff --git a/x b/x\n"
    )
    assert ids.get_git_state(tmp_path, git=git).dirty is True
    responses[("diff", "--no-ext-diff", "--no-textconv", "--binary", "HEAD", "--")] = (
        b""
    )
    responses[("ls-files", "--others", "--exclude-standard", "-z")] = b"src/new.py\0"
    (tmp_path / "src").mkdir()
    (tmp_path / "src/new.py").write_text("new = 1\n")
    assert ids.get_git_state(tmp_path, git=git).dirty is True
