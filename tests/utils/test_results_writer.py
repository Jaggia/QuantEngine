from __future__ import annotations

import logging

from src.utils.results_writer import unique_result_stem, write_result_text


def test_no_collision_returns_stem_unchanged(tmp_path):
    assert (
        unique_result_stem(tmp_path, "dte3_is_2026-09-21", (".md", ".csv"))
        == "dte3_is_2026-09-21"
    )


def test_collision_on_primary_extension_appends_run2(tmp_path, caplog):
    (tmp_path / "dte3_is_2026-09-21.md").write_text("first run")
    with caplog.at_level(logging.WARNING):
        stem = unique_result_stem(tmp_path, "dte3_is_2026-09-21", (".md", ".csv"))
    assert stem == "dte3_is_2026-09-21_run2"
    assert "collision" in caplog.text
    assert "dte3_is_2026-09-21_run2" in caplog.text


def test_collision_checks_every_extension_not_just_the_first(tmp_path):
    (tmp_path / "dte3_is_2026-09-21.csv").write_text("first run rows")
    assert (
        unique_result_stem(tmp_path, "dte3_is_2026-09-21", (".md", ".csv"))
        == "dte3_is_2026-09-21_run2"
    )


def test_collision_walks_past_an_already_taken_run2(tmp_path):
    (tmp_path / "dte3_is_2026-09-21.md").write_text("run1")
    (tmp_path / "dte3_is_2026-09-21_run2.md").write_text("run2")
    assert (
        unique_result_stem(tmp_path, "dte3_is_2026-09-21", (".md",))
        == "dte3_is_2026-09-21_run3"
    )


def test_allow_overwrite_returns_stem_unchanged_even_on_collision(tmp_path):
    (tmp_path / "iv_surface_coverage_2026-09-18.md").write_text("full build")
    stem = unique_result_stem(
        tmp_path, "iv_surface_coverage_2026-09-18", (".md",), allow_overwrite=True
    )
    assert stem == "iv_surface_coverage_2026-09-18"


def test_default_extension_is_md(tmp_path):
    (tmp_path / "x.md").write_text("existing")
    assert unique_result_stem(tmp_path, "x") == "x_run2"


def test_suffixed_stem_sorts_after_plain_stem_for_glob_newest_readers(tmp_path):
    (tmp_path / "is_2026-09-21.md").write_text("run1")
    stem = unique_result_stem(tmp_path, "is_2026-09-21", (".md",))
    (tmp_path / f"{stem}.md").write_text("run2")
    newest = sorted(tmp_path.glob("is_*.md"))[-1]
    assert newest.name == "is_2026-09-21_run2.md"


def test_write_result_text_creates_parent_dirs(tmp_path):
    target = tmp_path / "nested" / "dir" / "report.md"
    out = write_result_text(target, "hello")
    assert out == target
    assert target.read_text() == "hello"


def test_write_result_text_overwrites_the_given_path_unconditionally(tmp_path):
    target = tmp_path / "report.md"
    target.write_text("old")
    write_result_text(target, "new")
    assert target.read_text() == "new"
