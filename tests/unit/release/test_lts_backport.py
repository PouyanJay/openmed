"""Exercise LTS backport provenance with real synthetic Git histories."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.release.check_lts_backport import (
    BackportCheckError,
    check_backports,
    main,
)

ROOT = Path(__file__).resolve().parents[3]


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def commit(root: Path, message: str) -> str:
    git(root, "commit", "--allow-empty", "-qm", message)
    return git(root, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str, str]:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "absent-config"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    git(tmp_path, "init", "-q", "-b", "master")
    git(tmp_path, "config", "user.name", "Synthetic maintainer")
    git(tmp_path, "config", "user.email", "maintainer@example.invalid")
    base = commit(tmp_path, "initial")
    git(tmp_path, "branch", "release/v6.2")
    (tmp_path / "fixture.txt").write_text("synthetic fix\n")
    git(tmp_path, "add", "fixture.txt")
    source = commit(tmp_path, "fix synthetic fixture")
    git(tmp_path, "update-ref", "refs/remotes/origin/master", source)
    git(tmp_path, "checkout", "-q", "-b", "backport", "release/v6.2")
    return tmp_path, base, source


def test_real_cherry_pick_from_master_passes(repo: tuple[Path, str, str]) -> None:
    root, base, source = repo
    git(root, "cherry-pick", "-x", "-s", source)
    assert check_backports(root, base=base, head="HEAD") == []
    assert git(root, "remote") == ""  # No network access needed.


def test_missing_trailer_fails_without_explicit_exception(
    repo: tuple[Path, str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    root, base, _source = repo
    head = commit(root, "maintenance-only fix")
    assert check_backports(root, base=base, head=head) == [
        (head, "missing_or_invalid_cherry_pick_trailer")
    ]
    assert main(["--repo", str(root), "--base", base, "--head", head]) == 1
    report = capsys.readouterr().out
    assert "missing_or_invalid_cherry_pick_trailer" in report
    assert "maintenance-only fix" not in report
    assert str(root) not in report
    assert check_backports(root, base=base, head=head, lts_only=True) == []


def test_trailer_naming_non_master_commit_fails(repo: tuple[Path, str, str]) -> None:
    root, base, _source = repo
    local = commit(root, "unmerged source")
    head = commit(root, f"attempted backport\n\n(cherry picked from commit {local})")
    assert (head, "source_commit_not_on_master") in check_backports(
        root, base=base, head=head
    )


def test_default_master_ref_is_upstream_not_local_master(
    repo: tuple[Path, str, str],
) -> None:
    root, base, source = repo
    git(root, "checkout", "-q", "master")
    unrelated = commit(root, "local master-only commit")
    assert git(root, "rev-parse", "refs/remotes/origin/master") == source
    git(root, "checkout", "-q", "backport")
    head = commit(root, f"fix\n\n(cherry picked from commit {unrelated})")
    assert check_backports(root, base=base, head=head) == [
        (head, "source_commit_not_on_master")
    ]


def test_unknown_source_commit_fails(repo: tuple[Path, str, str]) -> None:
    root, base, _source = repo
    head = commit(root, f"fix\n\n(cherry picked from commit {'0' * 40})")
    assert check_backports(root, base=base, head=head) == [
        (head, "source_commit_unavailable")
    ]


@pytest.mark.parametrize(
    "message",
    [
        "fix\n\n(cherry picked from commit {short})",
        "fix\n\n(cherry picked from commit {source})\n\nUnrelated prose",
        "fix\n\nThe note mentions (cherry picked from commit {source})",
        "fix\n(cherry picked from commit {source})",
        "fix\n\n(cherry picked from commit {source})\n(cherry picked from commit {source})",
    ],
)
def test_noncanonical_or_ambiguous_trailers_fail(
    repo: tuple[Path, str, str], message: str
) -> None:
    root, base, source = repo
    head = commit(root, message.format(source=source, short=source[:12]))
    assert check_backports(root, base=base, head=head) == [
        (head, "missing_or_invalid_cherry_pick_trailer")
    ]


def test_all_incoming_commits_including_merge_parents_are_checked(
    repo: tuple[Path, str, str],
) -> None:
    root, base, source = repo
    git(root, "checkout", "-q", "-b", "side")
    side = commit(root, "unproven side-parent commit")
    git(root, "checkout", "-q", "backport")
    git(root, "cherry-pick", "-x", source)
    git(root, "merge", "--no-ff", "-qm", "merge side branch", "side")
    merge = git(root, "rev-parse", "HEAD")
    assert set(check_backports(root, base=base, head="HEAD")) == {
        (side, "missing_or_invalid_cherry_pick_trailer"),
        (merge, "missing_or_invalid_cherry_pick_trailer"),
    }


def test_missing_master_history_fails_closed(repo: tuple[Path, str, str]) -> None:
    root, base, _source = repo
    git(root, "update-ref", "-d", "refs/remotes/origin/master")
    with pytest.raises(BackportCheckError, match="git_operation_failed"):
        check_backports(root, base=base, head="HEAD")


def test_shallow_history_is_refused(repo: tuple[Path, str, str]) -> None:
    root, _base, _source = repo
    clone = root.parent / "shallow"
    git(root, "clone", "-q", "--depth=1", "--branch=master", root.as_uri(), str(clone))
    with pytest.raises(BackportCheckError, match="full_history_required"):
        check_backports(clone, base="HEAD", head="HEAD")


def _write_event(
    root: Path, base: str, head: str, labels: list[str], *, branch="release/v6.2"
) -> Path:
    event = root / "event.json"
    event.write_text(
        json.dumps(
            {
                "pull_request": {
                    "base": {"ref": branch, "sha": base},
                    "head": {"sha": head},
                    "labels": [{"name": name} for name in labels],
                }
            }
        )
    )
    return event


def test_current_exact_lts_only_label_required_and_removal_revokes_it(
    repo: tuple[Path, str, str],
) -> None:
    root, base, _source = repo
    head = commit(root, "maintenance-only fix")
    for labels, expected in (
        (["lts-only"], 0),
        ([], 1),
        (["LTS-ONLY"], 1),
        (["backport-4.3"], 1),
    ):
        event = _write_event(root, base, head, labels)
        assert main(["--repo", str(root), "--event-file", str(event)]) == expected


def test_other_line_and_malformed_event_refused(repo: tuple[Path, str, str]) -> None:
    root, base, _source = repo
    event = _write_event(root, base, base, ["lts-only"], branch="release/v4.3")
    assert main(["--repo", str(root), "--event-file", str(event)]) == 2
    event.write_text("{}")
    assert main(["--repo", str(root), "--event-file", str(event)]) == 2


def test_workflow_targets_only_planned_line_and_rechecks_labels(
    repo: tuple[Path, str, str],
) -> None:
    workflow = yaml.load(
        (ROOT / ".github/workflows/lts-backport.yml").read_text(),
        Loader=yaml.BaseLoader,
    )
    event = workflow["on"]["pull_request"]
    assert list(workflow["on"]) == ["pull_request"]
    assert event["branches"] == ["release/v*"]
    assert {
        "opened",
        "synchronize",
        "reopened",
        "edited",
        "labeled",
        "unlabeled",
    } == set(event["types"])
    assert workflow["permissions"] == {"contents": "read"}
    job = workflow["jobs"]["lts-backport"]
    assert job["if"] == "github.event.pull_request.base.ref == 'release/v6.2'"
    checkout = job["steps"][0]
    assert checkout["with"] == {"fetch-depth": "0", "persist-credentials": "false"}
    command = job["steps"][-1]["run"]
    assert (
        command
        == 'python scripts/release/check_lts_backport.py --event-file "$GITHUB_EVENT_PATH"'
    )
    # Run the same checker entry point using the action's event contract.
    root, base, source = repo
    git(root, "cherry-pick", "-x", source)
    event_file = _write_event(root, base, git(root, "rev-parse", "HEAD"), [])
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/release/check_lts_backport.py"),
            "--event-file",
            str(event_file),
        ],
        cwd=root,
        env={**os.environ, "GITHUB_EVENT_PATH": str(event_file)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "LTS backport provenance passed\n"
