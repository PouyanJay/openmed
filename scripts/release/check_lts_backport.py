"""Check incoming 6.2 LTS commits for explicit backport provenance offline."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

LTS_BRANCH = "release/v6.2"
LTS_ONLY_LABEL = "lts-only"
_CHERRY_PICK = re.compile(r"\(cherry picked from commit ([0-9a-f]{40}|[0-9a-f]{64})\)")
_TRAILER = re.compile(r"[A-Za-z0-9-]+:\s*.*")


class BackportCheckError(ValueError):
    """A controlled failure reading the local history or PR metadata."""


def _run(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    # A partial clone may normally retrieve a missing object automatically.
    # Keep even that implicit fetch out of the offline gate.
    try:
        return subprocess.run(
            ["git", "--no-replace-objects", "-C", str(root), *args],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            env={
                **os.environ,
                "GIT_ALLOW_PROTOCOL": "",
                "GIT_NO_LAZY_FETCH": "1",
                "GIT_TERMINAL_PROMPT": "0",
            },
        )
    except OSError as exc:
        raise BackportCheckError("git_operation_failed") from exc


def _git(root: Path, *args: str) -> str:
    result = _run(root, *args)
    if result.returncode:
        raise BackportCheckError("git_operation_failed")
    return result.stdout.strip()


def _commit(root: Path, ref: str) -> str:
    return _git(root, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")


def _source_sha(message: str) -> str | None:
    """Read an unambiguous canonical Git cherry-pick -x provenance trailer."""
    lines = message.rstrip().splitlines()
    matches = [
        (index, match.group(1))
        for index, line in enumerate(lines)
        if (match := _CHERRY_PICK.fullmatch(line))
    ]
    if len(matches) != 1:
        return None
    index, sha = matches[0]
    footer_start = len(lines)
    while footer_start > 0 and lines[footer_start - 1].strip():
        footer_start -= 1
    if not 0 < footer_start <= index:
        return None
    # Git puts the origin line at the end of the message in a trailer paragraph;
    # other conventional trailers (such as Signed-off-by) may surround it.
    continuation_allowed = False
    for position, line in enumerate(lines[footer_start:], start=footer_start):
        if position == index:
            continuation_allowed = False
        elif _TRAILER.fullmatch(line):
            continuation_allowed = True
        elif not (continuation_allowed and line[0].isspace()):
            return None
    return sha


def check_backports(
    root: Path,
    *,
    base: str,
    head: str,
    master: str = "refs/remotes/origin/master",
    lts_only: bool = False,
) -> list[tuple[str, str]]:
    """Return incoming commit IDs and controlled refusal reasons.

    Check the complete incoming history, including merge side parents. The
    source named by each canonical cherry-pick trailer must itself be a commit
    reachable from the trusted development branch. A maintainer's explicit
    LTS-only decision bypasses provenance only, not the other release gates.

    Args:
        root: Non-shallow local Git checkout.
        base: Target branch commit (before the PR).
        head: Contributor's exact PR head commit.
        master: Trusted local ref for upstream master.
        lts_only: Explicit maintainer-approved LTS-only exception.

    Returns:
        Pairs of offending commit ID and value-free reason.
    """
    if _git(root, "rev-parse", "--is-shallow-repository") != "false":
        raise BackportCheckError("full_history_required")
    base_sha = _commit(root, base)
    head_sha = _commit(root, head)
    master_sha = _commit(root, master)
    incoming = _git(
        root, "rev-list", "--reverse", "--topo-order", f"{base_sha}..{head_sha}"
    )
    if lts_only:
        return []

    errors: list[tuple[str, str]] = []
    for sha in incoming.splitlines():
        origin = _source_sha(_git(root, "show", "-s", "--format=%B", sha))
        if origin is None:
            errors.append((sha, "missing_or_invalid_cherry_pick_trailer"))
            continue
        # Do not accept an abbreviated name, tag object or arbitrary ref.
        try:
            resolved = _commit(root, origin)
        except BackportCheckError:
            errors.append((sha, "source_commit_unavailable"))
            continue
        if resolved != origin:
            errors.append((sha, "source_commit_unavailable"))
            continue
        result = _run(root, "merge-base", "--is-ancestor", origin, master_sha)
        if result.returncode == 1:
            errors.append((sha, "source_commit_not_on_master"))
        elif result.returncode:
            raise BackportCheckError("git_operation_failed")
    return errors


def _event_inputs(event_file: Path) -> tuple[str, str, bool]:
    """Read exact PR refs and current labels from the GitHub event payload."""
    try:
        payload: Any = json.loads(event_file.read_text(encoding="utf-8"))
        pr = payload["pull_request"]
        if pr["base"]["ref"] != LTS_BRANCH:
            raise BackportCheckError("unsupported_lts_branch")
        base, head = pr["base"]["sha"], pr["head"]["sha"]
        labels = pr["labels"]
        if (
            not isinstance(base, str)
            or not isinstance(head, str)
            or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", base)
            or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", head)
            or not isinstance(labels, list)
            or not all(
                isinstance(label, dict) and isinstance(label.get("name"), str)
                for label in labels
            )
        ):
            raise BackportCheckError("invalid_pr_event")
        return base, head, any(label["name"] == LTS_ONLY_LABEL for label in labels)
    except (OSError, UnicodeError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise BackportCheckError("invalid_pr_event") from exc


def main(argv: list[str] | None = None) -> int:
    """Run the gate locally or from a GitHub pull-request event."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--base")
    parser.add_argument("--head")
    parser.add_argument("--master", default="refs/remotes/origin/master")
    parser.add_argument("--lts-only", action="store_true")
    parser.add_argument("--event-file", type=Path)
    args = parser.parse_args(argv)
    if args.event_file is not None and (args.base or args.head or args.lts_only):
        parser.error("--event-file cannot be combined with --base/--head/--lts-only")
    if args.event_file is None and not (args.base and args.head):
        parser.error("provide --event-file or both --base and --head")
    try:
        if args.event_file is not None:
            base, head, lts_only = _event_inputs(args.event_file)
        else:
            base, head, lts_only = args.base, args.head, args.lts_only
        errors = check_backports(
            args.repo, base=base, head=head, master=args.master, lts_only=lts_only
        )
    except BackportCheckError as exc:
        print(f"LTS backport check refused: {exc}")
        return 2
    for sha, reason in errors:
        print(f"LTS backport refused: {sha} {reason}")
    if errors:
        return 1
    print(
        "LTS backport provenance passed" + (" (LTS-only exception)" if lts_only else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
