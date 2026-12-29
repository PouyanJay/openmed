"""Verify the Python 3.11 transition warning at the public import boundary."""

import json
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("minor", "action", "expect_warning"),
    [
        (11, "always", True),
        (12, "always", False),
        (13, "always", False),
        (11, "ignore", False),
    ],
)
def test_openmed_python_version_warning(
    minor: int, action: str, expect_warning: bool
) -> None:
    """Isolate the import and its warning filters from other tests."""
    script = """
import json
import sys
import warnings

minor = int(sys.argv[1])
action = sys.argv[2]
sys.version_info = (3, minor, 0, "final", 0)
with warnings.catch_warnings(record=True) as captured:
    warnings.simplefilter(action, FutureWarning)
    import openmed
    import openmed
print(json.dumps([
    [warning.category.__name__, str(warning.message), warning.filename]
    for warning in captured
    if issubclass(warning.category, FutureWarning)
]))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(minor), action],
        check=True,
        capture_output=True,
        text=True,
    )
    notices = json.loads(result.stdout)
    if expect_warning:
        assert len(notices) == 1
        category, message, filename = notices[0]
        assert category == "FutureWarning"
        assert "OpenMed 6.0" in message
        assert "Python 3.12 or later" in message
        assert "Python 3.11" in message
        assert "OpenMed 4.3 LTS" in message
        assert filename == "<string>"
    else:
        assert notices == []
