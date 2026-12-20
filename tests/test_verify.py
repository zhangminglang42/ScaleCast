"""Check the verification CLI from the repository root without a model download."""

from pathlib import Path
import sys

import verify


def test_default_layout_and_optional_target(monkeypatch):
    checked = []
    monkeypatch.setattr(verify, "verify_files", lambda path, files: checked.append((path, files)))
    monkeypatch.setattr(sys, "argv", ["verify.py"])
    assert verify.main() == 0
    assert checked == [(Path("ScaleCast-CERRA"), verify.MODEL), (Path("example"), verify.INPUTS)]

    checked.clear()
    monkeypatch.setattr(sys, "argv", ["verify.py", "--model-dir", "weights", "--evaluation"])
    assert verify.main() == 0
    assert checked == [
        (Path("weights"), verify.MODEL),
        (Path("example"), verify.INPUTS),
        (Path("example"), verify.EVALUATION),
    ]
