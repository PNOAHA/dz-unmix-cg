"""Fast extraction regressions; private source documents are optional."""

import csv
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT.parent / "audit"
ONEDZ = AUDIT / "raw" / "onedz_upb.parquet"
SONGLIAO_ESM = AUDIT / "conv" / "C01_Li2012_mmc1.docx"
ERLIAN_ESM = AUDIT / "raw" / "C04_Yu2025_ESM1.docx"


def _run_script(name, *arguments):
    return subprocess.run(
        [sys.executable, str(ROOT / "tools" / name), *map(str, arguments)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
        timeout=60,
    )


def _read_ages(path):
    with Path(path).open(encoding="utf-8") as stream:
        records = csv.DictReader(line for line in stream if not line.startswith("#"))
        return np.asarray([float(row["age_Ma"]) for row in records])


@pytest.mark.skipif(
    not (ONEDZ.is_file() and SONGLIAO_ESM.is_file()),
    reason="Songliao extraction needs the OneDZ parquet and user-supplied Li ESM",
)
def test_songliao_discordance_filter_counts(tmp_path):
    output = tmp_path / "Songliao.csv"
    metadata = tmp_path / "measured_metadata.csv"
    _run_script(
        "extract_songliao_onedz.py",
        "--onedz", ONEDZ,
        "--esm", SONGLIAO_ESM,
        "--output", output,
        "--metadata", metadata,
    )
    ages = _read_ages(output)
    assert ages.shape == (236,)
    assert np.isfinite(ages).all()
    expected = {"SL0929": 55, "SL0930": 63, "SL0931": 64, "SL0932": 54}
    with metadata.open(encoding="utf-8", newline="") as stream:
        samples = {row["sample_id"]: row for row in csv.DictReader(stream)}
    assert {sample: int(samples[sample]["n_retained"]) for sample in expected} == expected
    assert sum(int(samples[sample]["n_retained"]) for sample in expected) == len(ages)
    assert {sample: int(samples[sample]["n_analysed"]) for sample in expected} == {
        "SL0929": 76, "SL0930": 74, "SL0931": 81, "SL0932": 75,
    }


@pytest.mark.skipif(
    not ERLIAN_ESM.is_file(),
    reason="Erlian extraction needs the user-supplied Yu ESM",
)
def test_erlian_reproduces_all_231_ages_in_order(tmp_path):
    output = tmp_path / "Erlian.csv"
    reference = ROOT / "case_study_data" / "measured" / "local" / "Erlian_Yu2025_composite.csv"
    if not reference.is_file():
        pytest.skip("local Erlian extract not present")
    _run_script(
        "extract_erlian_yu2025.py",
        "--esm", ERLIAN_ESM,
        "--output", output,
        "--verify-against", reference,
    )
    actual, expected = _read_ages(output), _read_ages(reference)
    assert actual.shape == expected.shape == (231,)
    np.testing.assert_array_equal(actual, expected)


def test_local_measured_extractions_are_gitignored():
    patterns = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert any("local/" in line and not line.lstrip().startswith("#") for line in patterns)
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "case_study_data/measured/local/Erlian_Yu2025_composite.csv"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
