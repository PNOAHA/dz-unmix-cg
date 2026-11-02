#!/usr/bin/env python3
"""Rebuild the Erlian composite locally from user-downloaded Yu (2025) ESM.

The subscription ESM remains copyrighted. Neither it nor the locally extracted
CSV should be redistributed. Obtain Table S1 independently and pass --esm.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import re

import numpy as np
from docx import Document

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ("B02-GS02", "B02-GS07", "B05-GS02", "B05-GS05", "B08-GS06")
ANALYSED = dict(zip(SAMPLES, (50, 55, 54, 47, 45)))
RETAINED = dict(zip(SAMPLES, (47, 53, 51, 45, 35)))
FORMATION = "Saihantala Formation (K1s) and Erlian Formation (K2e); Baiyanhua area, Sanggendalai sag, Chuanjing Depression, western Erlian Basin; per-sample assignments in measured_metadata.csv"
AGE_RULE = "206Pb/238U if t68 < 1000 Ma; otherwise 207Pb/206Pb"
DISC_RULE = "abs(1-t68/t75) <= 0.10 if t68 < 1000 Ma; otherwise abs(1-t68/t76) <= 0.10"


def extract(esm: Path) -> list[dict]:
    """Return all Table S1 spots in order, including each retention decision."""
    document = Document(esm)
    table = document.tables[0]
    header = [cell.text.strip() for cell in table.rows[1].cells]
    if [header[i] for i in (12, 14, 16)] != ["207Pb/206Pb", "207Pb/235U", "206Pb/238U"]:
        raise ValueError("Unexpected Table S1 age columns; expected t76/t75/t68 at cells 12/14/16")
    records = []
    for row in table.rows[2:]:
        cells = [cell.text.strip() for cell in row.cells]
        match = re.fullmatch(r"([A-Za-z0-9-]+)\.(\d+)", cells[0])
        if not match:
            continue
        if match[1] not in SAMPLES:
            raise ValueError(f"Unexpected Table S1 sample: {match[1]}")
        t76, t75, t68 = (float(cells[i]) for i in (12, 14, 16))
        if not np.all(np.isfinite([t68, t75, t76])) or min(t68, t75, t76) <= 0:
            raise ValueError(f"Invalid age at {cells[0]}")
        best_age = t68 if t68 < 1000 else t76
        discordance = abs(1 - t68 / (t75 if t68 < 1000 else t76))
        records.append(dict(spot=cells[0], sample_id=match[1], t68=t68, t75=t75,
                            t76=t76, best_age=best_age, retained=discordance <= 0.10))
    if len({r['spot'] for r in records}) != len(records):
        raise ValueError("Duplicate Table S1 spot IDs")
    analysed = dict(Counter(r["sample_id"] for r in records))
    retained = dict(Counter(r["sample_id"] for r in records if r["retained"]))
    if analysed != ANALYSED or retained != RETAINED:
        raise ValueError(f"Unexpected per-sample counts: analysed={analysed}; retained={retained}")
    return records


def read_ages(path: Path) -> np.ndarray:
    with path.open(encoding="utf-8") as stream:
        lines = [line for line in stream if line.strip() and not line.startswith("#")]
    if not lines or lines[0].strip() != "age_Ma":
        raise ValueError(f"Missing age_Ma header: {path}")
    return np.asarray([float(line.strip()) for line in lines[1:]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--esm", type=Path, default=ROOT.parent / "audit/raw/C04_Yu2025_ESM1.docx")
    parser.add_argument("--output", type=Path, default=ROOT / "case_study_data/measured/local/Erlian_Yu2025_composite.csv")
    parser.add_argument("--verify-against", type=Path, help="Assert exact age equality and order against an existing CSV")
    args = parser.parse_args()
    try:
        records = extract(args.esm)
        ages = np.asarray([row["best_age"] for row in records if row["retained"]])
        if args.verify_against:
            reference = read_ages(args.verify_against)
            if not np.array_equal(ages, reference):
                raise ValueError(f"Extracted ages differ from {args.verify_against} (expected 231 identical values in order)")
            print(f"Verified exact equality: {len(ages)}/{len(reference)} ages in original order")
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2, f"Extraction failed: {error}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        stream.write("# sample_name: Erlian_Yu2025_composite\n# basin: Erlian (western; Baiyanhua area)\n")
        stream.write(f"# formation: {FORMATION}\n# source: Yu et al. 2025, J. Earth Sci. 36, 2058-2074\n")
        stream.write("# source_doi: 10.1007/s12583-023-1820-8\n")
        stream.write("# license: Extracted locally from the subscription ESM of Yu et al. (2025); not redistributed\n")
        stream.write("# data_type: real\n# coords: NR (not reported in Yu et al. 2025); formations: see measured_metadata.csv (Table 5 + Fig. 3)\n# redistribution: local extract only; subscription ESM not redistributed\n")
        stream.write(f"# age_system_rule: {AGE_RULE}\n# discordance_rule: {DISC_RULE}\n# n_grains: {len(ages)}\n")
        stream.write("# per_sample_retained_counts: " + "; ".join(f"{s}={RETAINED[s]}" for s in SAMPLES) + "\n")
        stream.write(f"# extraction: tools/extract_erlian_yu2025.py; date: {datetime.now(timezone.utc).date().isoformat()} (UTC)\n")
        stream.write("age_Ma\n")
        for age in ages:
            stream.write(f"{age:.3f}\n")
    for sample in SAMPLES:
        print(f"{sample}: {RETAINED[sample]}/{ANALYSED[sample]} retained")
    print(f"Wrote {len(ages)} ages to {args.output}")


if __name__ == "__main__":
    main()
