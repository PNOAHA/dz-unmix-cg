#!/usr/bin/env python3
"""Extract the Li (2012) Songliao composite from the CC-BY OneDZ compilation.

OneDZ currently lacks 207Pb/235U ages. In that case --esm must point to the
user-downloaded Li et al. ESM converted to .docx. Its ages are checked against
every OneDZ spot and used only to select grains; all exported ages are OneDZ
values. No ESM numerical ages are redistributed by this script.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ("SL0929", "SL0930", "SL0931", "SL0932")
ANALYSED = dict(zip(SAMPLES, (76, 74, 81, 75)))
RETAINED = dict(zip(SAMPLES, (55, 63, 64, 54)))
AGE_RULE = "206Pb/238U if t68 < 1000 Ma; otherwise 207Pb/206Pb"
DISC_RULE = "abs(1-t68/t75) <= 0.10 if t68 < 1000 Ma; otherwise abs(1-t68/t76) <= 0.10"
COMPILER = "OneDZ (Li et al., 2026, ESSD; doi:10.5194/essd-18-3671-2026)"
METADATA_FIELDS = ("composite", "sample_id", "formation", "lat", "lon",
                   "n_analysed", "n_retained", "age_system_rule",
                   "discordance_rule", "source_doi", "compiler", "license", "notes")


def _published_age(text: str) -> float:
    match = re.match(r"\s*(\d+(?:\.\d+)?)", text)
    if not match:
        raise ValueError(f"Cannot parse ESM age: {text!r}")
    return float(match.group(1))


def _esm_t75(esm: Path, onedz: pd.DataFrame) -> np.ndarray:
    from docx import Document

    table = Document(esm).tables[0]
    header = [cell.text.strip() for cell in table.rows[1].cells]
    expected = ("207Pb/206Pb", "207Pb/235U", "206Pb/238U")
    if tuple(header[19:22]) != expected:
        raise ValueError("Unexpected Li ESM Table S1 age columns (expected cells 19/20/21)")
    records = []
    for row in table.rows:
        cells = [cell.text.strip() for cell in row.cells]
        match = re.fullmatch(r"(SL09\d\d)-(\d+)", cells[0])
        if match and match[1] in SAMPLES:
            t76, t75, t68 = map(_published_age, cells[19:22])
            records.append((match[1], int(match[2]), t68, t76, t75))
    if len(records) != len(onedz):
        raise ValueError(f"ESM/OneDZ spot counts differ: {len(records)} / {len(onedz)}")
    if [record[0] for record in records] != onedz.sample_id.tolist():
        raise ValueError("ESM sample order differs from OneDZ row order")
    for sample in SAMPLES:
        indices = [r[1] for r in records if r[0] == sample]
        if indices != list(range(1, ANALYSED[sample] + 1)):
            raise ValueError(f"ESM spot order is not consecutive for {sample}")
    published = np.asarray([[r[2], r[3]] for r in records])
    compiled = onedz[["age_206_238", "age_207_206"]].to_numpy(dtype=float)
    if not np.all(published == np.rint(published)) or not np.array_equal(published, compiled):
        bad = np.flatnonzero(np.any(published != compiled, axis=1))
        raise ValueError(f"ESM/OneDZ t68 or t76 integer-age mismatch at row(s) {bad[:10].tolist()}")
    return np.asarray([r[4] for r in records])


def extract(onedz: Path, esm: Path | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """Return retained OneDZ rows (original order) and nine metadata records."""
    data = pd.read_parquet(onedz)
    rows = data.loc[data.sample_id.isin(SAMPLES)].copy()
    counts = rows.groupby("sample_id", sort=False).size().to_dict()
    if counts != ANALYSED:
        raise ValueError(f"Unexpected Songliao analysed counts: {counts}; expected {ANALYSED}")
    t68 = rows.age_206_238.to_numpy(dtype=float)
    t76 = rows.age_207_206.to_numpy(dtype=float)
    if "age_207_235" in rows and rows.age_207_235.notna().all():
        t75 = rows.age_207_235.to_numpy(dtype=float)
        qc_source = "OneDZ age_207_235"
        if esm is not None:
            if not np.array_equal(t75, _esm_t75(esm, rows)):
                raise ValueError("OneDZ/ESM 207Pb/235U ages differ")
    elif esm is not None:
        t75 = _esm_t75(esm, rows)
        qc_source = "user-downloaded Li et al. (2012) ESM, checked spot-by-spot against OneDZ t68 and t76"
    else:
        raise ValueError("OneDZ has no complete age_207_235 field. Exact <=10% QC requires --esm PATH "
                         "(user-downloaded Li 2012 ESM converted to .docx, e.g. "
                         "../audit/conv/C01_Li2012_mmc1.docx); disc_pct is not a substitute.")
    if not np.all(np.isfinite([t68, t75, t76])) or np.any(np.asarray([t68, t75, t76]) <= 0):
        raise ValueError("QC requires finite, positive t68, t75 and t76 ages")
    best = np.where(t68 < 1000, t68, t76)
    discordance = np.abs(1 - t68 / np.where(t68 < 1000, t75, t76))
    rows["best_age"] = best
    selected = rows.loc[discordance <= 0.10].copy()
    counts = selected.groupby("sample_id", sort=False).size().to_dict()
    if counts != RETAINED:
        raise ValueError(f"Unexpected Songliao retained counts: {counts}; expected {RETAINED}")
    metadata = []
    for sample in SAMPLES:
        group = rows.loc[rows.sample_id == sample]
        for column in ("formation", "lat", "lon", "license"):
            if group[column].nunique(dropna=False) != 1:
                raise ValueError(f"Inconsistent OneDZ {column} for {sample}")
        first = group.iloc[0]
        if first.license.lower() != "cc-by-4.0":
            raise ValueError(f"Unexpected OneDZ licence for {sample}: {first.license}")
        metadata.append(dict(composite="Songliao_Li2012_OneDZ_disc10", sample_id=sample,
                             formation=first.formation, lat=first.lat, lon=first.lon,
                             n_analysed=ANALYSED[sample], n_retained=RETAINED[sample],
                             age_system_rule=AGE_RULE, discordance_rule=DISC_RULE,
                             source_doi="10.1016/j.gr.2012.04.002", compiler=COMPILER,
                             license="cc-by-4.0 (OneDZ compilation)",
                             notes=f"QC source: {qc_source}; exported ages exclusively OneDZ"))
    ERLIAN_FORMATIONS = {
        "B02-GS02": "Erlian Formation (K2e), Upper Cretaceous",
        "B02-GS07": "Saihantala Formation (K1s), Lower Cretaceous",
        "B05-GS02": "Erlian Formation (K2e), Upper Cretaceous",
        "B05-GS05": "Saihantala Formation (K1s), Lower Cretaceous",
        "B08-GS06": "Saihantala Formation (K1s), Lower Cretaceous",
    }
    ERLIAN_BOREHOLE = {
        "B02-GS02": "ZKB02/ZK02", "B02-GS07": "ZKB02/ZK02",
        "B05-GS02": "ZKB05/ZK05", "B05-GS05": "ZKB05/ZK05",
        "B08-GS06": "ZK08",
    }
    locality = ("Baiyanhua area, Sanggendalai sag, Chuanjing Depression, western Erlian Basin; "
                "formation from Yu et al. (2025) Table 5 + Fig. 3; "
                "coords NR (not reported in source; no map-derived estimate)")
    for sample, analysed, retained in zip(("B02-GS02", "B02-GS07", "B05-GS02", "B05-GS05", "B08-GS06"),
                                          (50, 55, 54, 47, 45), (47, 53, 51, 45, 35)):
        metadata.append(dict(composite="Erlian_Yu2025_composite", sample_id=sample,
                             formation=ERLIAN_FORMATIONS[sample],
                             lat="NR", lon="NR", n_analysed=analysed, n_retained=retained,
                             age_system_rule=AGE_RULE, discordance_rule=DISC_RULE,
                             source_doi="10.1007/s12583-023-1820-8", compiler="local extraction from Yu et al. (2025) ESM",
                             license="subscription article; ESM copyright reserved — not redistributed",
                             notes=f"borehole {ERLIAN_BOREHOLE[sample]}; {locality}"))
    return selected, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onedz", type=Path, default=ROOT.parent / "audit/raw/onedz_upb.parquet")
    parser.add_argument("--esm", type=Path, help="User-downloaded Li 2012 ESM converted to .docx; required if OneDZ lacks t75")
    parser.add_argument("--output", type=Path, default=ROOT / "case_study_data/measured/Songliao_Li2012_OneDZ_disc10.csv")
    parser.add_argument("--metadata", type=Path, default=ROOT / "case_study_data/measured/measured_metadata.csv")
    args = parser.parse_args()
    try:
        selected, metadata = extract(args.onedz, args.esm)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2, f"Extraction failed: {error}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        stream.write("# sample_name: Songliao_Li2012_OneDZ_disc10\n# basin: Songliao Basin\n")
        for row in metadata[:4]:
            stream.write(f"# sample: {row['sample_id']}; formation: {row['formation']}; lat: {row['lat']}; lon: {row['lon']}\n")
        stream.write(f"# source_doi: 10.1016/j.gr.2012.04.002\n# compiler: {COMPILER}\n")
        stream.write("# license: cc-by-4.0 (OneDZ compilation)\n# data_type: real\n")
        stream.write(f"# age_system_rule: {AGE_RULE}\n# discordance_rule: {DISC_RULE}\n")
        stream.write(f"# {metadata[0]['notes']}\n# n_grains: {len(selected)}\n")
        stream.write("# per_sample_retained_counts: " + "; ".join(f"{s}={RETAINED[s]}" for s in SAMPLES) + "\n")
        stream.write(f"# extraction: tools/extract_songliao_onedz.py; date: {datetime.now(timezone.utc).date().isoformat()} (UTC)\n")
        stream.write("age_Ma\n")
        for age in selected.best_age:
            stream.write(f"{age:.3f}\n")
    with args.metadata.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=METADATA_FIELDS)
        writer.writeheader()
        writer.writerows(metadata)
    print(f"Songliao: {len(selected)} retained; " + ", ".join(f"{s}: {RETAINED[s]}/{ANALYSED[s]}" for s in SAMPLES))
    print(f"Wrote {args.output} and {args.metadata}")


if __name__ == "__main__":
    main()
