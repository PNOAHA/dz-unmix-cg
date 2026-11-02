#!/usr/bin/env python3
"""Tectonic basemap of NE Asia
showing the Cretaceous basins Songliao, Hailar, and Erlian in their
tectonic setting (interpretation debated; e.g. back-arc extension vs retroforeland).

Tectonic elements:
  - Cratons:  Siberian Craton (north, only southern margin shown);
              North China Craton (south).
  - Orogens:  Central Asian Orogenic Belt (CAOB) between cratons.
  - Sutures:  Mongol-Okhotsk suture (Late Jurassic-Early Cretaceous closure);
              Solonker suture (Permian, northern NCC margin) for context.
  - Major fault: Tanlu Fault Zone (sinistral strike-slip, Cretaceous-active).
  - Plate motion: Palaeo-Pacific subduction NW-ward under the eastern margin.

Outputs PDF + PNG + SVG via save_three_formats(), plus an EPS for MG.

History:
  - v1 (2026-05-11): initial map.
  - v2 (2026-08-07): added source-area layers and badges: S1 Great Xing'an
    Range magmatic belt, S2 CAOB basement, S3 northern NCC basement, using the shared
    endmember colors #D55E00/#0072B2/#009E73. Added an inferred
    Palaeo-Pacific trench with thrust barbs and a source-area legend.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon as MplPolygon
import numpy as np

# geo_primitives is vendored at the repository root (since v1.1.1) so a fresh clone
# is self-contained; no external toolkit path is required.
from geo_primitives import (        # noqa: E402
    apply_journal_rcparams, geographic_aspect, chaikin_smooth,
    add_polygon_collection, label_polygons, polygon_centroid,
    plot_fault, draw_scale_bar, draw_north_arrow,
    plate_motion_arrow, case_study_star, save_three_formats,
    OKABE_ITO, BASIN_FAMILY_PALETTE,
)


# ── 1. Map extent ───────────────────────────────────────────────────────────
LON_MIN, LON_MAX = 105.0, 135.0
LAT_MIN, LAT_MAX = 38.0, 55.0
MID_LAT = (LAT_MIN + LAT_MAX) / 2  # 46.5

# ── 2. Coastline (E Asia / Sea of Japan eastern margin) ─────────────────────
# Hand-digitised, schematic; runs as a closed polygon for "land" fill.
# Going clockwise starting at SW corner of land mass.
COASTLINE = [
    (LON_MIN, LAT_MIN),                  # SW corner of frame
    (LON_MIN, LAT_MAX),                  # NW corner
    (130.0, LAT_MAX),                    # follow north margin
    (132.0, 53.0),                       # NE land margin start (entering Russian Far East)
    (135.0, 51.0),
    (135.0, 47.0),                       # eastern margin (off-frame ocean to E)
    (132.0, 44.0),
    (130.5, 42.5),                       # Sea of Japan W margin
    (129.5, 41.0),                       # NE Korea
    (130.0, 38.5),                       # E Korea coast (off SE corner)
    (130.0, LAT_MIN),                    # to SE corner of frame
    (124.0, LAT_MIN),                    # bottom margin of frame, follow back
    (122.5, 39.0),                       # Bohai bay W corner
    (121.0, 38.5),                       # W coast of Bohai
    (LON_MIN, LAT_MIN),                  # close at SW corner
]

# ── 3. Basin polygons — Cretaceous basins (tectonic setting debated) ───────
CRETACEOUS_BASINS = {
    "Songliao": [
        (122.7, 42.0), (123.5, 42.5), (124.5, 43.5), (125.5, 44.5),
        (126.5, 45.5), (127.3, 46.5), (127.5, 47.5), (127.0, 48.7),
        (125.7, 49.2), (124.5, 48.5), (123.7, 47.5), (123.2, 46.5),
        (122.7, 45.5), (122.3, 44.0), (122.5, 43.0),
    ],
    "Hailar": [
        (117.0, 48.5), (117.5, 49.3), (118.3, 50.0), (119.5, 50.5),
        (120.7, 50.5), (121.7, 50.0), (122.0, 49.3), (121.7, 48.7),
        (120.5, 48.3), (118.7, 48.3), (117.5, 48.4),
    ],
    "Erlian": [
        (109.5, 43.2), (110.5, 43.5), (111.7, 43.7), (113.0, 43.7),
        (114.5, 43.8), (116.0, 44.2), (117.2, 44.7), (117.0, 45.4),
        (116.0, 45.2), (114.5, 44.7), (113.0, 44.5), (111.7, 44.3),
        (110.3, 43.8),
    ],
}

# ── 3b. Source areas (endmembers) — v2, R1 revision ─────────────────────────
# Shared endmember colors: S1 vermilion / S2 blue / S3 green
SOURCE_AREA_COLORS = {"S1": "#D55E00", "S2": "#0072B2", "S3": "#009E73"}
SOURCE_AREAS = {
    # S1 — Great Xing'an Range Mesozoic magmatic belt (NNE trending, between Hailar and Songliao)
    "S1": [
        (117.8, 42.8), (118.8, 42.7), (120.0, 43.8), (121.3, 45.5),
        (122.2, 47.6), (123.0, 49.5), (123.6, 51.5), (123.4, 53.0),
        (122.0, 52.9), (121.2, 51.2), (120.3, 49.2), (119.2, 47.2),
        (118.2, 45.2), (117.3, 43.6),
    ],
    # S2 — CAOB Palaeozoic basement (broad zone between sutures, translucent wash)
    "S2": [
        (LON_MIN, 42.7), (108.0, 42.7), (112.0, 42.9), (115.0, 42.9),
        (118.0, 42.7), (121.0, 42.7), (123.5, 42.3), (128.0, 43.2),
        (131.0, 44.3), (131.5, 47.0), (131.0, 50.0), (128.0, 51.8),
        (123.0, 52.6), (118.0, 52.6), (113.0, 52.1), (109.0, 51.0),
        (LON_MIN, 50.6),
    ],
    # S3 — Archaean–Proterozoic northern NCC basement (strip south of Solonker suture)
    "S3": [
        (LON_MIN, 42.3), (108.0, 42.4), (112.0, 42.5), (115.0, 42.5),
        (118.0, 42.3), (121.0, 42.3), (123.3, 41.8), (123.3, 40.5),
        (122.5, 39.2), (121.0, 38.6), (LON_MIN, 38.4),
    ],
}
# Badge positions avoid basins, labels, and lines: S1 northern magmatic belt, S2 west of Erlian, S3 within NCC.
SOURCE_BADGES = [
    (121.9, 51.6, "S1"),
    (108.8, 46.3, "S2"),
    (111.5, 40.6, "S3"),
]

# ── 4. Faults ───────────────────────────────────────────────────────────────
FAULTS = {
    # Tanlu Fault Zone — sinistral strike-slip, Cretaceous-active
    "Tanlu": [
        (122.0, 38.5), (123.0, 40.0), (124.0, 41.5), (125.5, 43.5),
        (127.5, 45.5), (129.5, 47.5), (131.0, 50.0), (132.0, 52.5),
    ],
    # Mongol-Okhotsk Suture — closed Late Jurassic / Early Cretaceous
    "MOS": [
        (LON_MIN, 51.0), (109.0, 51.5), (113.0, 52.5), (118.0, 53.0),
        (123.0, 53.0), (128.0, 52.5), (132.0, 52.0),
    ],
    # Solonker Suture (Permian) — northern margin of NCC
    "Solonker": [
        (LON_MIN, 42.5), (108.0, 42.5), (112.0, 42.7), (115.0, 42.7),
        (118.0, 42.5), (121.0, 42.5), (123.5, 42.0),
    ],
    # Palaeo-Pacific trench — v2: inferred trace of subduction
    "Trench": [
        (134.5, 52.0), (133.8, 49.0), (132.8, 46.0), (131.3, 43.0),
        (130.2, 40.5), (129.8, 38.5),
    ],
}
FAULT_KINEMATIC = {
    "Tanlu":    "sinistral",
    "MOS":      "thrust",        # suture, with thrust polarity
    "Solonker": "thrust",
    "Trench":   "thrust",        # subduction polarity toward upper plate
}
FAULT_CERTAINTY = {
    "Tanlu":    "certain",
    "MOS":      "approximate",
    "Solonker": "approximate",
    "Trench":   "inferred",
}

# ── 5. Case-study basins (red star overlay) ─────────────────────────────────
CASE_STUDY_BASINS = ["Songliao", "Hailar", "Erlian"]

# ── 6. Regional labels ──────────────────────────────────────────────────────
# Positions chosen to avoid overlap; "CAOB" abbreviated, spelled out in caption.
REGION_LABELS = [
    (115.0, 54.2, "Siberian Craton",       9),
    (113.0, 47.6, "CAOB",                  9),
    (115.0, 39.6, "North China Craton",    9),
]

# Fault / suture labels (placed manually along trace)
FAULT_LABELS = [
    (124.0, 39.5, "Tanlu Fault Zone",            "Tanlu",    "italic"),
    (115.0, 53.5, "Mongol-Okhotsk Suture",       "MOS",      "italic"),
    (110.5, 41.7, "Solonker Suture",             "Solonker", "italic"),
    (131.9, 48.6, "Palaeo-Pacific\ntrench (inferred)", "Trench", "italic"),
]


def build_figure() -> plt.Figure:
    apply_journal_rcparams("GJ")
    # Override font.sans-serif chain to put Arial first per MG spec.
    plt.rcParams["font.sans-serif"] = [
        "Arial", "Helvetica", "DejaVu Sans", "Liberation Sans",
    ]
    # svg.fonttype='none' → text stays as editable <text> SVG elements for
    # Illustrator handoff. Override whatever
    # apply_journal_rcparams set for SVG so the .svg below opens as
    # editable text in Illustrator.
    plt.rcParams["svg.fonttype"] = "none"

    # Landscape canvas. Map on left ~70%, legend on right ~28%.
    fig = plt.figure(figsize=(6.85, 4.8))
    ax = fig.add_axes([0.055, 0.075, 0.66, 0.90])
    legend_ax = fig.add_axes([0.735, 0.075, 0.255, 0.90])

    # Map frame
    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)
    ax.set_aspect(geographic_aspect(MID_LAT))
    ax.set_facecolor(BASIN_FAMILY_PALETTE["ocean"])

    # Land
    ax.add_patch(MplPolygon(
        chaikin_smooth(COASTLINE, iterations=4, closed=True),
        closed=True,
        facecolor=BASIN_FAMILY_PALETTE["land"],
        edgecolor="#888888", lw=0.6, zorder=1,
    ))

    # ── Source areas (zorder 2: basement/massif layer, beneath basins) ──
    # Draw S2 wash first, then S1 magmatic belt and S3 strip above it.
    ax.add_patch(MplPolygon(
        chaikin_smooth(SOURCE_AREAS["S2"], iterations=3, closed=True),
        closed=True, facecolor=SOURCE_AREA_COLORS["S2"], alpha=0.10,
        edgecolor="none", zorder=1.6,
    ))
    ax.add_patch(MplPolygon(
        chaikin_smooth(SOURCE_AREAS["S1"], iterations=3, closed=True),
        closed=True, facecolor=SOURCE_AREA_COLORS["S1"], alpha=0.30,
        edgecolor=SOURCE_AREA_COLORS["S1"], lw=0.8, ls=(0, (4, 2)),
        zorder=2.0,
    ))
    ax.add_patch(MplPolygon(
        chaikin_smooth(SOURCE_AREAS["S3"], iterations=3, closed=True),
        closed=True, facecolor=SOURCE_AREA_COLORS["S3"], alpha=0.18,
        edgecolor=SOURCE_AREA_COLORS["S3"], lw=0.8, ls=(0, (4, 2)),
        zorder=2.0,
    ))
    # S1/S2/S3 badges use the shared endmember colors.
    for lon, lat, tag in SOURCE_BADGES:
        ax.text(lon, lat, tag, fontsize=8, weight="bold", color="white",
                ha="center", va="center", zorder=10,
                bbox=dict(boxstyle="round,pad=0.28",
                          facecolor=SOURCE_AREA_COLORS[tag],
                          edgecolor="#1A1A1A", lw=0.5))

    # Basins
    add_polygon_collection(
        ax, CRETACEOUS_BASINS,
        facecolor=BASIN_FAMILY_PALETTE["cretaceous_basin"],
        edgecolor="#5E3F87", lw=0.6, zorder=4, alpha=1.0,
    )
    # Shift labels above centroids to avoid case-study stars.
    BASIN_LABEL_OFFSET = {"Songliao": (0.0, 0.85), "Hailar": (0.0, 0.80),
                          "Erlian": (0.0, 0.75)}
    for name, verts in CRETACEOUS_BASINS.items():
        cx, cy = polygon_centroid(verts)
        dx, dy = BASIN_LABEL_OFFSET.get(name, (0.0, 0.8))
        ax.text(cx + dx, cy + dy, name, color="#1A1A1A", fontsize=8,
                weight="bold", ha="center", va="center", zorder=12,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.2))

    # Faults
    for name, xy in FAULTS.items():
        plot_fault(
            ax, xy,
            color=BASIN_FAMILY_PALETTE["fault"], lw=1.6,
            certainty=FAULT_CERTAINTY[name],
            kinematic=FAULT_KINEMATIC[name],
            zorder=7,
        )

    # Plate-motion arrow: Palaeo-Pacific subduction NW-ward
    plate_motion_arrow(ax, start=(133.5, 41.5), end=(130.0, 44.0))
    ax.text(134.5, 40.0, "Palaeo-Pacific\nsubduction",
            fontsize=7.5, ha="right", va="top", style="italic",
            color="#2B4F8F", zorder=10,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0))

    # Case-study stars on basin centroids
    for name, verts in CRETACEOUS_BASINS.items():
        if name in CASE_STUDY_BASINS:
            cx, cy = polygon_centroid(verts)
            case_study_star(ax, cx, cy, size=140, lw=0.6)

    # Regional labels (opaque white bbox for EPS compatibility)
    for lon, lat, txt, fsize in REGION_LABELS:
        ax.text(lon, lat, txt, fontsize=fsize, weight="bold",
                color="#333333", ha="center", va="center",
                zorder=10,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))

    # Fault labels
    for lon, lat, txt, _, style in FAULT_LABELS:
        ax.text(lon, lat, txt, fontsize=7.5, style=style,
                color="#1A1A1A", ha="center", va="center",
                zorder=10,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.2))

    # Graticule
    ax.set_xticks(np.arange(105, 136, 5))
    ax.set_yticks(np.arange(40, 56, 5))
    ax.set_xticklabels([f"{x}°E" for x in ax.get_xticks()], fontsize=7.5)
    ax.set_yticklabels([f"{y}°N" for y in ax.get_yticks()], fontsize=7.5)
    ax.grid(True, color="#BFBFBF", lw=0.3, ls=":", zorder=0)
    ax.set_xlabel("Longitude", fontsize=8)
    ax.set_ylabel("Latitude", fontsize=8)

    # FGDC marginalia
    draw_scale_bar(ax, anchor_x=106.5, anchor_y=39.0,
                   length_km=400, mid_lat=MID_LAT, fontsize=7)
    draw_north_arrow(ax, x=107.0, y=52.5, size=1.0, fontsize=8)

    # ── Side legend ──
    legend_ax.axis("off")
    legend_ax.set_xlim(0, 1)
    legend_ax.set_ylim(0, 1)
    y = 0.96   # Raise the starting point and tighten spacing to fit the source-area legend.

    def L(s, **kw):
        nonlocal y
        legend_ax.text(0.02, y, s, va="top", ha="left", **kw)
        y -= 0.040

    def patch_row(label, color, edge, alpha=1.0):
        nonlocal y
        rect = Rectangle((0.02, y - 0.032), 0.10, 0.032,
                         facecolor=color, edgecolor=edge,
                         lw=0.6, alpha=alpha,
                         transform=legend_ax.transAxes, clip_on=False)
        legend_ax.add_patch(rect)
        legend_ax.text(0.16, y - 0.016, label, fontsize=7.6,
                       va="center", ha="left")
        y -= 0.048

    def line_row(label, ls, kinematic_text=""):
        nonlocal y
        legend_ax.plot([0.02, 0.13], [y - 0.016, y - 0.016],
                       color="#1A1A1A", lw=1.4, ls=ls, solid_capstyle="round",
                       transform=legend_ax.transAxes, clip_on=False)
        legend_ax.text(0.16, y - 0.016, label + kinematic_text, fontsize=7.5,
                       va="center", ha="left")
        y -= 0.048

    L("Legend", fontsize=10, weight="bold")
    y -= 0.012

    L("Cretaceous basins", fontsize=8.5, weight="bold")
    patch_row("Cretaceous basins (tectonic setting debated)",
              BASIN_FAMILY_PALETTE["cretaceous_basin"], "#5E3F87")
    legend_ax.scatter([0.07], [y - 0.01], marker="*", s=110,
                      facecolor="#B32020", edgecolor="#400000", lw=0.6,
                      transform=legend_ax.transAxes, clip_on=False)
    legend_ax.text(0.16, y - 0.01, "Case-study basin", fontsize=7.5,
                   va="center", ha="left")
    y -= 0.06

    L("Faults / sutures", fontsize=8.5, weight="bold")
    line_row("Certain (solid)", "-")
    line_row("Approximate (long-dash)", (0, (6, 3)))
    line_row("Inferred (short-dash)", (0, (3, 3)))

    L("Kinematic indicator", fontsize=8.5, weight="bold")
    legend_ax.text(0.02, y - 0.016, "→ ←", fontsize=7.0, va="center", ha="left")
    legend_ax.text(0.16, y - 0.016, "sinistral", fontsize=7.5, va="center", ha="left")
    y -= 0.040
    legend_ax.text(0.065, y - 0.016, "▲", fontsize=7.5, va="center", ha="left")
    legend_ax.text(0.16, y - 0.016, "thrust / suture", fontsize=7.5, va="center", ha="left")
    y -= 0.056

    L("Plate motion", fontsize=8.5, weight="bold")
    legend_ax.annotate("",
                       xy=(0.13, y - 0.018), xytext=(0.02, y - 0.018),
                       xycoords=legend_ax.transAxes,
                       arrowprops=dict(arrowstyle="-|>",
                                       color="#2B4F8F", lw=2.2,
                                       mutation_scale=14))
    legend_ax.text(0.16, y - 0.018, "Palaeo-Pacific\nplate vector",
                   fontsize=7.5, va="center", ha="left", linespacing=1.2)
    y -= 0.065

    # Source-area legend
    L("Source areas (endmembers)", fontsize=8.5, weight="bold")
    patch_row("S1  magmatic belt (Great Xing'an Range)",
              SOURCE_AREA_COLORS["S1"], SOURCE_AREA_COLORS["S1"], alpha=0.30)
    patch_row("S2  CAOB Pz basement",
              SOURCE_AREA_COLORS["S2"], SOURCE_AREA_COLORS["S2"], alpha=0.10)
    patch_row("S3  NCC basement (N margin)",
              SOURCE_AREA_COLORS["S3"], SOURCE_AREA_COLORS["S3"], alpha=0.18)

    # Bottom note
    legend_ax.text(0.02, 0.02,
                   "FGDC TM 11A02 line styles\nOkabe-Ito categorical palette",
                   fontsize=7.0, color="#666666",
                   va="bottom", ha="left", style="italic",
                   linespacing=1.4)

    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="figures")
    ap.add_argument("--stem", default="Fig1_NEAsia_basemap")
    ap.add_argument("--audit", action="store_true")
    args = ap.parse_args()

    fig = build_figure()

    if args.audit:
        try:
            from layout_check import audit_figure
        except ImportError:
            print("-- layout_check not available (author-side tool); skipping --audit")
        else:
            issues = audit_figure(fig, journal="GJ")
            if issues:
                for i in issues:
                    print("!! ", i)
                print(f"-- {len(issues)} layout issue(s)")

    written = save_three_formats(fig, args.output_dir, args.stem)
    # Also save EPS (vector line-art format for journal submission).
    eps_path = Path(args.output_dir) / f"{args.stem}.eps"
    fig.savefig(eps_path, format="eps", bbox_inches="tight", facecolor="white")
    written.append(eps_path)
    # SVG with editable text for Illustrator handoff.
    svg_path = Path(args.output_dir) / f"{args.stem}.svg"
    fig.savefig(svg_path, format="svg", bbox_inches="tight", facecolor="white")
    written.append(svg_path)

    for p in written:
        print(f"wrote {p}")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
