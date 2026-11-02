# -*- coding: utf-8 -*-
"""
fig_paper_cg_figures_en.py — English-labelled figures for the C&G manuscript
============================================================================

Generates the English-labelled counterparts of Fig_R1/R2/R3 (which were
originally rendered with Chinese labels for the Chinese experiment-report document).
For the C&G submission, all figure text must be in English.

Output (to figures/):
  Fig5_sources_en.png        — three source endmember KDEs
  Fig6_sensitivity_en.png    — generation concentration × bandwidth
  Fig7_alpha_effect_en.png   — generation concentration effect

Conventions vs Chinese version (fig_experiment_report.py):
  - All labels, legends, axis titles translated to English
  - Embedded plot titles REMOVED (caption goes in build_cg_manuscript.js,
    so duplicating the title in the figure itself is non-standard for
    journal submission)
  - Serif font (DejaVu Serif fallback to Times) matches manuscript body
  - Both .png (600 dpi for embedding) and .svg (vector, for Illustrator
    handoff if needed) are emitted

Run: python fig_paper_cg_figures_en.py

Chinese versions (Fig_R1_sources.png etc.) are preserved unchanged for the
Chinese experiment-report document.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams

from dz_unmixing_experiment import DEFAULT_SOURCES, T_GRID, build_source_endmembers

# Serif font (no CJK), matching the manuscript Times New Roman body
rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['DejaVu Serif', 'Liberation Serif', 'Times New Roman']
rcParams['axes.unicode_minus'] = False
rcParams['svg.fonttype'] = 'none'   # editable SVG text for Illustrator handoff
rcParams['mathtext.fontset'] = 'cm'  # Computer Modern for math (μ, σ, α)

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / 'figures'


def load_table2():
    """Read the runner's fixed-estimator, independent-seed sensitivity results."""
    path = ROOT / 'r2_results' / 'table2.json'
    if not path.is_file():
        raise SystemExit(f'Missing required results: {path}. '
                         'Run r2_rerun.py --part table2 first.')
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        if float(data['config']['alpha_est']) != 1.0:
            raise ValueError('Fig6/7 require alpha_est=1')
        if not data['cells']:
            raise ValueError('cells is empty')
        # Both figures use the same summary over seeds, never over bandwidths.
        for cell in data['cells']:
            float(cell['alpha_data'])
            float(cell['bw'])
            for method in ('KL_EM', 'SIMPLEX_LS'):
                for metric in ('Top1_dom', 'MAE'):
                    summary = cell['methods'][method][metric]
                    float(summary['mean'])
                    float(summary['sd'])
    except (KeyError, TypeError, ValueError) as error:
        raise SystemExit(f'Invalid sensitivity results in {path}: {error}') from error
    return data


# ----------------------------------------------------------------------------
# Fig 5 — Three source endmembers (KDE)
# ----------------------------------------------------------------------------

def fig_sources_en():
    H = build_source_endmembers()
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=300)
    colors = ['#D55E00', '#0072B2', '#009E73']  # Okabe-Ito, Shared colors with the basemap and case-study overview.
    labels = [r'S1  Mesozoic arc magmatism ($\mu = 130$ Ma, $\sigma = 15$ Ma)',
              r'S2  Palaeozoic CAOB basement ($\mu = 280$ Ma, $\sigma = 30$ Ma)',
              r'S3  Archaean–Proterozoic NCC ($\mu = 1900$ Ma, $\sigma = 100$ Ma)']
    for h, c, lbl in zip(H, colors, labels):
        ax.plot(T_GRID, h, color=c, lw=2.2, label=lbl)
        ax.fill_between(T_GRID, 0, h, color=c, alpha=0.18)
    ax.set_xlabel('U–Pb age (Ma)', fontsize=11)
    ax.set_ylabel('Normalized density (1/Ma)', fontsize=11)
    # Title intentionally omitted — caption supplied by build_cg_manuscript.js
    ax.set_xlim(50, 2500)
    ax.set_ylim(bottom=0)
    ax.legend(loc='upper right', fontsize=9, framealpha=0.92)
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / 'Fig5_sources_en.png', dpi=600, bbox_inches='tight')
    fig.savefig(FIGURES / 'Fig5_sources_en.svg', bbox_inches='tight')
    plt.close(fig)
    print("Wrote Fig5_sources_en.png + .svg")


# ----------------------------------------------------------------------------
# Fig 6 — Sensitivity heatmap (generation concentration × bandwidth)
# ----------------------------------------------------------------------------

def fig_sensitivity_en(data=None):
    data = load_table2() if data is None else data
    cells = {(float(c['alpha_data']), float(c['bw'])): c for c in data['cells']}
    alphas = sorted({a for a, _ in cells})
    bws = sorted({b for _, b in cells})
    try:
        summaries = [[cells[a, b]['methods']['KL_EM']['Top1_dom'] for b in bws]
                     for a in alphas]
    except KeyError as error:
        raise SystemExit(f'table2.json is missing a sensitivity grid cell: {error}') from error
    grid = np.array([[s['mean'] for s in row] for row in summaries], dtype=float)

    fig, ax = plt.subplots(figsize=(8.2, 3.6), dpi=300)
    im = ax.imshow(grid, cmap='viridis', vmin=float(np.min(grid)),
                   vmax=float(np.max(grid)), aspect='auto')
    ax.set_xticks(range(len(bws)))
    ax.set_xticklabels([f'{b:.0f}' for b in bws])
    ax.set_yticks(range(len(alphas)))
    ax.set_yticklabels([f'{a:g}' for a in alphas])
    ax.set_xlabel('KDE bandwidth (Ma)', fontsize=11)
    ax.set_ylabel('alpha_data (generation)', fontsize=11)
    # Title intentionally omitted — caption supplied by build_cg_manuscript.js

    for i in range(len(alphas)):
        for j in range(len(bws)):
            v = grid[i, j]
            color = 'white' if im.norm(v) < 0.55 else 'black'
            sd = summaries[i][j]['sd']
            ax.text(j, i, f'{v:.4f}\n± {sd:.4f}', ha='center', va='center',
                    color=color, fontsize=9)

    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label('Top-1_dom (mean over seeds)', fontsize=9)
    ax.text(0, 1.04, 'KL_EM; alpha_est = 1; cell text: mean ± seed SD',
            transform=ax.transAxes, fontsize=9)

    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / 'Fig6_sensitivity_en.png', dpi=600, bbox_inches='tight')
    fig.savefig(FIGURES / 'Fig6_sensitivity_en.svg', bbox_inches='tight')
    plt.close(fig)
    print("Wrote Fig6_sensitivity_en.png + .svg")


# ----------------------------------------------------------------------------
# Fig 7 — Effect of generation concentration at fixed KDE bandwidth
# ----------------------------------------------------------------------------

def fig_alpha_effect_en(data=None):
    data = load_table2() if data is None else data
    bw = 12.0
    cells = {float(c['alpha_data']): c for c in data['cells'] if float(c['bw']) == bw}
    alphas = sorted(float(a) for a in data['config']['alpha_data'])
    if set(cells) != set(alphas):
        raise SystemExit('table2.json must contain every alpha_data at bw=12 Ma for Fig7.')

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.4), dpi=300)
    colors = {'KL_EM': '#0072B2', 'SIMPLEX_LS': '#D55E00'}
    markers = {'KL_EM': 'o', 'SIMPLEX_LS': 's'}
    for ax, metric, ylabel in zip(axes, ('Top1_dom', 'MAE'), ('Top-1_dom', 'MAE')):
        for method in ('KL_EM', 'SIMPLEX_LS'):
            summaries = [cells[a]['methods'][method][metric] for a in alphas]
            ax.errorbar(alphas, [s['mean'] for s in summaries],
                        yerr=[s['sd'] for s in summaries], label=method,
                        color=colors[method], marker=markers[method],
                        lw=1.6, ms=5, capsize=4)
        ax.set_xticks(alphas)
        ax.set_xticklabels([f'{a:g}' for a in alphas])
        ax.set_xlabel('alpha_data (generation)', fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.grid(alpha=0.25)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    axes[0].legend(fontsize=9, framealpha=0.9)
    fig.text(0.5, 0.99, 'KDE bandwidth = 12 Ma; alpha_est = 1; error bars: seed SD',
             ha='center', va='top', fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / 'Fig7_alpha_effect_en.png', dpi=600, bbox_inches='tight')
    fig.savefig(FIGURES / 'Fig7_alpha_effect_en.svg', bbox_inches='tight')
    plt.close(fig)
    print("Wrote Fig7_alpha_effect_en.png + .svg")


if __name__ == "__main__":
    table2 = load_table2()
    fig_sources_en()
    fig_sensitivity_en(table2)
    fig_alpha_effect_en(table2)
    print("\nAll three English figures ready (Fig5/6/7).")
