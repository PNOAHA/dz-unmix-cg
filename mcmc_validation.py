# -*- coding: utf-8 -*-
"""
MCMC comparison with exact grain-level posterior samples.

Compare KDE KL-EM point estimates with posterior means, medians, and
componentwise 95% equal-tailed intervals. Posterior predictive checks compare
KDE envelopes from simulated grains with the observed KDE.

Model (exact grain-level likelihood, without KDE discretization):
  Likelihood p(ages | w) = Π_i Σ_k w_k φ_k(a_i), φ_k = N(μ_k, σ_k).
  Prior w ~ Dirichlet(alpha_post), alpha_post = 1.0.
  Posterior p(w | ages) ∝ likelihood × prior.

Use additive-log-ratio coordinates z ∈ R^{K-1}, w = alr⁻¹(z).
The Jacobian |∂w/∂z| = Π_k w_k gives the target
  log π(z) = Σ_i log Σ_k w_k φ_k(a_i) + α Σ_k log w_k + const.
Random-walk Metropolis adapts its step size during burn-in toward acceptance
~0.3. Four independent chains support split R̂ diagnostics. Uses NumPy.

Outputs:
  mcmc_validation_results.json
  figures/Fig_MCMC_validation.png/.svg (four samples, posterior and PPC panels)
Run: python mcmc_validation.py
Author: Lujia Pan — 2026-08-06
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

from dz_unmixing_experiment import (
    ALPHA_EST, DEFAULT_SOURCES, T_GRID,
    kde_density, build_source_endmembers, supervised_unmix,
)
from case_study_demo import LITERATURE_SAMPLES, DATA_DIR, load_zircon_csv

rcParams['font.family'] = ['DejaVu Sans']
rcParams['axes.unicode_minus'] = False
rcParams['svg.fonttype'] = 'none'

ROOT = Path(__file__).resolve().parent
ALPHA_POST = 1.0     # Dirichlet prior for the exact grain-level posterior.
N_CHAINS = 4
N_STEPS = 30_000     # Total steps per chain
N_BURN = 5_000
THIN = 5
PPC_DRAWS = 200

# Colorblind-safe Okabe–Ito palette
SRC_COLORS = ['#D55E00', '#0072B2', '#009E73']
SRC_NAMES = ['S1 magmatic belt', 'S2 CAOB', 'S3 craton']


# ----------------------------------------------------------------------------
# Exact grain-level log likelihood
# ----------------------------------------------------------------------------

def source_pdf_matrix(ages: np.ndarray) -> np.ndarray:
    """phi (n_grains, K): Gaussian source density evaluated for each grain."""
    mu = np.array([s.mean_age for s in DEFAULT_SOURCES])
    sig = np.array([s.sigma for s in DEFAULT_SOURCES])
    z = (ages[:, None] - mu[None, :]) / sig[None, :]
    return np.exp(-0.5 * z * z) / (sig[None, :] * np.sqrt(2.0 * np.pi))


def make_log_target(ages: np.ndarray, alpha: float = ALPHA_POST):
    """Return the log target in z-space, including the prior and alr Jacobian."""
    phi = source_pdf_matrix(ages)          # (n, K)

    def log_target(z: np.ndarray) -> float:
        # w = alr^{-1}(z)
        logits = np.append(z, 0.0)
        ez = np.exp(logits - logits.max())
        w = ez / ez.sum()
        mix = phi @ w                       # (n,)
        if np.any(mix <= 0):
            return -np.inf
        # Dirichlet(alpha) contributes (alpha-1)*sum(log w); the alr
        # Jacobian prod(w_k) adds sum(log w), giving alpha*sum(log w).
        return float(np.sum(np.log(mix)) + alpha * np.sum(np.log(w + 1e-300)))

    return log_target


def z_to_w(z: np.ndarray) -> np.ndarray:
    logits = np.append(z, 0.0)
    ez = np.exp(logits - logits.max())
    return ez / ez.sum()


# ----------------------------------------------------------------------------
# Random-walk Metropolis with step-size adaptation during burn-in
# ----------------------------------------------------------------------------

def run_chain(log_target, z0: np.ndarray, n_steps: int, n_burn: int,
              rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Return (samples_z after burn-in, acceptance_rate_post_burn)."""
    d = len(z0)
    z = z0.copy()
    lp = log_target(z)
    scale = 0.3
    kept = []
    n_acc_post = 0
    n_post = 0
    for t in range(n_steps):
        prop = z + rng.normal(0.0, scale, size=d)
        lp_prop = log_target(prop)
        if np.log(rng.uniform()) < lp_prop - lp:
            z, lp = prop, lp_prop
            acc = True
        else:
            acc = False
        if t < n_burn:
            # Robbins–Monro step-size adaptation toward acceptance 0.3
            scale *= np.exp((1.0 if acc else -0.43) * 0.6 / np.sqrt(t / 50.0 + 1.0) * 0.05)
            scale = float(np.clip(scale, 1e-3, 5.0))
        else:
            n_post += 1
            n_acc_post += int(acc)
            kept.append(z.copy())
    return np.array(kept), (n_acc_post / max(n_post, 1))


def split_rhat(chains: np.ndarray) -> np.ndarray:
    """Split R̂ (Gelman–Rubin). chains: (n_chains, n_draws, dim) → (dim,)"""
    n_c, n_d, dim = chains.shape
    half = n_d // 2
    segs = np.concatenate([chains[:, :half, :], chains[:, half:2 * half, :]], axis=0)
    m, n = segs.shape[0], segs.shape[1]
    seg_means = segs.mean(axis=1)                     # (m, dim)
    seg_vars = segs.var(axis=1, ddof=1)               # (m, dim)
    B = n * seg_means.var(axis=0, ddof=1)
    Wv = seg_vars.mean(axis=0)
    var_hat = (n - 1) / n * Wv + B / n
    return np.sqrt(var_hat / (Wv + 1e-300))


def effective_sample_size(chains: np.ndarray) -> np.ndarray:
    """Autocorrelation ESS using split chains and initial positive paired sums.

    Includes between-chain variance, so poorly mixed chains reduce the estimate.
    This is a conventional ESS estimate, not rank-normalized bulk/tail ESS.
    """
    half = chains.shape[1] // 2
    if half < 3:
        return np.full(chains.shape[-1], np.nan)
    split = np.concatenate([chains[:, :half], chains[:, half:2 * half]], axis=0)
    m, n, dim = split.shape
    centered = split - split.mean(axis=1, keepdims=True)
    fft = np.fft.rfft(centered, n=2 * n, axis=1)
    acov = np.fft.irfft(fft * fft.conj(), n=2 * n, axis=1)[:, :n].real / n
    within = split.var(axis=1, ddof=1).mean(axis=0)
    variance = (n - 1) / n * within + split.mean(axis=1).var(axis=0, ddof=1)
    rho = 1 - (within[None, :] - acov.mean(axis=0)) / np.maximum(variance, 1e-300)
    rho[0] = 1.0
    result = np.empty(dim)
    for k in range(dim):
        previous = np.inf
        pair_sum = 0.0
        for lag in range(0, n - 1, 2):
            pair = rho[lag, k] + rho[lag + 1, k]
            if pair <= 0:
                break
            previous = min(previous, pair)
            pair_sum += previous
        tau = max(1.0, -1 + 2 * pair_sum)
        result[k] = min(m * n, m * n / tau)
    return result


# ----------------------------------------------------------------------------
# Complete analysis of one sample
# ----------------------------------------------------------------------------

def analyse_sample(cfg: dict, seed: int = 20260806, *, quick: bool = False) -> dict:
    path = DATA_DIR / f"{cfg['name']}.csv"
    ages, _ = load_zircon_csv(path)
    n = len(ages)
    log_target = make_log_target(ages, ALPHA_POST)
    rng = np.random.default_rng(seed)
    n_steps, n_burn, thin = (1200, 400, 2) if quick else (N_STEPS, N_BURN, THIN)
    ppc_draws = 12 if quick else PPC_DRAWS

    # --- Pipeline KL-EM point estimate, using the normalized KDE objective ---
    H = build_source_endmembers()
    x = kde_density(ages).reshape(1, -1)
    w_map = supervised_unmix(x, H, alpha=ALPHA_EST, n_grains=n)[0]

    # --- MCMC: four chains with overdispersed initial values ---
    chains = []
    accs = []
    for c in range(N_CHAINS):
        w_init = rng.dirichlet(np.full(3, 1.0))
        z0 = np.log(w_init[:2] + 1e-12) - np.log(w_init[2] + 1e-12)
        zs, acc = run_chain(log_target, z0, n_steps, n_burn, rng)
        chains.append(zs[::thin])
        accs.append(acc)
    chains = np.array(chains)                          # (C, D, 2)
    rhat_z = split_rhat(chains)

    # z → w
    flat_z = chains.reshape(-1, 2)
    W_post = np.array([z_to_w(z) for z in flat_z])     # (draws, 3)
    weight_chains = W_post.reshape(chains.shape[0], chains.shape[1], 3)

    q = np.percentile(W_post, [2.5, 50.0, 97.5], axis=0)
    ci_lo, med, ci_hi = q[0], q[1], q[2]
    mean = W_post.mean(axis=0)

    # --- PPC: posterior draws → simulated grains → KDE envelope ---
    idx = rng.choice(len(W_post), size=ppc_draws, replace=False)
    kdes = np.empty((ppc_draws, len(T_GRID)))
    mu = np.array([s.mean_age for s in DEFAULT_SOURCES])
    sig = np.array([s.sigma for s in DEFAULT_SOURCES])
    for i, wi in enumerate(W_post[idx]):
        counts = rng.multinomial(n, wi)
        sim = np.concatenate([
            rng.normal(mu[k], sig[k], size=c) for k, c in enumerate(counts)
        ])
        sim = np.clip(sim, T_GRID[0], T_GRID[-1])
        kdes[i] = kde_density(sim)
    ppc_lo, ppc_hi = np.percentile(kdes, [5.0, 95.0], axis=0)
    obs_kde = kde_density(ages)
    # Fraction of grid points with observed KDE inside the 90% envelope
    cover = float(np.mean((obs_kde >= ppc_lo) & (obs_kde <= ppc_hi)))

    return {
        "name": cfg["name"],
        "label_en": cfg.get("label_en", cfg["name"].replace("_", " ")),
        "n_grains": int(n),
        "true_w": [float(v) for v in cfg["weights"]],
        "map_pipeline": [float(v) for v in w_map],
        "point_estimate": [float(v) for v in w_map],
        "posterior_mean": [float(v) for v in mean],
        "posterior_median": [float(v) for v in med],
        "ci95_lo": [float(v) for v in ci_lo],
        "ci95_hi": [float(v) for v in ci_hi],
        "rhat_z": [float(v) for v in rhat_z],
        "rhat_weights": split_rhat(weight_chains).tolist(),
        "ess_weights": effective_sample_size(weight_chains).tolist(),
        "acceptance": [float(a) for a in accs],
        "ppc_coverage_90pct_band": cover,
        "ppc_coverage_note": "Fraction of analysis-grid points whose observed KDE lies inside the pointwise 90% posterior predictive band; not a nominal frequentist coverage test.",
        "posterior_probability_w1_gt_w2": float(np.mean(W_post[:, 0] > W_post[:, 1])),
        "_W_post": W_post,      # Plotting only; excluded from JSON
        "_ppc": (ppc_lo, ppc_hi, obs_kde),
    }


# ----------------------------------------------------------------------------
# Figure: four samples × [weight posterior | PPC]
# ----------------------------------------------------------------------------

def plot_figure(results: list[dict],
                fig_path: Path = ROOT / "figures" / "Fig_MCMC_validation.png") -> Path:
    fig, axes = plt.subplots(len(results), 2, figsize=(7.48, 2.25 * len(results)),
                             dpi=140, gridspec_kw={"width_ratios": [1.0, 1.5]})
    if len(results) == 1:
        axes = axes[None, :]

    for i, r in enumerate(results):
        W_post = r["_W_post"]
        # ---- left: violin of posterior + markers ----
        ax = axes[i, 0]
        parts = ax.violinplot([W_post[:, k] for k in range(3)], positions=[0, 1, 2],
                              widths=0.7, showextrema=False)
        for k, pc in enumerate(parts['bodies']):
            pc.set_facecolor(SRC_COLORS[k])
            pc.set_alpha(0.35)
        for k in range(3):
            ax.plot([k - 0.28, k + 0.28], [r["ci95_lo"][k]] * 2, color=SRC_COLORS[k], lw=1.2)
            ax.plot([k - 0.28, k + 0.28], [r["ci95_hi"][k]] * 2, color=SRC_COLORS[k], lw=1.2)
            ax.plot(k, r["map_pipeline"][k], marker='D', ms=7, color=SRC_COLORS[k],
                    mec='black', mew=0.8, zorder=5,
                    label='Pipeline KL-EM' if k == 0 else None)
            ax.plot(k, r["posterior_mean"][k], marker='_', ms=16, color='black',
                    zorder=4, label='Posterior mean' if k == 0 else None)
            ax.plot(k, r["true_w"][k], marker='*', ms=11, color='#F0E442',
                    mec='black', mew=0.6, zorder=6,
                    label='Target weight' if k == 0 else None)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([n.replace(' ', '\n', 1) for n in SRC_NAMES], fontsize=8.5)
        ax.set_ylim(0, 1)
        ax.set_ylabel('Mixing weight')
        # Panel titles show scenario and grain count; convergence diagnostics
        # are reported in JSON and must be checked after the full run.
        ax.set_title(f"{r['label_en']}\n(n = {r['n_grains']})",
                     fontsize=9.5, loc='left')
        if i == 0:
            ax.legend(loc='upper right', fontsize=8, frameon=False)
        ax.grid(axis='y', alpha=0.25)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # ---- right: PPC ----
        ax2 = axes[i, 1]
        ppc_lo, ppc_hi, obs = r["_ppc"]
        ax2.fill_between(T_GRID, ppc_lo, ppc_hi, color='#999999', alpha=0.45,
                         label='PPC 90% band', lw=0)
        ax2.plot(T_GRID, obs, color='black', lw=1.6, label='Observed KDE')
        ax2.set_xlim(50, 2500)
        ax2.set_xlabel('U–Pb age (Ma)')
        ax2.set_ylabel('Density (Ma$^{-1}$)')
        ax2.set_title(f"PPC coverage = {r['ppc_coverage_90pct_band'] * 100:.0f}%",
                      fontsize=10, loc='left')
        if i == 0:
            ax2.legend(loc='upper right', fontsize=8, frameon=False)
        ax2.grid(alpha=0.25)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)

    # The manuscript caption provides the overall title.
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=400, bbox_inches='tight')
    fig.savefig(fig_path.with_suffix('.svg'), bbox_inches='tight')
    plt.close(fig)
    return fig_path


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Compare KDE-KL estimates and grain-level posterior summaries.")
    parser.add_argument("--quick", action="store_true", help="Smoke test only: 1200 steps/chain, 400 burn-in, 12 PPC draws.")
    parser.add_argument("--output-dir", type=Path,
                        help="Directory for JSON and figures (default: repository root, or quick_outputs/mcmc with --quick).")
    args = parser.parse_args()
    args.output_dir = args.output_dir or (ROOT / "quick_outputs" / "mcmc" if args.quick else ROOT)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 64)
    print(f"R2 revision — MCMC comparison (alpha_est = {ALPHA_EST:.2f}, "
          f"alpha_post = {ALPHA_POST:.2f})")
    print("=" * 64)

    results = []
    for cfg in LITERATURE_SAMPLES:
        print(f"\n[{cfg['name']}]  sampling {N_CHAINS} x {1200 if args.quick else N_STEPS} ...")
        r = analyse_sample(cfg, quick=args.quick)
        results.append(r)
        print(f"  acceptance = {[f'{a:.2f}' for a in r['acceptance']]}  "
              f"max R-hat = {max(r['rhat_z']):.4f}")
        for k in range(3):
            print(f"  {SRC_NAMES[k]:<10s} KL-EM={r['map_pipeline'][k]:.3f}  "
                  f"post mean={r['posterior_mean'][k]:.3f}  "
                  f"95% CI=[{r['ci95_lo'][k]:.3f}, {r['ci95_hi'][k]:.3f}]")
        print(f"  PPC coverage = {r['ppc_coverage_90pct_band'] * 100:.0f}%  |  "
              f"minimum weight ESS = {min(r['ess_weights']):.0f}")

    fig = plot_figure(results, args.output_dir / "figures" / "Fig_MCMC_validation.png")
    print(f"\nWrote {fig}")

    out = [{k: v for k, v in r.items() if not k.startswith('_')} for r in results]
    out_path = args.output_dir / "mcmc_validation_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "experiment": "R2-revision-MCMC-validation",
            "date": "2026-11-02",
            "alpha_est": ALPHA_EST,
            "alpha_post": ALPHA_POST,
            "point_estimator": "KDE KL-EM with fixed components",
            "quick": args.quick,
            "note": "Four semi-synthetic scenarios; KDE-KL point estimates and exact grain-level posterior summaries use different objectives. Smoke-test diagnostics are not production convergence evidence.",
            "ess_method": "split-chain autocorrelation ESS, initial positive monotone paired sums (not rank-normalized)",
            "n_chains": N_CHAINS, "n_steps": 1200 if args.quick else N_STEPS,
            "n_burn": 400 if args.quick else N_BURN, "thin": 2 if args.quick else THIN,
            "ppc_draws": 12 if args.quick else PPC_DRAWS,
            "likelihood": "exact grain-level Gaussian mixture (not KDE-discretized)",
            "samples": out,
        }, f, ensure_ascii=False, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
