# -*- coding: utf-8 -*-
"""
QN2025106 指标 #4 应用研究 — NE 亚 K1 锆石 case study demo
=========================================================

把指标 #3 验证过的 supervised NMF 解混流程,推广到 4 个 NE 亚白垩纪盆地的
"literature-grounded" 锆石样品,演示模型在真实地质语境下能否复现文献的源区解释.

诚实声明:本 demo 中的样品**不是实测数据**,而是按文献描述(Wang 2016 / Guo 2018 /
Meng 2024 等)的源区比例参数化合成的样品.它验证的是「假如样品分布像文献描述,模型
能否给出与文献一致的解释」.用户日后用实测 CSV 替换 case_study_data/*.csv 即可,
demo 流程一字不改.

工作流:
  1. generate_literature_csvs()   — 按 4 个文献样品的配置生成 CSV 到 case_study_data/
  2. load_zircon_csv(path)        — 通用 CSV 接入接口,日后接实测数据用同一函数
  3. case_study_run()             — 主流程:载入 → KDE → supervised NMF 解混 → 报告
  4. plot_case_study_figure()     — 出 1 张多面板大图供 docx 嵌入

输出:
  case_study_data/*.csv           — 4 个样品(每行一个锆石年龄, Ma)
  case_study_results.json         — 每样品的 KDE + 真权重 + 预测权重 + 解释一致性
  figures/Fig_CS_overview_en.png/.svg — 4 场景综合图(KDE + 权重对比, 稿件 Fig. 9)

跑法:
  python qn2025106_cli.py case-study
  # 或:python case_study_demo.py

作者: 潘路加 — 2026-05-12
"""

import csv
import json
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

from dz_unmixing_experiment import (
    DEFAULT_SOURCES, T_GRID,
    generate_sample, kde_density,
    build_source_endmembers, supervised_unmix,
)

rcParams['font.family'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False
rcParams['svg.fonttype'] = 'none'

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "case_study_data"
DATA_DIR.mkdir(exist_ok=True)


# ----------------------------------------------------------------------------
# 4 个文献样品的配置 — 基于公开文献的源区比例描述
# ----------------------------------------------------------------------------
# weights 顺序对应 DEFAULT_SOURCES: (S1 弧岩浆 130Ma, S2 CAOB 280Ma, S3 NCC 1900Ma)
# 说明字段提供文献来源 + 解释依据,装 docx 报告时直接引用
# n_grains = 200 是 NE 亚 K1 锆石实测样品的典型颗粒数 (文献统计 100-300 颗)

# R1 revision (2026-08): 引文按稿件 §6.3 修正映射(原 lit_source 期刊名有误且引文错位——
# Guo 2018 是二连文章/Feng&Graham 2023 是松辽文章/Meng 2024 是海拉尔文章);
# 第四样本改述为合成对照端元(无文献锚点), label_en 供英文稿件图用.
LITERATURE_SAMPLES = [
    {
        "name":        "Songliao_Yingcheng_K1",
        "label":       "松辽营城组 (K1)",
        "label_en":    "Songliao Yingcheng K1",
        "weights":     (0.70, 0.20, 0.10),
        "n_grains":    200,
        "noise_pct":   0.05,
        "seed":        1001,
        "lit_source":  "Wang et al. 2016 Earth-Sci. Rev.; Wang et al. 2022 Natl. Sci. Rev.; Feng & Graham 2023 Geosci. Front.",
        "interpretation": (
            "K1 弧岩浆活动强盛期,大兴安岭东缘火山弧 (~130 Ma) 是主要碎屑供应源 (~70%); "
            "副源为 CAOB 古生代基底 (~20%) 与少量克拉通古老物源 (~10%)."
        ),
    },
    {
        "name":        "Hailar_Damoguaihe_K1",
        "label":       "海拉尔大磨拐河组 (K1)",
        "label_en":    "Hailar Damoguaihe K1",
        "weights":     (0.60, 0.30, 0.10),
        "n_grains":    250,
        "noise_pct":   0.05,
        "seed":        2002,
        "lit_source":  "A et al. 2013 Cretac. Res.; Meng et al. 2024 PLoS ONE",
        "interpretation": (
            "海拉尔实测锆石谱以大兴安岭弧岩浆为主源、CAOB 古生代基底为次 (A 2013; Meng 2024); "
            "S3 少量克拉通分量为覆盖权重单纯形而设, 非实测(实测谱无前寒武纪组分)."
        ),
    },
    {
        "name":        "Erlian_Bayanhua_K1",
        "label":       "二连巴音花组 (K1)",
        "label_en":    "Erlian Bayanhua K1",
        "weights":     (0.40, 0.40, 0.20),
        "n_grains":    180,
        "noise_pct":   0.05,
        "seed":        3003,
        "lit_source":  "Meng et al. 2003 Basin Res.; Guo et al. 2018 J. Asian Earth Sci.; Yu et al. 2025 J. Earth Sci.",
        "interpretation": (
            "二连盆地距 CAOB 古生代基底更近,中生代弧 (~40%) 与古生代基底 (~40%) 几乎平分, "
            "加 ~20% 克拉通贡献; 注意 Yu et al. 2025 实测西二连谱以 CAOB 250–270 Ma 为主峰, "
            "校准标签本身在此区间有不确定性(稿件 §6.3)."
        ),
    },
    {
        "name":        "Craton_dominated_K1_synthetic",
        "label":       "克拉通主导合成端元 (K1)",
        "label_en":    "Craton-dominated K1 (synthetic)",
        "weights":     (0.10, 0.30, 0.60),
        "n_grains":    220,
        "noise_pct":   0.05,
        "seed":        4004,
        "lit_source":  "synthetic end-member (no literature anchor)",
        "interpretation": (
            "为覆盖 S3 主导权重区构造的合成对照端元 — 对应'近克拉通基底、远弧'的几何预期, "
            "不锚定任何实测盆地(稿件 §6.1/D5 口径)."
        ),
    },
]


# ----------------------------------------------------------------------------
# CSV I/O 接口 — 日后接实测数据用同一函数
# ----------------------------------------------------------------------------

def write_zircon_csv(ages: np.ndarray, filename: Path, sample_name: str, metadata: dict) -> None:
    """
    把锆石年龄数组写到标准 CSV 文件.
    Format:
        # sample_name: <name>
        # 任意 metadata 行 (以 # 开头)
        age_Ma
        <values>
    """
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"# sample_name: {sample_name}\n")
        for k, v in metadata.items():
            f.write(f"# {k}: {v}\n")
        f.write("age_Ma\n")
        for a in ages:
            f.write(f"{a:.3f}\n")


def load_zircon_csv(filename: Path) -> tuple[np.ndarray, dict]:
    """
    通用 CSV 接入接口. 读 # 开头的 metadata 与 age_Ma 列.
    返回 (ages_array, metadata_dict).
    支持用户直接替换为真实数据 CSV — 流程不变.
    """
    metadata = {}
    ages = []
    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                # parse "# key: value"
                kv = line.lstrip("#").strip()
                if ":" in kv:
                    k, v = kv.split(":", 1)
                    metadata[k.strip()] = v.strip()
            elif line.lower() == "age_ma":
                continue   # column header
            else:
                try:
                    ages.append(float(line))
                except ValueError:
                    pass
    return np.array(ages, dtype=float), metadata


# ----------------------------------------------------------------------------
# 生成 4 个 CSV 文件 (若不存在则生成)
# ----------------------------------------------------------------------------

def generate_literature_csvs(force: bool = False) -> list[Path]:
    """按 LITERATURE_SAMPLES 配置生成 CSV 到 case_study_data/."""
    paths = []
    for cfg in LITERATURE_SAMPLES:
        path = DATA_DIR / f"{cfg['name']}.csv"
        paths.append(path)
        if path.exists() and not force:
            continue
        rng = np.random.default_rng(cfg["seed"])
        ages = generate_sample(
            weights=np.array(cfg["weights"], dtype=float),
            n_grains_range=(cfg["n_grains"], cfg["n_grains"] + 1),
            noise_pct=cfg["noise_pct"],
            rng=rng,
        )
        meta = {
            "label":            cfg["label"],
            "lit_source":       cfg["lit_source"],
            "true_w_S1_arc":    f"{cfg['weights'][0]:.2f}",
            "true_w_S2_CAOB":   f"{cfg['weights'][1]:.2f}",
            "true_w_S3_NCC":    f"{cfg['weights'][2]:.2f}",
            "n_grains":         len(ages),
            "noise_pct":        cfg["noise_pct"],
            "seed":             cfg["seed"],
            "note":             "semi-synthetic scenario; three basin scenarios literature-calibrated per manuscript Section 6.3, fourth is a synthetic end-member (R1 revision 2026-08)",
        }
        write_zircon_csv(ages, path, sample_name=cfg["name"], metadata=meta)
    return paths


# ----------------------------------------------------------------------------
# Case study 主流程
# ----------------------------------------------------------------------------

def case_study_run() -> dict:
    """读 4 个 CSV,跑 supervised NMF 解混,与文献预期对比"""
    paths = generate_literature_csvs(force=False)
    H = build_source_endmembers()

    results = []
    for cfg, path in zip(LITERATURE_SAMPLES, paths):
        ages, meta = load_zircon_csv(path)
        x = kde_density(ages).reshape(1, -1)
        # R1 revision: MAP 估计器(Dirichlet α=0.5 先验), 与稿件 Table 3 口径一致
        pred_w = supervised_unmix(x, H, alpha=0.5, n_grains=len(ages))[0]
        true_w = np.array(cfg["weights"], dtype=float)

        argmax_true = int(np.argmax(true_w))
        argmax_pred = int(np.argmax(pred_w))
        top1_match = (argmax_true == argmax_pred)
        weight_diff_per_source = np.abs(true_w - pred_w)
        weight_mae = float(weight_diff_per_source.mean())

        results.append({
            "name":      cfg["name"],
            "label":     cfg["label"],
            "lit_source": cfg["lit_source"],
            "interpretation": cfg["interpretation"],
            "n_grains":  len(ages),
            "true_w":    {"S1_arc": float(true_w[0]), "S2_CAOB": float(true_w[1]), "S3_NCC": float(true_w[2])},
            "pred_w":    {"S1_arc": float(pred_w[0]), "S2_CAOB": float(pred_w[1]), "S3_NCC": float(pred_w[2])},
            "weight_MAE": weight_mae,
            "argmax_true_source": ["S1_arc", "S2_CAOB", "S3_NCC"][argmax_true],
            "argmax_pred_source": ["S1_arc", "S2_CAOB", "S3_NCC"][argmax_pred],
            "top1_match": bool(top1_match),
        })

    # Aggregate
    n = len(results)
    top1_acc = sum(r["top1_match"] for r in results) / n
    weight_mae_overall = float(np.mean([r["weight_MAE"] for r in results]))

    summary = {
        "experiment":          "QN2025106-IND4-CaseStudy-NEAsia-K1",
        "date":                "2026-08-06 (R1 revision: MAP estimator, alpha=0.5)",
        "estimator":           "supervised MAP (Dirichlet prior, alpha=0.5)",
        "n_samples":           n,
        "samples":             results,
        "overall_top1_match":  top1_acc,
        "overall_weight_MAE":  weight_mae_overall,
        "data_provenance":     "literature-grounded synthetic per Wang 2016 / Guo 2018 / Meng 2024 etc.",
        "note":                "User may replace case_study_data/*.csv with real measured zircon data; pipeline unchanged.",
    }
    return summary


# ----------------------------------------------------------------------------
# Multi-panel figure
# ----------------------------------------------------------------------------

def plot_case_study_figure(summary: dict, fig_path: Path = ROOT / "figures" / "Fig_CS_overview_en.png") -> Path:
    """R1 revision: 英文期刊版(稿件新 Fig. 8) — 4 行 2 列, 左 KDE+endmember, 右 target vs MAP.
    无总标题(caption 在稿件里), serif 字体, Okabe-Ito 色板."""
    from matplotlib import rcParams as _rc
    _rc['font.family'] = 'serif'
    _rc['font.serif'] = ['DejaVu Serif', 'Liberation Serif', 'Times New Roman']
    fig, axes = plt.subplots(4, 2, figsize=(7.48, 7.8), dpi=400,
                             gridspec_kw={"width_ratios": [1.6, 1.0]})
    H = build_source_endmembers()
    src_colors = ['#D55E00', '#0072B2', '#009E73']   # Okabe-Ito

    for i, r in enumerate(summary["samples"]):
        cfg = LITERATURE_SAMPLES[i]
        path = DATA_DIR / f"{cfg['name']}.csv"
        ages, _ = load_zircon_csv(path)
        d = kde_density(ages)

        # ---- left: KDE + endmembers ----
        ax = axes[i, 0]
        for h, c, lbl in zip(H, src_colors, ['S1 arc', 'S2 CAOB', 'S3 craton']):
            ax.fill_between(T_GRID, 0, h * d.max() / h.max() * 0.4,
                            color=c, alpha=0.15, zorder=1,
                            label=lbl if i == 0 else None)
        ax.plot(T_GRID, d, color='black', lw=1.8, zorder=3,
                label='Sample KDE' if i == 0 else None)
        if i == 3:
            ax.set_xlabel('U–Pb age (Ma)')
        ax.set_ylabel('Density (Ma$^{-1}$)')
        ax.set_xlim(50, 2500)
        ax.set_title(f"{cfg['label_en']}  (n = {r['n_grains']})",
                     fontsize=10, loc='left')
        if i == 0:
            ax.legend(loc='upper right', fontsize=8, frameon=False, ncol=2)
        ax.grid(alpha=0.25)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # ---- right: weights bar chart ----
        ax2 = axes[i, 1]
        x = np.arange(3)
        bar_w = 0.36
        true_w = np.array([r["true_w"]["S1_arc"], r["true_w"]["S2_CAOB"], r["true_w"]["S3_NCC"]])
        pred_w = np.array([r["pred_w"]["S1_arc"], r["pred_w"]["S2_CAOB"], r["pred_w"]["S3_NCC"]])
        b1 = ax2.bar(x - bar_w/2, true_w, bar_w, color=src_colors, alpha=0.40,
                     label='Target' if i == 0 else None, edgecolor='black', linewidth=0.5)
        b2 = ax2.bar(x + bar_w/2, pred_w, bar_w, color=src_colors, alpha=1.0,
                     label='MAP prediction' if i == 0 else None, edgecolor='black', linewidth=0.6)
        ax2.set_xticks(x)
        ax2.set_xticklabels(['S1', 'S2', 'S3'])
        ax2.set_ylim(0, 1.0)
        ax2.set_ylabel('Mixing weight')
        match = "match" if r["top1_match"] else "mismatch"
        ax2.set_title(f"Dominant source: {match};  MAE = {r['weight_MAE']:.3f}",
                      fontsize=10, loc='left')
        if i == 0:
            ax2.legend(loc='upper right', fontsize=8, frameon=False)
        ax2.grid(axis='y', alpha=0.3)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        for bb, v in zip(b1, true_w):
            ax2.text(bb.get_x() + bb.get_width()/2, v + 0.018,
                     f'{v:.2f}', ha='center', fontsize=7.5, color='#555555')
        for bb, v in zip(b2, pred_w):
            ax2.text(bb.get_x() + bb.get_width()/2, v + 0.018,
                     f'{v:.2f}', ha='center', fontsize=7.5, fontweight='bold')

    fig.tight_layout()
    fig.savefig(fig_path, dpi=400, bbox_inches='tight')
    svg_path = fig_path.with_suffix('.svg')
    fig.savefig(svg_path, bbox_inches='tight')
    plt.close(fig)
    return fig_path


# ----------------------------------------------------------------------------
# CLI 入口
# ----------------------------------------------------------------------------

def main():
    print("=" * 64)
    print("QN2025106 指标 #4 — NE 亚 K1 case study demo")
    print("=" * 64)

    paths = generate_literature_csvs(force=False)
    print(f"\n生成 / 复用 {len(paths)} 个 CSV:")
    for p in paths:
        print(f"  ✓ {p.name}  ({p.stat().st_size} B)")

    print("\n跑 supervised NMF 解混...")
    summary = case_study_run()

    print()
    print(f"{'样品':<28s} {'真主源':<10s} {'预测主源':<10s} {'匹配':<6s} {'权重 MAE'}")
    print("-" * 70)
    for r in summary["samples"]:
        match = "✓" if r["top1_match"] else "✗"
        print(f"{r['label']:<28s} {r['argmax_true_source']:<10s} {r['argmax_pred_source']:<10s} {match:<6s} {r['weight_MAE']:.4f}")
    print("-" * 70)
    print(f"\n整体 Top-1 match: {summary['overall_top1_match']*100:.0f}%   "
          f"权重 MAE: {summary['overall_weight_MAE']:.4f}")

    out_json = ROOT / "case_study_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n写  {out_json.name}")

    fig = plot_case_study_figure(summary)
    print(f"写  {fig.name}  +  {fig.with_suffix('.svg').name}")

    return summary


if __name__ == "__main__":
    main()
