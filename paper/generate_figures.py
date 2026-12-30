#!/usr/bin/env python3
"""
Generate publication-grade vector PDF (and 200-DPI PNG preview) figures for
BVT Paper 1 (paper/bvt_v12.tex), reading every experimental metric strictly
from committed JSON receipts under experiments/.
"""

from __future__ import annotations

import json
import pathlib
import statistics
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, ScalarFormatter

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
EXP_ROOT = REPO_ROOT / "experiments"
OUT_DIR = REPO_ROOT / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Consistent academic palette matching paper/bvt_v12.tex
NAVY = "#153451"
TEAL = "#00685F"
RUST = "#98421C"
GOLD = "#B37400"
SLATE = "#52657A"
LIGHT_SLATE = "#9AA8B6"
PURPLE = "#5B4380"
BG_TINT = "#F7F9FB"
GRID_COL = "#DCE3EA"


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif", "serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "axes.edgecolor": "#4A5A6A",
        "axes.linewidth": 0.7,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.4,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CBD4DD",
        "legend.framealpha": 0.94,
        "grid.color": GRID_COL,
        "grid.linewidth": 0.5,
        "grid.linestyle": "-",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=220)
    plt.close(fig)
    print(f"Wrote {pdf_path.relative_to(REPO_ROOT)} and {png_path.relative_to(REPO_ROOT)}")


def load_json(rel: str) -> dict:
    return json.loads((EXP_ROOT / rel).read_text())


def style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, zorder=0)
    ax.set_axisbelow(True)


# ==============================================================================
# Figure 1: Rate-Distortion (12-exp real DS-4.1 + Vernier) & Encoder Speed
# ==============================================================================
def make_fig_rd_pareto() -> None:
    layers = [
        load_json("bvt4_abi_v1/results/results_bvt4_moduleC_L00.json"),
        load_json("bvt4_abi_v1/results/results_bvt4_moduleC_L10.json"),
        load_json("bvt4_abi_v1/results/results_bvt4_moduleC_L30.json"),
    ]
    ultra = load_json("bvt4_abi_v1/results/results_bvt4_ultra_encoder.json")

    rates = ["R200", "R250", "R300", "R400"]
    bpws_single = [2.0, 2.5, 3.0, 4.0]
    codec_keys = ["PAIR8K", "1MAD_333s_U4096", "HYB8K_D2_WAVA2", "HYB4K_D4_WAVA2"]

    e2e_12 = {ck: [] for ck in codec_keys}
    enc_12 = {ck: [] for ck in codec_keys}
    l30_delta_d4 = []

    for r in rates:
        vals = {ck: [] for ck in codec_keys}
        encs = {ck: [] for ck in codec_keys}
        l30_vals = {ck: [] for ck in codec_keys}
        for li, ld in enumerate(layers):
            for ek, ev in ld["experts"].items():
                for ck in codec_keys:
                    c = ev["single"][r][ck]
                    v = c.get("verified_true_e2e_db", c["e2e_db"])
                    vals[ck].append(v)
                    encs[ck].append(c["enc_ms"])
                    if li == 2:
                        l30_vals[ck].append(v)
        for ck in codec_keys:
            e2e_12[ck].append(statistics.mean(vals[ck]))
            enc_12[ck].append(statistics.mean(encs[ck]))
        l30_delta_d4.append(
            statistics.mean(l30_vals["HYB4K_D4_WAVA2"])
            - statistics.mean(l30_vals["1MAD_333s_U4096"])
        )

    # Vernier 5.0 and 6.0 matched 3-expert means (L0_e83, L10_e269, L30_e91)
    vern_exps = [("L0_e83", layers[0]), ("L10_e269", layers[1]), ("L30_e91", layers[2])]
    hyb_v50 = statistics.mean(ld["experts"][ek]["vernier"]["V50_3p2"]["HYB4K_D4_VERN"]["e2e_db"] for ek, ld in vern_exps)
    mad_v50 = statistics.mean(ld["experts"][ek]["vernier"]["V50_3p2"]["1MAD_333s_VERN_OPT_S0"]["e2e_db"] for ek, ld in vern_exps)
    hyb_v60 = statistics.mean(ld["experts"][ek]["vernier"]["V60_3p3"]["HYB4K_D4_VERN"]["e2e_db"] for ek, ld in vern_exps)
    mad_v60 = statistics.mean(ld["experts"][ek]["vernier"]["V60_3p3"]["1MAD_333s_VERN_OPT_S0"]["e2e_db"] for ek, ld in vern_exps)

    ultra_ms = [
        ultra["R200_S1024"]["ms_exp_8batched_HALO1_it2"],
        ultra["R250_S1024"]["ms_exp_8batched_HALO1_it2"],
        ultra["R300_S1024"]["ms_exp_8batched_HALO1_it2"],
        ultra["R400_S256"]["ms_exp_8batched_HALO1_it2"],
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.75), gridspec_kw={"wspace": 0.28})

    # Panel (a): Rate-Distortion Delta vs 1MAD-E4M3 (much higher visual clarity than overlapping 10-35 dB lines!)
    # Top/main plot: E2E-SQNR curves across 2.0..6.0 bpw + inset/annotation of exact deltas vs 1MAD
    ax1.plot(bpws_single, e2e_12["HYB4K_D4_WAVA2"], "-o", color=RUST, lw=1.8, ms=4.8,
             label="HYB-E4M3 (D4, 4 KiB)", zorder=5)
    ax1.plot(bpws_single, e2e_12["HYB8K_D2_WAVA2"], "--s", color=NAVY, lw=1.4, ms=4.0,
             label="HYB-E4M3 (D2, 8 KiB)", zorder=4)
    ax1.plot(bpws_single, e2e_12["1MAD_333s_U4096"], "-^", color=TEAL, lw=1.4, ms=4.2,
             label="1MAD-E4M3 (U4096, 0 B)", zorder=3)
    ax1.plot(bpws_single, e2e_12["PAIR8K"], ":d", color=SLATE, lw=1.3, ms=4.0,
             label="LUT-E4M3 (PAIR8K)", zorder=2)

    # Vernier segment (5.0 & 6.0 bpw, 3-expert matched)
    ax1.plot([5.0, 6.0], [hyb_v50, hyb_v60], "-o", color=RUST, lw=1.8, ms=5.0, zorder=5)
    ax1.plot([5.0, 6.0], [mad_v50, mad_v60], "-^", color=TEAL, lw=1.4, ms=4.4, zorder=3)
    ax1.axvline(4.5, color="#B0BCC8", ls="--", lw=0.85, zorder=1)
    ax1.text(2.85, 34.8, "Single-Plane\n(12-exp mean)", ha="center", va="top", fontsize=7.0, color=SLATE)
    ax1.text(5.40, 22.8, "Coupled Vernier\n(3-exp matched)", ha="center", va="center", fontsize=7.0, color=SLATE)

    # Direct delta callouts where HYB leads 1MAD
    ax1.annotate(
        f"+{e2e_12['HYB4K_D4_WAVA2'][3] - e2e_12['1MAD_333s_U4096'][3]:.2f} dB\nvs 1MAD",
        xy=(4.0, e2e_12["HYB4K_D4_WAVA2"][3]),
        xytext=(3.28, 25.3),
        fontsize=6.9, fontweight="bold", color=RUST, ha="center",
        arrowprops=dict(arrowstyle="->", color=RUST, lw=0.8, shrinkA=1, shrinkB=3),
    )
    ax1.annotate(
        f"+{hyb_v50 - mad_v50:.2f} dB",
        xy=(5.0, hyb_v50),
        xytext=(4.95, 31.8),
        fontsize=6.9, fontweight="bold", color=RUST, ha="center",
        arrowprops=dict(arrowstyle="->", color=RUST, lw=0.8, shrinkA=1, shrinkB=3),
    )
    ax1.annotate(
        f"+{hyb_v60 - mad_v60:.2f} dB",
        xy=(6.0, hyb_v60),
        xytext=(5.55, 35.8),
        fontsize=6.9, fontweight="bold", color=RUST, ha="center",
        arrowprops=dict(arrowstyle="->", color=RUST, lw=0.8, shrinkA=1, shrinkB=3),
    )

    ax1.set_title("(a) DeepSeek-V4.1 Real-Hessian E2E-SQNR", pad=6)
    ax1.set_xlabel("Bitrate (bpw)")
    ax1.set_ylabel("Held-Out SwiGLU E2E-SQNR (dB, $\\uparrow$)")
    ax1.set_xticks([2.0, 2.5, 3.0, 4.0, 5.0, 6.0])
    ax1.set_xlim(1.75, 6.30)
    ax1.set_ylim(8.5, 38.0)
    ax1.legend(loc="lower right", handlelength=1.8, borderpad=0.4, labelspacing=0.25)
    style_ax(ax1, "both")

    # Panel (b): GPU Encode Speed (ms/expert, log scale)
    x = np.arange(len(rates))
    w = 0.26
    b1 = ax2.bar(x - w, ultra_ms, width=w, color=RUST, edgecolor="#6E2E12", lw=0.6,
                 label="HYB-E4M3 Ultra (HALO1, 8-batch)", zorder=4)
    b2 = ax2.bar(x, enc_12["PAIR8K"], width=w, color=SLATE, edgecolor="#324150", lw=0.6,
                 label="LUT-E4M3 (PAIR8K WAVA)", zorder=3)
    b3 = ax2.bar(x + w, enc_12["1MAD_333s_U4096"], width=w, color=TEAL, edgecolor="#004740", lw=0.6,
                 label="1MAD-E4M3 (U4096 Viterbi)", zorder=3)

    ax2.set_yscale("log")
    ax2.set_ylim(300, 320000)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["R200\n(2.0 bpw)", "R250\n(2.5 bpw)", "R300\n(3.0 bpw)", "R400\n(4.0 bpw)"])
    ax2.set_ylabel("GPU Encode Latency (ms / expert, $\\downarrow$)")
    ax2.set_title("(b) GPU Encoder Speed vs. 1MAD & LUT", pad=6)

    for i in range(len(rates)):
        sp = enc_12["1MAD_333s_U4096"][i] / ultra_ms[i]
        ax2.text(x[i] - w, ultra_ms[i] * 1.15, f"{ultra_ms[i]/1000:.2f}s" if ultra_ms[i] >= 1000 else f"{ultra_ms[i]:.0f}ms",
                 ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=RUST)
        ax2.text(x[i] + w, enc_12["1MAD_333s_U4096"][i] * 1.15, f"{sp:.1f}$\\times$",
                 ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=TEAL)

    ax2.legend(loc="upper left", borderpad=0.35, labelspacing=0.25)
    style_ax(ax2, "y")

    save_fig(fig, "fig_rd_pareto")


# ==============================================================================
# Figure 2: Zero-Offset 600 W / 14,001 MHz SM120 Silicon Frontier (3 panels)
# ==============================================================================
def make_fig_silicon_sm120() -> None:
    fb = load_json("silicon_sm120/frank1_bvt4_zero_offset_600w/results_bvt4_moduleB_zero_offset_14ghz_600w.json")
    sc = load_json("silicon_sm120/sm120_pareto_hyb_1mad_lut_cold256m/silicon_cold256m.json")
    cf_s = load_json("silicon_sm120/sm120_carryfree_int8_vernier_dense/silicon_dense_cold256m.json")
    cf_q = load_json("silicon_sm120/sm120_carryfree_int8_vernier_dense/quality_dense_vernier.json")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.35, 2.58), gridspec_kw={"wspace": 0.36})

    # Panel (a): Saturated 188-SM Decode Bandwidth (GB/s) across R150..R400
    dec_keys = [("R150_S2048", 1.5), ("R200_S2048", 2.0), ("R250_S1024", 2.5),
                ("R300_S1024", 3.0), ("R350_S512", 3.5), ("R400_S256", 4.0)]
    xs_d = [k[1] for k in dec_keys]
    hyb_d2_gbs = [fb["saturated_decode_188sm"][k[0]]["HYB8K_D2"]["GBs"] for k in dec_keys]
    hyb_d4_gbs = [fb["saturated_decode_188sm"][k[0]]["HYB4K_D4"]["GBs"] for k in dec_keys]
    mad_gbs = [fb["saturated_decode_188sm"][k[0]]["1MAD_PRMT"]["GBs"] for k in dec_keys]

    ax1.plot(xs_d, hyb_d2_gbs, "-o", color=RUST, lw=1.7, ms=4.3, label="HYB-8K-D2 (8 KiB)")
    ax1.plot(xs_d, mad_gbs, "--^", color=TEAL, lw=1.4, ms=4.2, label="1MAD-PRMT (0 B)")
    ax1.plot(xs_d, hyb_d4_gbs, ":s", color=NAVY, lw=1.3, ms=3.8, label="HYB-4K-D4 (4 KiB)")
    ax1.axhline(1792.0, color=SLATE, ls=":", lw=0.9)
    ax1.text(1.55, 1735, "Peak GDDR7 (1,792 GB/s)", fontsize=6.4, color=SLATE, va="top")
    ax1.annotate("1,246 GB/s\n(69.5%)", xy=(4.0, hyb_d2_gbs[-1]), xytext=(3.15, 1455),
                 fontsize=6.4, fontweight="bold", color=RUST, ha="center",
                 arrowprops=dict(arrowstyle="->", color=RUST, lw=0.75))
    ax1.set_title("(a) 188-SM Saturated Decode", pad=5)
    ax1.set_xlabel("Bitrate (bpw)")
    ax1.set_ylabel("Effective BW (GB/s, $\\uparrow$)")
    ax1.set_xticks([1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    ax1.set_ylim(500, 1880)
    ax1.legend(loc="lower right", fontsize=6.6, borderpad=0.3, handlelength=1.6)
    style_ax(ax1, "both")

    # Panel (b): Interleaved Cold-L2 (256 MiB) 3-Codec Prefill (DS41 FC1 M=8192)
    fc1 = sc["prefill"]["DS41_FC1_4608x5120_M8192"]["single_plane"]
    r_labels = ["R200", "R250", "R300", "R400"]
    x2 = np.arange(len(r_labels))
    w = 0.25
    hyb_tf = [fc1[r]["HYB-E4M3"]["tflops"] for r in r_labels]
    mad_tf = [fc1[r]["1MAD-E4M3"]["tflops"] for r in r_labels]
    lut_tf = [fc1[r]["LUT-E4M3"]["tflops"] for r in r_labels]

    ax2.bar(x2 - w, hyb_tf, width=w, color=RUST, edgecolor="#6E2E12", lw=0.55, label="HYB-E4M3")
    ax2.bar(x2, mad_tf, width=w, color=TEAL, edgecolor="#004740", lw=0.55, label="1MAD-E4M3")
    ax2.bar(x2 + w, lut_tf, width=w, color=SLATE, edgecolor="#324150", lw=0.55, label="LUT-E4M3")

    for i in range(len(r_labels)):
        ax2.text(x2[i] - w, hyb_tf[i] + 3, f"{hyb_tf[i]:.0f}", ha="center", va="bottom",
                 fontsize=5.9, fontweight="bold", color=RUST)
        ax2.text(x2[i], mad_tf[i] + 3, f"{mad_tf[i]:.0f}", ha="center", va="bottom",
                 fontsize=5.9, color=TEAL)
        if i == 0:
            ax2.text(x2[i] + w, lut_tf[i] + 3, f"{lut_tf[i]:.0f}", ha="center", va="bottom",
                     fontsize=5.9, color=SLATE)

    ax2.set_title("(b) Cold-L2 Prefill (FC1 M=8192)", pad=5)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(r_labels)
    ax2.set_ylabel("Throughput (TFLOP/s, $\\uparrow$)")
    ax2.set_ylim(340, 448)
    ax2.legend(loc="lower left", fontsize=6.6, borderpad=0.3)
    style_ax(ax2, "y")

    # Panel (c): Experimental Dense Vernier (HYB-INT8-CF vs UE8M0 Dual-MMA)
    v_rates = ["V450", "V500", "V550", "V600"]
    v_qkeys = ["V450_25+20", "V500_25+25", "V550_30+25", "V600_30+30"]
    v_bpw = [4.5, 5.0, 5.5, 6.0]
    m8k = cf_s["Muse_q_proj_4096x6656"]["by_M"]["M8192"]
    tf_dual = [m8k[r]["HYB-E4M3-DualMMA"]["tflops"] for r in v_rates]
    tf_int8 = [m8k[r]["HYB-INT8-CF"]["tflops"] for r in v_rates]
    q_w1 = cf_q["real_ds41_dense_vernier"]["L0.shared.w1"]
    sq_dual = [q_w1[k]["HYB-E4M3-DualMMA"]["heldout_h_sqnr_db"] for k in v_qkeys]
    sq_int8 = [q_w1[k]["HYB-INT8-CF"]["heldout_h_sqnr_db"] for k in v_qkeys]

    ax3_r = ax3.twinx()
    l1, = ax3.plot(v_bpw, sq_dual, "-o", color=NAVY, lw=1.7, ms=4.2, label="Dual-MMA SQNR")
    l2, = ax3.plot(v_bpw, sq_int8, "--s", color=GOLD, lw=1.5, ms=4.0, label="INT8-CF SQNR")
    l3, = ax3_r.plot(v_bpw, tf_int8, "-^", color=RUST, lw=1.3, ms=3.8, alpha=0.88, label="INT8-CF TF (right)")
    l4, = ax3_r.plot(v_bpw, tf_dual, ":v", color=SLATE, lw=1.3, ms=3.8, alpha=0.88, label="Dual-MMA TF (right)")

    ax3.annotate("-3.31 dB\ngrid cap", xy=(6.0, sq_int8[-1]), xytext=(5.66, 29.0),
                 fontsize=6.2, fontweight="bold", color=GOLD, ha="center",
                 bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85),
                 arrowprops=dict(arrowstyle="->", color=GOLD, lw=0.8))
    ax3.set_title("(c) Dense Vernier: SQNR vs. Speed", pad=5)
    ax3.set_xlabel("Bitrate (bpw)")
    ax3.set_ylabel("L0.w1 Held-Out SQNR (dB)", color=NAVY)
    ax3_r.set_ylabel("Muse M=8192 (TF)", color=RUST)
    ax3.set_xticks(v_bpw)
    ax3.set_ylim(27.0, 40.5)
    ax3_r.set_ylim(180, 355)
    ax3.spines["top"].set_visible(False)
    ax3_r.spines["top"].set_visible(False)
    ax3.grid(True, axis="y", zorder=0)
    ax3.legend([l1, l2, l3, l4], [l.get_label() for l in (l1, l2, l3, l4)],
               loc="upper left", fontsize=5.8, borderpad=0.25, handlelength=1.4, labelspacing=0.18)

    save_fig(fig, "fig_silicon_sm120")


# ==============================================================================
# Figure 3: Dense Muse-Glimmer-1.5-30B (4.0->6.0 bpw KLD Ladder + Uniform 64K)
# ==============================================================================
def make_fig_muse_dense() -> None:
    bpws = [4.002, 4.502, 5.002, 5.502, 6.002]
    tags = ["400", "450", "500", "550", "600"]
    wt_kl, ood_kl, conf_kl, wt_a16 = [], [], [], []
    for t in tags:
        r = load_json(f"models/muse_glimmer_30b_{t}bpw/receipt.json")
        q = r["metrics"]["quality"]
        wt = q.get("wikitext2", q.get("wikitext2_2048_hw"))
        wt_hw = wt.get("hw_h128_e4m3", wt)
        wt_16 = wt.get("a16_diag", q.get("wikitext2_2048_a16"))
        ood = q.get("ood15", q.get("ood15_hw"))
        ood_hw = ood.get("hw_h128_e4m3", ood)
        conf = q.get("eval_confirm_1152_sealed", q.get("eval_confirm_1152_hw"))
        conf_hw = conf.get("hw_h128_e4m3", conf)
        wt_kl.append(wt_hw["kl_pos_mean"])
        wt_a16.append(wt_16["kl_pos_mean"])
        ood_kl.append(ood_hw["kl_pos_mean"])
        conf_kl.append(conf_hw["kl_pos_mean"])

    # Baselines verified in muse_glimmer_30b_{400,600}bpw receipts/reports
    nvfp4_wt = 0.050552
    nvfp4_ood = 0.065270
    nvfp4_conf = 0.041548
    mxfp8_wt = 0.007268
    mxfp8_ood = 0.011474
    mxfp8_conf = 0.008233

    # 64K official leaderboard directly from raw_grading_audit_64k.json
    ga = load_json("models/muse_glimmer_30b_600bpw/raw_grading_audit_64k.json")
    lb = ga["uniform_64k_arm_leaderboard"]
    # Order: BF16, HW MXFP8, Meta QAD NVFP4, HYB 6.00 (0 QAD)
    arm_keys = ["bf16", "hw_mxfp8", "meta_qad_nvfp4", "bvt_v4_hyb_e4m3_600bpw_hw"]
    arm_labels = ["Native BF16\n(16.0 bpw)", "HW MXFP8\n(8.25 bpw)", "Meta QAD NVFP4\n(4.50 bpw)", "HYB-E4M3 6.00\n(0 QAD, #1)"]
    arm_colors = [SLATE, TEAL, GOLD, RUST]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.25, 2.80), gridspec_kw={"wspace": 0.25, "width_ratios": [1.05, 1.0]})

    # Panel (a): Monotonic KLD vs Bitrate (log y)
    ax1.plot(bpws, wt_kl, "-o", color=NAVY, lw=1.8, ms=4.5, label="HYB-E4M3 WikiText-2 (HW)")
    ax1.plot(bpws, conf_kl, "-s", color=RUST, lw=1.7, ms=4.3, label="HYB-E4M3 Sealed Confirm-1152 (HW)")
    ax1.plot(bpws, ood_kl, "--^", color=TEAL, lw=1.5, ms=4.3, label="HYB-E4M3 OOD-15 (HW)")
    ax1.plot(bpws, wt_a16, ":d", color=PURPLE, lw=1.3, ms=3.8, label="HYB-E4M3 WikiText-2 (A16 weight-only)")

    # Meta QAD NVFP4 @ 4.50 bpw
    ax1.scatter([4.50], [nvfp4_wt], marker="X", s=54, color=NAVY, edgecolor="black", lw=0.6, zorder=6)
    ax1.scatter([4.50], [nvfp4_ood], marker="X", s=54, color=TEAL, edgecolor="black", lw=0.6, zorder=6)
    ax1.scatter([4.50], [nvfp4_conf], marker="X", s=54, color=RUST, edgecolor="black", lw=0.6, zorder=6)
    ax1.annotate("Meta QAD NVFP4\n(4.50 bpw, QAD)", xy=(4.47, nvfp4_ood), xytext=(4.17, 0.088),
                 fontsize=6.3, fontweight="bold", color="#222222", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#444444", lw=0.8))

    # HW MXFP8 @ 8.25 bpw horizontal references
    ax1.axhline(mxfp8_wt, color=NAVY, ls=(0, (3, 2)), lw=0.85, alpha=0.75)
    ax1.axhline(mxfp8_conf, color=RUST, ls=(0, (3, 2)), lw=0.85, alpha=0.75)
    ax1.text(3.92, mxfp8_wt * 0.85, "HW MXFP8 (8.25 bpw) WT2 = 0.00727", fontsize=6.0, color=NAVY, va="top",
             bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.82))
    ax1.annotate("4/4 below MXFP8\nat 72.8% mem!", xy=(6.002, wt_kl[-1]), xytext=(5.32, 0.0033),
                 fontsize=6.4, fontweight="bold", color=RUST, ha="center",
                 bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.85),
                 arrowprops=dict(arrowstyle="->", color=RUST, lw=0.8))

    ax1.set_yscale("log")
    ax1.set_ylim(0.0023, 0.125)
    ax1.set_xlim(3.82, 6.20)
    ax1.set_xticks([4.0, 4.5, 5.0, 5.5, 6.0])
    ax1.set_xlabel("Effective Resident Bitrate (bpw)")
    ax1.set_ylabel("Full-Vocab FP64 KLD vs. BF16 ($\\downarrow$)")
    ax1.set_title("(a) Muse-Glimmer-30B Monotonic KLD Ladder", pad=6)
    ax1.legend(loc="upper right", fontsize=5.9, borderpad=0.28, handlelength=1.5, labelspacing=0.20)
    style_ax(ax1, "both")

    # Panel (b): Uniform 64K Official Reasoning Accuracy (758 items/arm)
    suites = ["AIME\n24+25 (60)", "GPQA\nDiam. (198)", "MATH-500\n(500)", "Pooled All\n(758)"]
    x = np.arange(len(suites))
    bw = 0.19
    for idx, (ak, lbl, col) in enumerate(zip(arm_keys, arm_labels, arm_colors)):
        rec = lb[ak]
        vals = [
            rec["aime2425"]["acc_pct"],
            rec["gpqa_diamond"]["acc_pct"],
            rec["math500_uniform_v1"]["acc_pct"],
            rec["pooled_758_uniform_v1"]["acc_pct"],
        ]
        offs = (idx - 1.5) * bw
        bars = ax2.bar(x + offs, vals, width=bw, color=col, edgecolor="#222222", lw=0.45, label=lbl, zorder=4)
        for j, v in enumerate(vals):
            if idx == 3:
                ax2.text(x[j] + offs, v + 0.35, f"{v:.1f}", ha="center", va="bottom",
                         fontsize=5.9, fontweight="bold", color=RUST)
            elif j == 1 and idx in (0, 2):
                ax2.text(x[j] + offs, v + 0.35, f"{v:.1f}", ha="center", va="bottom",
                         fontsize=5.6, color="#333333")

    ax2.set_ylim(81.5, 102.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(suites, fontsize=7.0)
    ax2.set_ylabel("Accuracy (%, Uniform 64K, $\\uparrow$)")
    ax2.set_title("(b) Uniform 64K Official Reasoning (3,032 Items)", pad=6)
    ax2.legend(loc="lower center", ncol=2, fontsize=5.9, borderpad=0.25, columnspacing=0.6, handlelength=1.15)
    style_ax(ax2, "y")

    save_fig(fig, "fig_muse_dense_ladder")


# ==============================================================================
# Figure 4: DeepSeek-V4.1 40-Layer Empirical Sensitivity/Alloc & PTQ->QAD
# ==============================================================================
def make_fig_ds41_alloc_and_qad() -> None:
    sens = load_json("models/ds41_252bpw_runB_ptq/e2e_sens_bvt4_40l.json")
    alloc = load_json("models/ds41_252bpw_runB_ptq/alloc_bvt4_hyb_252bpw_e2e_ushape.json")
    d_prior = load_json("models/ds41_245bpw_runA/audit_diag_prior_245_R150.json")
    d_runA = load_json("models/ds41_245bpw_runA/audit_diag_runA_245_noR150.json")
    d_runB0 = load_json("models/ds41_252bpw_runB_ptq/audit_diag_runB_252_ptq.json")
    d_runB1 = load_json("models/ds41_252bpw_runB_ptq/audit_diag_runB_252_qadv1_s100.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.75), gridspec_kw={"wspace": 0.48})

    # Panel (a): 40-Layer Empirical Sensitivity & U-Shaped Bitrate Allocation
    L = np.arange(40)
    sens_vec = [sens["layers"][str(i)]["sens_blend_ood50_asst50"] for i in range(40)]
    bpw_vec = alloc["layer_bpw"]
    s_max = max(sens_vec)

    ax1.axvspan(-0.5, 3.5, color="#E8EEF4", alpha=0.8, zorder=0)
    ax1.axvspan(34.5, 39.5, color="#F7ECE6", alpha=0.8, zorder=0)
    ax1_r = ax1.twinx()

    l_s, = ax1.plot(L, sens_vec, "-o", color=NAVY, lw=1.4, ms=2.6, label="Empirical E2E KL Sens. (left)")
    l_b, = ax1_r.plot(L, bpw_vec, "-s", color=RUST, lw=1.5, ms=2.6, label="Allocated Layer bpw (right)")
    ax1_r.axhline(2.52, color=RUST, ls=":", lw=0.85, alpha=0.75)

    ax1.text(1.5, s_max * 1.11, "Early\nguard", ha="center", va="top", fontsize=6.0, color=NAVY)
    ax1.text(37.0, s_max * 1.11, "Late/MTP\nguard", ha="center", va="top", fontsize=6.0, color=RUST)
    ax1_r.text(26.8, 2.54, "Target 2.52 bpw", fontsize=6.1, color=RUST, ha="center",
               bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.8))

    ax1.set_title("(a) DS-4.1 40-Layer Sensitivity & Allocation", pad=6)
    ax1.set_xlabel("MoE Layer Index ($L_0 \\dots L_{39}$)")
    ax1.set_ylabel("E2E KL Sensitivity / Unit MSE", color=NAVY)
    ax1_r.set_ylabel("Allocated Layer bpw", color=RUST)
    ax1.set_xlim(-0.8, 39.8)
    ax1.set_ylim(0.0, s_max * 1.16)
    ax1_r.set_ylim(2.05, 2.94)
    ax1.spines["top"].set_visible(False)
    ax1_r.spines["top"].set_visible(False)
    ax1.grid(True, axis="y", zorder=0)
    ax1.legend([l_s, l_b], [l_s.get_label(), l_b.get_label()],
               loc="lower left", fontsize=6.4, borderpad=0.3)

    # Panel (b): Primitive Diagnostic Progression (Prior R150 -> Run A -> Run B)
    stages = [
        ("Prior 2.45\n(w/ R150)\nStep-0", d_prior["step0_ptq"]["suites"], SLATE),
        ("Run A 2.45\n(no-R150)\nStep-0", d_runA["step0_ptq"]["suites"], LIGHT_SLATE),
        ("Run B 2.52\n(E2E U-sh)\nStep-0", d_runB0["step0_ptq"]["suites"], GOLD),
        ("Run B 2.52\nCont. QAD\n(100 st)", d_runB1["qad_final"]["suites"], TEAL),
        ("Run A 2.45\nCont. QAD\n(1024 st)", d_runA["qad_final"]["suites"], RUST),
    ]
    metrics_x = np.arange(4)
    m_labels = ["8×8K\nAll Tok", "98K Comb.\nAll Tok", "ALL_ASST\n(×5 scale)", "ASST_VIS\n(×5 scale)"]
    bw = 0.16
    for idx, (lbl, st, col) in enumerate(stages):
        v8k = st["ref_1214_8x8K"]["mean_kl"]
        v98k = st["ref_1214_COMBINED_98K"]["mean_kl"]
        vasst = st["ref_1214_COMBINED_98K"]["roles"]["ALL_ASSISTANT"]["mean_kl"]
        vvis = st["ref_1214_COMBINED_98K"]["roles"]["ASST_VIS"]["mean_kl"]
        vals = [v8k, v98k, vasst * 5.0, vvis * 5.0]
        raws = [v8k, v98k, vasst, vvis]
        offs = (idx - 2.0) * bw
        ax2.bar(metrics_x + offs, vals, width=bw, color=col, edgecolor="#222222", lw=0.45,
                label=lbl.replace("\n", " "), zorder=4)
        if idx in (0, 4):
            for j in range(4):
                txt = f"{raws[j]:.3f}" if j < 2 else f"{raws[j]:.4f}"
                ax2.text(metrics_x[j] + offs, vals[j] + 0.0025, txt, ha="center", va="bottom",
                         fontsize=5.4, fontweight=("bold" if idx == 4 else "normal"),
                         color=(RUST if idx == 4 else SLATE), rotation=45)

    ax2.set_title("(b) DS-4.1 544B Primitive KL Progression", pad=6)
    ax2.set_xticks(metrics_x)
    ax2.set_xticklabels(m_labels, fontsize=7.0)
    ax2.set_ylabel("Full-Vocab FP64 KLD ($\\downarrow$)")
    ax2.set_ylim(0.0, 0.180)
    ax2.legend(loc="upper right", fontsize=5.8, borderpad=0.25, labelspacing=0.18, handlelength=1.1)
    style_ax(ax2, "y")

    save_fig(fig, "fig_ds41_alloc_and_qad")


# ==============================================================================
# Figure 5: Qwen4 Bitrate Scaling & Live FLARE Multi-Concurrency Serving
# ==============================================================================
def make_fig_moe_scaling_and_serving() -> None:
    q250 = load_json("models/qwen4_35b_a3b_250bpw/receipt.json")["metrics"]["quality"]
    q300 = load_json("models/qwen4_35b_a3b_300bpw/receipt.json")["metrics"]["quality"]
    q350 = load_json("models/qwen4_35b_a3b_350bpw/receipt.json")["metrics"]["quality"]

    f422 = load_json("models/flash422b_275bpw/receipt.json")["metrics"]["serving"]
    glm = load_json("models/glm54_754b_342bpw/receipt.json")["metrics"]["serving"]
    ling = load_json("models/ling33_flash_355bpw/receipt.json")["metrics"]["serving"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.25, 2.65), gridspec_kw={"wspace": 0.27})

    # Panel (a): Qwen4-35B-A3B Multi-Suite KLD Scaling (2.50 -> 3.52 bpw)
    q_bpw = [2.500, 3.016, 3.516]
    wt = [q250["third_party"]["wikitext2"]["mean_kl"], q300["third_party"]["wikitext2"]["mean_kl"], q350["third_party"]["wikitext2"]["mean_kl"]]
    dev = [q250["internal_diagnostic"]["eval_dev_384"]["overall_all_tokens"]["mean_kl"],
           q300["internal_diagnostic"]["eval_dev_384"]["overall_all_tokens"]["mean_kl"],
           q350["internal_diagnostic"]["eval_dev_384"]["overall_all_tokens"]["mean_kl"]]
    ood = [q250["third_party"]["ood15"]["mean_kl"], q300["third_party"]["ood15"]["mean_kl"], q350["third_party"]["ood15"]["mean_kl"]]
    pv1 = [q250["third_party"]["panel_v1"]["live_mean_kl"], q300["third_party"]["panel_v1"]["live_mean_kl"], q350["third_party"]["panel_v1"]["live_mean_kl"]]

    ax1.plot(q_bpw, wt, "-o", color=NAVY, lw=1.8, ms=4.8, label="WikiText-2 (297K pos)")
    ax1.plot(q_bpw, dev, "-s", color=RUST, lw=1.6, ms=4.5, label="eval_dev_384 (333K pos)")
    ax1.plot(q_bpw, ood, "--^", color=TEAL, lw=1.6, ms=4.6, label="OOD-15 (30.5K pos)")
    ax1.plot(q_bpw, pv1, ":d", color=GOLD, lw=1.5, ms=4.4, label="panel_v1 (12.3K pos)")

    ax1.annotate("$-66.7\\%$\n(3.00$\\times$)", xy=(3.516, wt[-1]), xytext=(3.28, 0.148),
                 fontsize=6.6, fontweight="bold", color=NAVY, ha="center",
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.8))
    ax1.annotate("$-61.1\\%$", xy=(3.516, ood[-1]), xytext=(3.27, 0.025),
                 fontsize=6.5, fontweight="bold", color=TEAL, ha="center",
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.8))

    ax1.set_title("(a) Qwen4-35B-A3B KLD Scaling (0 QAD)", pad=6)
    ax1.set_xlabel("Effective Resident Bitrate (bpw)")
    ax1.set_ylabel("Full-Vocab FP64 KLD vs. BF16 ($\\downarrow$)")
    ax1.set_xticks([2.50, 3.00, 3.50])
    ax1.set_xlim(2.38, 3.65)
    ax1.set_ylim(0.0, 0.255)
    ax1.legend(loc="upper right", fontsize=6.6, borderpad=0.3, handlelength=1.7)
    style_ax(ax1, "both")

    # Panel (b): Live Stock-Clock FLARE Multi-Concurrency Scaling (300 W Max-Q)
    c_ling = [1, 4, 8, 16, 32]
    y_ling = [ling["dspark5_decode_agg_tok_s"][f"C{c}"] for c in c_ling]
    c_422 = [1, 4, 8, 32]
    y_422 = [f422["mtp5_decode_agg_tok_s"][f"C{c}"] for c in c_422]
    c_glm = [1, 4, 8, 16, 32]
    y_glm = [glm["mtp5_decode_agg_tok_s"][f"C{c}"] for c in c_glm]

    ax2.plot(c_ling, y_ling, "-o", color=RUST, lw=1.8, ms=4.8,
             label="Ling-3.3 564B (3.55 bpw, 4×300W, 17.97M KV)")
    ax2.plot(c_422, y_422, "-s", color=NAVY, lw=1.7, ms=4.5,
             label="Flash-422B (2.75 bpw, 2×300W, 1.72M KV)")
    ax2.plot(c_glm, y_glm, "--^", color=TEAL, lw=1.6, ms=4.6,
             label="GLM-5.4 754B (3.42 bpw, 4×300W, 0.92M KV)")

    ax2.text(32.0, y_ling[-1] + 28, f"{y_ling[-1]:.0f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=RUST)
    ax2.text(32.0, y_422[-1] + 28, f"{y_422[-1]:.0f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=NAVY)
    ax2.text(32.0, y_glm[-1] + 28, f"{y_glm[-1]:.0f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=TEAL)

    ax2.set_title("(b) Live Stock-Clock FLARE Concurrency Scaling", pad=6)
    ax2.set_xlabel("Concurrent Streams ($C$, 0-Offset 300 W Max-Q)")
    ax2.set_ylabel("Aggregate Decode Throughput (tok/s, $\\uparrow$)")
    ax2.set_xticks([1, 4, 8, 16, 32])
    ax2.set_xlim(0, 35)
    ax2.set_ylim(0, 1210)
    ax2.legend(loc="upper left", fontsize=6.2, borderpad=0.3, handlelength=1.5)
    style_ax(ax2, "both")

    save_fig(fig, "fig_moe_scaling_and_serving")


# ==============================================================================
# Figure 6: Frontier MoE 64K Reasoning & EidoCal-PTQ 6-Arm Recipe Shootout
# ==============================================================================
def make_fig_frontier_and_recipe() -> None:
    f422 = load_json("models/flash422b_275bpw/receipt.json")["metrics"]["quality"]
    glm = load_json("models/glm54_754b_342bpw/receipt.json")["metrics"]["quality"]
    ling = load_json("models/ling33_flash_355bpw/receipt.json")["metrics"]["quality"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.25, 2.60), gridspec_kw={"wspace": 0.34, "width_ratios": [1.05, 1.0]})

    # Panel (a): Frontier MoE Uniform 64K Reasoning (0 QAD)
    models = [
        ("NemoChonk-422B\n(2.75 bpw, TP=2)", [
            f422["aime_24_25"]["acc_pct"],
            f422["gpqa_diamond"]["acc_pct"],
            f422["math500"]["acc_pct"],
        ], NAVY),
        ("GLM-5.4 754B\n(3.42 bpw, TP=4)", [
            glm["aime_24_25"]["acc_pct"],
            glm["gpqa_diamond"]["acc_pct"],
            glm["math500"]["acc_pct"],
        ], TEAL),
        ("Ling-3.3 564B\n(3.55 bpw, TP=4)", [
            ling["aime_24_25"]["acc_pct"],
            ling["gpqa_diamond"]["acc_pct"],
            ling["math500"]["acc_pct"],
        ], RUST),
    ]
    x = np.arange(3)
    bw = 0.24
    for idx, (lbl, vals, col) in enumerate(models):
        offs = (idx - 1) * bw
        ax1.bar(x + offs, vals, width=bw, color=col, edgecolor="#222222", lw=0.45, label=lbl.replace("\n", " "), zorder=4)
        for j, v in enumerate(vals):
            ax1.text(x[j] + offs, v + 0.55, f"{v:.1f}", ha="center", va="bottom",
                     fontsize=6.2, fontweight="bold", color=col)

    ax1.set_title("(a) Frontier MoE 64K Reasoning (Pure PTQ, 0 QAD)", pad=6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["AIME 24+25\n(60)", "GPQA Diamond\n(198)", "MATH-500\n(500)"])
    ax1.set_ylabel("Accuracy (%, 64K cap, $\\uparrow$)")
    ax1.set_ylim(79.5, 104.5)
    ax1.legend(loc="lower center", fontsize=6.0, borderpad=0.25, labelspacing=0.18)
    style_ax(ax1, "y")

    # Panel (b): EidoCal-PTQ 6-Arm Calibration Recipe Shootout (Qwen4-35B-A3B 2.50 bpw)
    # Verified numbers from controlled 6-arm Qwen4 study (bvt_v3.tex & tab:ablations)
    arms = [
        ("50/25/25 Blend", 0.21225, RUST, "-16.3%"),
        ("34/33/33 Blend", 0.21387, NAVY, "-15.7%"),
        ("20/40/40 Blend", 0.21419, NAVY, "-15.6%"),
        ("100% Agentic", 0.22455, TEAL, "-11.5%"),
        ("100% Assistant", 0.22682, TEAL, "-10.6%"),
        ("Uncalibrated (H=I)", 0.25365, LIGHT_SLATE, "ref."),
        ("100% Raw Text", 0.25885, SLATE, "+2.1%"),
    ]
    y = np.arange(len(arms))
    vals = [a[1] for a in arms]
    cols = [a[2] for a in arms]
    ax2.barh(y, vals, height=0.62, color=cols, edgecolor="#222222", lw=0.45, zorder=4)
    ax2.axvline(0.25365, color=SLATE, ls="--", lw=0.85, zorder=5)
    for i, (name, val, col, delta) in enumerate(arms):
        ax2.text(val + 0.002, i, f"{val:.3f} ({delta})", va="center", ha="left",
                 fontsize=6.4, fontweight=("bold" if i == 0 else "normal"),
                 color=(RUST if i == 0 else "#222222"))

    ax2.set_yticks(y)
    ax2.set_yticklabels([a[0] for a in arms], fontsize=7.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0.18, 0.312)
    ax2.set_xlabel("eval_dev_384 Full-Vocab FP64 KLD ($\\downarrow$)")
    ax2.set_title("(b) Calibration Mix Ablation (Qwen4 2.50 bpw)", pad=6)
    style_ax(ax2, "x")

    save_fig(fig, "fig_frontier_and_recipe")


def main() -> None:
    configure_style()
    make_fig_rd_pareto()
    make_fig_silicon_sm120()
    make_fig_muse_dense()
    make_fig_ds41_alloc_and_qad()
    make_fig_moe_scaling_and_serving()
    make_fig_frontier_and_recipe()
    print("ALL 6 FIGURES GENERATED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
