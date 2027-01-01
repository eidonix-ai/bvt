# SPDX-License-Identifier: Apache-2.0
"""BVT v4.1 Within-TP Free SwiGLU Permutation & Output-Fisher Ring Weighting.

Validated zero-ABI-change, zero-extra-byte encoder primitives contributed by Martin Vit
in `eidonix-ai/bvt@feat/hyb-int8-poc` (`27f168b`), ported cleanly for frozen-ABI `BVT v4/v4.1`
`HYB-E4M3`:

  1. **Output-Fisher Intermediate Importance (`compute_swiglu_output_fisher`):**
     Computes exact diagonal Output-Fisher sensitivities for SwiGLU gate (`W1`) and up (`W3`)
     rows propagated through `W2` (`||W2[:, j]||_2^2`), with exact support for optional
     `swiglu_limit` clamping (e.g., `10.0` on DeepSeek-V4.1) and median-normalized per-row
     ring weights (`h_per_row=1`, clamped to `[0.30, 3.50]`).

  2. **Within-TP Energy-Balanced Round-Robin Free SwiGLU Permutation (`build_within_tp_free_swiglu_perm`):**
     Permutes intermediate channels `0..I_local-1` independently within each TP rank by sorting
     channels by descending Output-Fisher importance and dealing them round-robin across the
     `FWHT` blocks (`block_size=128` when `I_local % 128 == 0`, else `64` for hybrid `H128+H64`
     such as `I_local = 576 = 9 * 64`).

     Properties:
       - **Exact algebraic identity** (`0.0` unquantized error, even with `swiglu_limit` clamping
         or `SiTU` activations — unlike bilinear `D^+` scaling!).
       - **`0` extra bytes, `0` runtime FLOPs, `0` ABI/kernel changes** (permutes `W1[pm]`,
         `W3[pm]`, and `W2[:, pm]` offline at export).
       - **Cross-block energy equalization** for `W2`'s `FWHT` blocks.
       - **Canonical rank alignment** of private MoE expert intermediate neurons BEFORE pooling
         `H_mid_pool` (`N0=256`) for `EB-MoE` `W2` Hessian shrinkage.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class SwiGLUFisherResult:
    """Per-intermediate-channel Output-Fisher importances for a single expert."""

    imp_gate: List[float]
    imp_up: List[float]
    imp_mid: List[float]


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def compute_swiglu_output_fisher(
    z_gate: Sequence[Sequence[float]],
    z_up: Sequence[Sequence[float]],
    w2_col_norm_sq: Sequence[float],
    *,
    swiglu_limit: Optional[float] = None,
    eps: float = 1e-12,
) -> SwiGLUFisherResult:
    """Compute per-channel Output-Fisher importance for SwiGLU gate (`W1`) & up (`W3`) rows.

    Args:
        z_gate: Pre-activation gate outputs `[M, d_ff]`.
        z_up: Pre-activation up outputs `[M, d_ff]`.
        w2_col_norm_sq: Squared L2 norm of each column of `W2` (`||W2[:, j]||_2^2`, length `d_ff`).
        swiglu_limit: Optional symmetric cap (e.g. `10.0` for DS-4.1: `gate <= limit`, `|up| <= limit`).
        eps: Positive floor for numerical stability.

    Returns:
        `SwiGLUFisherResult(imp_gate, imp_up, imp_mid)` where `imp_mid[j] = imp_gate[j] + imp_up[j]`.
    """
    m = len(z_gate)
    if m == 0 or len(z_up) != m:
        raise ValueError("z_gate and z_up must be non-empty with identical sample count M")
    d_ff = len(w2_col_norm_sq)
    if d_ff == 0 or len(z_gate[0]) != d_ff or len(z_up[0]) != d_ff:
        raise ValueError("Dimension mismatch between z_gate, z_up, and w2_col_norm_sq")

    acc_g = [0.0] * d_ff
    acc_u = [0.0] * d_ff
    for t in range(m):
        gt_row = z_gate[t]
        ut_row = z_up[t]
        for j in range(d_ff):
            g = float(gt_row[j])
            u = float(ut_row[j])
            gate_active = 1.0
            if swiglu_limit is not None:
                if g >= swiglu_limit:
                    g = swiglu_limit
                    gate_active = 0.0
                if u > swiglu_limit:
                    u = swiglu_limit
                elif u < -swiglu_limit:
                    u = -swiglu_limit
            sg = _sigmoid(g)
            silu_g = g * sg
            dsilu_g = sg * (1.0 + g * (1.0 - sg)) * gate_active
            dg = dsilu_g * u
            acc_g[j] += dg * dg
            acc_u[j] += silu_g * silu_g

    inv_m = 1.0 / float(m)
    imp_g: List[float] = []
    imp_u: List[float] = []
    imp_m: List[float] = []
    for j in range(d_ff):
        cf = max(float(w2_col_norm_sq[j]), 0.0)
        ig = cf * max(acc_g[j] * inv_m, eps)
        iu = cf * max(acc_u[j] * inv_m, eps)
        imp_g.append(ig)
        imp_u.append(iu)
        imp_m.append(ig + iu)
    return SwiGLUFisherResult(imp_gate=imp_g, imp_up=imp_u, imp_mid=imp_m)


def normalize_fisher_row_weights(
    imp_rows: Sequence[float],
    *,
    power: float = 0.5,
    min_weight: float = 0.30,
    max_weight: float = 3.50,
    eps: float = 1e-12,
) -> List[float]:
    """Normalize Output-Fisher row importances into bounded `h_per_row=1` trellis ring weights."""
    if not imp_rows:
        raise ValueError("imp_rows must be non-empty")
    raw = [max(float(v), eps) ** power for v in imp_rows]
    s_raw = sorted(raw)
    n = len(s_raw)
    med = s_raw[n // 2] if (n % 2 == 1) else 0.5 * (s_raw[n // 2 - 1] + s_raw[n // 2])
    denom = max(med, eps)
    return [min(max(v / denom, min_weight), max_weight) for v in raw]


def build_within_tp_free_swiglu_perm(
    imp_mid_rank: Sequence[float],
    *,
    block_size: Optional[int] = None,
    snake: bool = True,
    sub_block_size: Optional[int] = None,
    tp_perm_divisor: Optional[int] = None,
) -> List[int]:
    """Build an energy-balanced round-robin permutation (`0..I_local-1`) within one TP rank or disjoint sub-blocks.

    Sorts channels by descending `imp_mid_rank`, then deals consecutive rank strata across
    all `n_blocks = sub_len // block_size` FWHT blocks inside each disjoint sub-block so every
    block receives an equal share of hot/mid/cold channels AND every expert's channels follow
    a canonical rank layout suitable for pooling `H_mid_pool` across experts in `EB-MoE`.

    Universal `tp_degree = 1` checkpoints (BVT v4.2):
      Pass `sub_block_size=256` (`2 x H128`) or `tp_perm_divisor=8` so permutations stay strictly
      inside disjoint `256`-wide sub-blocks. Slicing a universal `tp_degree=1` checkpoint (`I=2048`
      on GLM-5.4, `I=4096` on NemoChonk) online to `TP=1, 2, 4, 8` then commutes bit-exactly
      (`0.0e+00`) with per-rank permutation while preserving cross-H128 energy equalization.

    With `snake=True` (default, boustrophedon round-robin), alternating strata reverse block
    direction so block 0 does not accumulate the top rank of every stratum; `snake=False`
    reproduces plain `desc.view(block_size, n_blocks).t().reshape(-1)`.
    """
    i_loc = len(imp_mid_rank)
    if i_loc == 0:
        raise ValueError("imp_mid_rank must be non-empty")

    if tp_perm_divisor is not None:
        if tp_perm_divisor <= 0:
            raise ValueError(f"tp_perm_divisor must be positive, got {tp_perm_divisor}")
        if i_loc % tp_perm_divisor != 0:
            raise ValueError(
                f"I_local={i_loc} must be divisible by tp_perm_divisor={tp_perm_divisor}"
            )
        div_sub = i_loc // tp_perm_divisor
        if sub_block_size is not None and sub_block_size != div_sub:
            raise ValueError(
                f"Conflicting sub_block_size={sub_block_size} and tp_perm_divisor={tp_perm_divisor} "
                f"for I_local={i_loc} (expected sub_block_size={div_sub})"
            )
        sub_block_size = div_sub

    if sub_block_size is None:
        sub_len = i_loc
    else:
        if sub_block_size <= 0:
            raise ValueError(f"sub_block_size must be positive, got {sub_block_size}")
        if i_loc % sub_block_size != 0:
            raise ValueError(
                f"I_local={i_loc} must be divisible by sub_block_size={sub_block_size}"
            )
        sub_len = int(sub_block_size)

    if block_size is None:
        if sub_len % 128 == 0:
            block_size = 128
        elif sub_len % 64 == 0:
            block_size = 64
        else:
            raise ValueError(
                f"sub_block_size={sub_len} must be divisible by 128 or 64 when block_size is None"
            )
    if block_size <= 0 or sub_len % block_size != 0:
        raise ValueError(
            f"sub_block_size={sub_len} must be a positive multiple of block_size={block_size}"
        )

    n_sub = i_loc // sub_len
    n_blocks = sub_len // block_size
    perm: List[int] = []
    for sb_idx in range(n_sub):
        base = sb_idx * sub_len
        desc = sorted(
            range(sub_len),
            key=lambda off: (-float(imp_mid_rank[base + off]), off),
        )
        for b in range(n_blocks):
            for j in range(block_size):
                col = b if (not snake or (j % 2 == 0)) else (n_blocks - 1 - b)
                perm.append(base + desc[j * n_blocks + col])
    return perm


def apply_within_tp_swiglu_perm(
    w_gate: Sequence[Sequence[float]],
    w_up: Sequence[Sequence[float]],
    w_down: Sequence[Sequence[float]],
    perm: Sequence[int],
) -> Tuple[List[List[float]], List[List[float]], List[List[float]]]:
    """Apply exact zero-error permutation `perm` to `(W_gate[perm], W_up[perm], W_down[:, perm])`."""
    d_ff = len(perm)
    if len(w_gate) != d_ff or len(w_up) != d_ff or not w_down or len(w_down[0]) != d_ff:
        raise ValueError("Dimension mismatch between perm, w_gate, w_up, and w_down")
    if sorted(perm) != list(range(d_ff)):
        raise ValueError("perm must be a valid bijection of 0..d_ff-1")
    wg_p = [[float(v) for v in w_gate[idx]] for idx in perm]
    wu_p = [[float(v) for v in w_up[idx]] for idx in perm]
    wd_p = [[float(row[idx]) for idx in perm] for row in w_down]
    return wg_p, wu_p, wd_p
