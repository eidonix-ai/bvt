#!/usr/bin/env bash
set -euo pipefail
# ZERO-BUBBLE 2-Node 32-GPU (`PP=1 x DP=2 x EP=16`) Hardware-Rooftop BVT v4.1 (`HYB-E4M3`, 0-ULP parity) QAD v2.2
#   Node 0 (GPUs 0..15): DP=0, ALL 40 layers, EP=16 (24 experts/GPU)
#   Node 1 (GPUs 0..15): DP=1, ALL 40 layers, EP=16 (24 experts/GPU)
#
# Required environment variables:
#   DS41_SNAPSHOT_DIR   Path to DeepSeek-V4.1-Flash-1214 model snapshot directory
#   DP0_TEACHER_DIR     Path to DP0 teacher index directory
#   DP0_HFINAL_DIR      Path to DP0 teacher hfinal directory
#   B200_DIR            Path to ref_1214_clean evaluation directory
#   OOD_DIR             Path to ood_val_16_clean evaluation directory
#
# Optional environment variables:
#   MASTER_ADDR         Rendezvous host/IP for Node 0 (default: 127.0.0.1)
#   MASTER_PORT         Rendezvous port (default: 29872)
#   NNODES              Total cluster nodes (default: 2)
#   NPROC_PER_NODE      GPUs per node (default: 16)
#   TORCHRUN            Path to torchrun executable (default: torchrun)
#   DP1_TEACHER_DIR     Path to DP1 teacher index directory (default: $DP0_TEACHER_DIR)
#   DP1_HFINAL_DIR      Path to DP1 teacher hfinal directory (default: $DP0_HFINAL_DIR)
#   EXTRA_PYTHONPATH    Optional colon-separated paths prepended to PYTHONPATH
#   NCCL_IB_DISABLE     Set 0 for InfiniBand RDMA, 1 for TCP/Ethernet (default: 0)
#   NCCL_IB_HCA         InfiniBand HCA device name (default: mlx5_0)
#   NCCL_SOCKET_IFNAME  Network interface for NCCL control plane (default: ib0)
#   GLOO_SOCKET_IFNAME  Network interface for Gloo control plane (default: ib0)
#
# Usage:
#   MASTER_ADDR=<node0-addr> DS41_SNAPSHOT_DIR=... DP0_TEACHER_DIR=... DP0_HFINAL_DIR=... \
#     B200_DIR=... OOD_DIR=... \
#     run_bvt41_dp2_qadv22_ib.sh <node_rank:0|1> <sidecar_dir> <out_dir> <log_prefix> [extra_args...]

NODE_RANK="${1:?Usage: $0 <node_rank> <sidecar_dir> <out_dir> <log_prefix> [extra_args...]}"
SIDECAR_DIR="${2:?Missing sidecar_dir}"
OUT_DIR="${3:?Missing out_dir}"
LOG_PREFIX="${4:?Missing log_prefix}"
shift 4

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29872}"
NNODES="${NNODES:-2}"
NPROC_PER_NODE="${NPROC_PER_NODE:-16}"
TORCHRUN="${TORCHRUN:-torchrun}"

DS41_SNAPSHOT_DIR="${DS41_SNAPSHOT_DIR:?Set DS41_SNAPSHOT_DIR to the DS-4.1 snapshot directory}"
DP0_TEACHER_DIR="${DP0_TEACHER_DIR:?Set DP0_TEACHER_DIR to the DP0 teacher index directory}"
DP1_TEACHER_DIR="${DP1_TEACHER_DIR:-$DP0_TEACHER_DIR}"
DP0_HFINAL_DIR="${DP0_HFINAL_DIR:?Set DP0_HFINAL_DIR to the DP0 teacher hfinal directory}"
DP1_HFINAL_DIR="${DP1_HFINAL_DIR:-$DP0_HFINAL_DIR}"
B200_DIR="${B200_DIR:?Set B200_DIR to the ref_1214_clean evaluation directory}"
OOD_DIR="${OOD_DIR:?Set OOD_DIR to the ood_val_16_clean evaluation directory}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# InfiniBand RDMA defaults (override via env vars for cluster topology)
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
export NCCL_IB_HCA="${NCCL_IB_HCA:-mlx5_0}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-ib0}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-ib0}"
export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-0}"
export NCCL_NET_GDR_LEVEL="${NCCL_NET_GDR_LEVEL:-5}"
export NCCL_CROSS_NIC="${NCCL_CROSS_NIC:-0}"

LOG="${LOG_PREFIX}_node${NODE_RANK}.log"
mkdir -p "$OUT_DIR/stage0" "$OUT_DIR/stage1" "$(dirname "$LOG")"

export DS41_SNAPSHOT_DIR
export PYTHONPATH="${SCRIPT_DIR}${EXTRA_PYTHONPATH:+:$EXTRA_PYTHONPATH}${PYTHONPATH:+:$PYTHONPATH}"

echo "=== [BVT4.1 ZERO-BUBBLE DP2xEP16 QAD-v2.2 NODE $NODE_RANK START] $(date -u +%Y-%m-%dT%H:%M:%SZ) ===" | tee -a "$LOG"

exec "$TORCHRUN" \
  --nnodes="$NNODES" --nproc_per_node="$NPROC_PER_NODE" --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  "$SCRIPT_DIR/train_bvt41_dp2_ep16_qadv22.py" \
  --snapshot-dir "$DS41_SNAPSHOT_DIR" \
  --sidecar-dir "$SIDECAR_DIR" \
  --out-dir "$OUT_DIR" \
  --dp0-teacher-dir "$DP0_TEACHER_DIR" \
  --dp1-teacher-dir "$DP1_TEACHER_DIR" \
  --dp0-hfinal-dir "$DP0_HFINAL_DIR" \
  --dp1-hfinal-dir "$DP1_HFINAL_DIR" \
  --b200-dir "$B200_DIR" \
  --ood-dir "$OOD_DIR" \
  --n-short 32768 --n-long 16384 \
  --mb-short 4 --mb-long 2 \
  --max-steps 1024 \
  --warmup-steps 30 \
  --scale-lr 3.0e-4 --scale-lr-min 1.5e-5 \
  --carrier-lr 3.5e-6 --carrier-lr-min 1.75e-7 \
  --norm-lr 1.5e-5 --norm-lr-min 7.5e-7 \
  --source-norm-lr 2.0e-6 --source-norm-lr-min 1.0e-7 \
  --wave2-start-step 550 --wave2-warmup-steps 40 \
  --router-lr 1.5e-6 --router-lr-min 7.5e-8 \
  --indexer-lr 2.5e-6 --indexer-lr-min 1.25e-7 \
  --engram-lr 0.0 --engram-lr-min 0.0 \
  --router-kl-weight 0.02 \
  --w-logit-prompt 0.45 --w-logit-asst 2.5 --w-logit-raw 1.5 --w-logit-norm 1.40 \
  --nobos-mask-len 0 \
  --w-kl-fwd 0.55 --w-kl-rev 0.45 --rev-eps 1e-3 \
  --w-fr 0.18 --fr-tau 0.25 --fr-topk 64 \
  --w-peak 1.25 --peak-p-thresh 0.90 --peak-margin 0.015 \
  --hmse-prompt 2.0 --hmse-asst-start 2.0 --hmse-asst-end 1.0 \
  --hmse-raw-start 2.0 --hmse-raw-end 1.2 --hmse-anneal-end 450 \
  --ema-decay 0.995 \
  --bf16-cooldown-start 860 \
  --idx-aux-weight 0.05 \
  --eval-every 100 --eval-every-late 50 --eval-late-start 600 \
  --grad-clip 1.0 \
  --fp8-fwd-y-a2a \
  --compress-kv-grad \
  "$@" \
  2>&1 | tee -a "$LOG"
