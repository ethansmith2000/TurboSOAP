#!/bin/bash
# Full-horizon 417M learning-rate control for Coupled KL-Shampoo (2026-12-14).
# Existing rows: dense and one-sided at matrix LR 1.8e-3, seeds 206/207
#   (reports/fw_417m_4p2b_20261206/shampoo_kl_2side_s20{6,7}, reports/fw_full_horizon_stage2_20261213/shampoo_kl_1side_s20{6,7}).
# New rows: both methods at 1.3e-3 and 2.5e-3, same seeds, same settings otherwise.
#   dense     : 1 GPU per run  (as archived, world_size 1), GPUs 0-3, ~25 h each
#   one-sided : 2 GPUs per run (as archived, world_size 2), GPU pairs (4,5) and (6,7); 2.5e-3 first, then 1.3e-3, ~15.6 h each
# Code check queued behind seed 206: the first 4,000 steps of the archived 1.8e-3 schedule (--steps 4000 --horizon 32000),
#   expected dev CE at step 4000: dense 3.3006 (3.3005995750), one-sided 3.2901 (archived summaries).
# Each GPU (pair) is claimed once and held for its whole chain.
# Usage: setsid nohup launch.sh > launch.out 2>&1 < /dev/null &   -> start everything detached
#        launch.sh smoke DIR                                      -> 3-step end-to-end check into DIR (GPUs 0 and 1,2)
set -u
REPO=/workspace/TurboSOAP
OUT=$REPO/reports/fw_417m_kl_lr_control_20261214
SELF=$OUT/launch.sh
source /venv/main/bin/activate
cd "$REPO"

BASE=(--model-preset 417m --optimizer shampoo --shampoo-variant kl --shampoo-sandwich none --compile-model --warmup-steps 500)
FULL=(--steps 32000 --eval-every 4000 --eval-sealed-posthoc --save-ckpt)
REPRO=(--steps 4000 --horizon 32000 --eval-every 4000)

dense() {    # name lr seed outdir extra...   (CUDA_VISIBLE_DEVICES already set by gpu-claim)
  local name=$1 lr=$2 seed=$3 out=$4; shift 4
  python train_fineweb.py "${BASE[@]}" --soap-max-precond-dim 10000 --matrix-lr "$lr" --seed "$seed" \
    --out-dir "$out" --run-name "$name" "$@" > "$out/$name.log" 2>&1
}
onesided() { # name gpuA gpuB port lr seed outdir extra...
  local name=$1 ga=$2 gb=$3 port=$4 lr=$5 seed=$6 out=$7; shift 7
  CUDA_VISIBLE_DEVICES="$ga,$gb" torchrun --nproc_per_node 2 --master_port "$port" \
    train_fineweb.py "${BASE[@]}" --soap-max-precond-dim 1536 --matrix-lr "$lr" --seed "$seed" \
    --out-dir "$out" --run-name "$name" "$@" > "$out/$name.log" 2>&1
}
claim1() { gpu-claim run --gpu "$1" --owner turbosoap --job "$2" -- "${@:3}"; }
claim2() { gpu-claim run --gpu "$1" --owner turbosoap --job "$3" -- gpu-claim run --gpu "$2" --owner turbosoap --job "$3" -- "${@:4}"; }

case "${1:-}" in
  smoke)
    S=$2; mkdir -p "$S"
    T=(--steps 3 --eval-every 3 --eval-windows 16 --sealed-eval-windows 16 --eval-sealed-posthoc --save-ckpt)
    claim1 0 smoke "$SELF" _dense smoke_2side 2.5e-3 206 "$S" "${T[@]}" &
    claim2 1 2 smoke "$SELF" _onesided smoke_1side 1 2 29611 2.5e-3 206 "$S" "${T[@]}" &
    wait ;;
  _dense)    shift; dense "$@" ;;
  _onesided) shift; onesided "$@" ;;
  _chain_dense)   # lr seed [repro]
    dense "shampoo_kl_2side_lr$2_s$3" "$2" "$3" "$OUT" "${FULL[@]}"
    [ "${4:-}" = repro ] && dense "repro4k_shampoo_kl_2side_lr1.8e-3_s$3" 1.8e-3 "$3" "$OUT" "${REPRO[@]}" ;;
  _chain_onesided) # gpuA gpuB port seed [repro]
    onesided "shampoo_kl_1side_lr2.5e-3_s$5" "$2" "$3" "$4" 2.5e-3 "$5" "$OUT" "${FULL[@]}"
    onesided "shampoo_kl_1side_lr1.3e-3_s$5" "$2" "$3" "$(( $4 + 10 ))" 1.3e-3 "$5" "$OUT" "${FULL[@]}"
    [ "${6:-}" = repro ] && onesided "repro4k_shampoo_kl_1side_lr1.8e-3_s$5" "$2" "$3" "$(( $4 + 20 ))" 1.8e-3 "$5" "$OUT" "${REPRO[@]}" ;;
  "")
    mkdir -p "$OUT"
    claim1 0 kl2s_lr2.5e-3_s206 "$SELF" _chain_dense 2.5e-3 206 repro &
    claim1 1 kl2s_lr2.5e-3_s207 "$SELF" _chain_dense 2.5e-3 207 &
    claim1 2 kl2s_lr1.3e-3_s206 "$SELF" _chain_dense 1.3e-3 206 &
    claim1 3 kl2s_lr1.3e-3_s207 "$SELF" _chain_dense 1.3e-3 207 &
    claim2 4 5 kl1s_s206 "$SELF" _chain_onesided 4 5 29621 206 repro &
    claim2 6 7 kl1s_s207 "$SELF" _chain_onesided 6 7 29622 207 &
    wait ;;
  *) echo "unknown mode $1" >&2; exit 2 ;;
esac
