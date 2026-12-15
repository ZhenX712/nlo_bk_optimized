#!/bin/bash
set -euo pipefail
cd /home/a/xie/nlo_bk_optimized_autograd
export PYTHONPATH=src:.testdeps:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TORCH_CUDA_ARCH_LIST=12.0 CUBLAS_WORKSPACE_CONFIG=:4096:8
root=/home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase2_restart_y0_logconcave/phase4_rolling_history
exec >> "$root/run.log" 2>&1
trap 'echo "Background command failed at line $LINENO" >> "$root/service_failure.log"' ERR
/home/a/xie/nlo-bk/nlo_bk_cluster_clean/.venv/bin/python -u scripts/phase4_rolling_history.py --resume-saved-forward --updates 30 --output "$root"
/home/a/xie/nlo-bk/nlo_bk_cluster_clean/.venv/bin/python -u scripts/report_phase4_rolling_history.py --output "$root"
