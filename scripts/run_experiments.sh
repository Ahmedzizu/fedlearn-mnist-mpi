#!/usr/bin/env bash
# =============================================================================
# Full experiment suite used to generate every figure in the report / slides.
#   - main run (seed 42): FedAvg vs FedProx  + centralized oracle
#   - robustness: seeds 43, 44 as well
#   - mu sweep (seed 42)
#   - timing: FedAvg at 2,3,4,6 processes
#
# Local:  bash scripts/run_experiments.sh
# Cluster: RUNNER=mpi NP=6 HOSTFILE=docker/hostfile bash scripts/run_experiments.sh
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

# ---- shared config (one knob changes at a time -> fair comparison) ----------
# Extreme non-IID (1 digit/client) + heavy local work (15 epochs) is the regime
# where the FedProx proximal term clearly stabilises convergence (lower variance).
SPLIT=noniid; CLIENTS=10; FRAC=0.5; SHARDS=1
LE=15; LR=0.05; BATCH=32; MU=0.5; ROUNDS=20
SEEDS="42 43 44"; MAIN_SEED=42
NP=${NP:-6}; HOSTFILE=${HOSTFILE:-}

if [ -f scripts/env.sh ]; then source scripts/env.sh; fi
PY=${PY:-python}; command -v "$PY" >/dev/null 2>&1 || PY=python3
HF=""; [ -n "$HOSTFILE" ] && HF="--hostfile $HOSTFILE"

fed () {  # $1 algo  $2 mu  $3 seed  $4 rounds  $5 out
    mpiexec $HF -n "$NP" $PY src/federated.py --algo "$1" --mu "$2" --seed "$3" \
        --split "$SPLIT" --clients "$CLIENTS" --frac "$FRAC" --shards-per-client "$SHARDS" \
        --local-epochs "$LE" --lr "$LR" --batch-size "$BATCH" --rounds "$4" \
        --quiet --out "$5"
}

mkdir -p results results/mu_sweep
$PY scripts/download_mnist.py

echo "===== centralized baseline ====="
$PY src/centralized.py --epochs 15 --seed "$MAIN_SEED" --lr "$LR" --batch-size "$BATCH" --quiet

echo "===== main + robustness (FedAvg vs FedProx over seeds) ====="
for S in $SEEDS; do
    echo "  seed $S : FedAvg"
    fed fedavg 0.0 "$S" "$ROUNDS" "results/fedavg_${SPLIT}_seed${S}.json"
    echo "  seed $S : FedProx mu=$MU"
    fed fedprox "$MU" "$S" "$ROUNDS" "results/fedprox_${SPLIT}_seed${S}.json"
done

echo "===== mu sweep (seed $MAIN_SEED) ====="
cp "results/fedavg_${SPLIT}_seed${MAIN_SEED}.json"  results/mu_sweep/mu_0.0.json
cp "results/fedprox_${SPLIT}_seed${MAIN_SEED}.json" results/mu_sweep/mu_${MU}.json
for M in 0.01 0.1 1.0; do
    echo "  mu=$M"
    fed fedprox "$M" "$MAIN_SEED" "$ROUNDS" "results/mu_sweep/mu_${M}.json"
done

echo "===== timing (FedAvg, varying #processes) ====="
rm -f results/_timing_np*.json
for N in 2 3 4 6; do
    echo "  processes=$N"
    mpiexec $HF -n "$N" $PY src/federated.py --algo fedavg --mu 0.0 --seed "$MAIN_SEED" \
        --split "$SPLIT" --clients "$CLIENTS" --frac "$FRAC" --shards-per-client "$SHARDS" \
        --local-epochs "$LE" --lr "$LR" --batch-size "$BATCH" --rounds 6 \
        --quiet --out "results/_timing_np${N}.json"
done
$PY - <<'PY'
import glob, json
runs=[]
for p in sorted(glob.glob("results/_timing_np*.json")):
    d=json.load(open(p))
    runs.append({"n_processes":d["n_processes"],"n_workers":d["n_workers"],
                 "wall_time_sec":d["wall_time_sec"],"final_accuracy":d["final_accuracy"]})
runs.sort(key=lambda r:r["n_processes"])
json.dump({"runs":runs}, open("results/timing.json","w"), indent=2)
print("timing:", [(r["n_processes"], round(r["wall_time_sec"],1)) for r in runs])
PY

echo "===== figures + summary ====="
$PY src/plot_results.py --seed "$MAIN_SEED" --split "$SPLIT"
echo "ALL DONE."
