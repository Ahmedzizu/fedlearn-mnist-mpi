#!/usr/bin/env bash
# =============================================================================
# ONE command that reproduces the whole project end-to-end.
#
#   Local (uses the venv's Intel MPI):   bash scripts/run_all.sh
#   On the Docker cluster:               RUNNER=mpi NP=6 HOSTFILE=docker/hostfile \
#                                        bash scripts/run_all.sh
#
# Produces: results/*.json, results/accuracy_per_round.png, results/summary.json
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

# --- configuration (CHANGE ONE VARIABLE AT A TIME to keep comparisons fair) ---
SEED=${SEED:-42}
SPLIT=${SPLIT:-noniid}
CLIENTS=${CLIENTS:-10}
FRAC=${FRAC:-0.5}
ROUNDS=${ROUNDS:-20}
LOCAL_EPOCHS=${LOCAL_EPOCHS:-15}
LR=${LR:-0.05}
BATCH=${BATCH:-32}
MU=${MU:-0.5}
SHARDS=${SHARDS:-1}
CEPOCHS=${CEPOCHS:-15}

RUNNER=${RUNNER:-local}          # local | seq | mpi
NP=${NP:-6}                      # number of MPI processes (1 server + workers)
HOSTFILE=${HOSTFILE:-}          # e.g. docker/hostfile on the cluster

# --- pick python + how to launch ---------------------------------------------
if [ -f scripts/env.sh ] && [ "$RUNNER" != "mpi" ]; then
    # shellcheck disable=SC1091
    source scripts/env.sh
fi
PY=${PY:-python}
command -v "$PY" >/dev/null 2>&1 || PY=python3

HF_ARG=""
[ -n "$HOSTFILE" ] && HF_ARG="--hostfile $HOSTFILE"

run_fed () {   # $1 = algo, $2 = mu
    local algo=$1 mu=$2
    if [ "$RUNNER" = "seq" ]; then
        $PY src/simulate.py  --algo "$algo" --split "$SPLIT" --seed "$SEED" \
            --clients "$CLIENTS" --frac "$FRAC" --rounds "$ROUNDS" \
            --local-epochs "$LOCAL_EPOCHS" --lr "$LR" --batch-size "$BATCH" \
            --mu "$mu" --shards-per-client "$SHARDS"
    else
        mpiexec $HF_ARG -n "$NP" $PY src/federated.py --algo "$algo" --split "$SPLIT" \
            --seed "$SEED" --clients "$CLIENTS" --frac "$FRAC" --rounds "$ROUNDS" \
            --local-epochs "$LOCAL_EPOCHS" --lr "$LR" --batch-size "$BATCH" \
            --mu "$mu" --shards-per-client "$SHARDS"
    fi
}

echo "############ 0/4  dataset ############"
$PY scripts/download_mnist.py

echo "############ 1/4  centralized baseline (the oracle) ############"
$PY src/centralized.py --epochs "$CEPOCHS" --seed "$SEED" --lr "$LR" --batch-size "$BATCH"

echo "############ 2/4  FedAvg  (mu = 0) ############"
run_fed fedavg 0.0

echo "############ 3/4  FedProx (mu = $MU) ############"
run_fed fedprox "$MU"

echo "############ 4/4  chart + summary ############"
$PY src/plot_results.py --seed "$SEED" --split "$SPLIT"

echo
echo "DONE. See results/accuracy_per_round.png and results/summary.json"
