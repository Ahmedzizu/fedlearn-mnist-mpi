# Federated Learning on MNIST with MPI

> **Distributed Computing — Capstone Project.** A privacy-preserving machine-learning system that
> trains a handwritten-digit classifier **across many clients**, each holding different data, and
> aggregates their models on a central server — built from scratch in NumPy, distributed with **MPI**,
> runnable on a real **Docker cluster**, and validated against a non-distributed reference.

<p align="center">
  <img src="results/accuracy_per_round.png" alt="Accuracy per round — FedAvg vs FedProx" width="760">
</p>

Instead of collecting everyone's data on one machine, **federated learning** keeps the data where it
lives and only exchanges model weights. Each round the server sends the global model to a subset of
clients, each client trains on its *own* local data, and the server averages the returned models. This
is how banks detect fraud and how phones improve keyboards without uploading private data.

This project implements that end-to-end, then stress-tests it in the hardest setting — **extreme
non-IID** data where each client sees essentially **one digit** — to study when the **FedProx**
extension actually helps.

---

## Results at a glance

All numbers come from real runs with a fixed seed (`--seed 42`), so they reproduce exactly. Two ways
to read them: the written report in **[`docs/index.html`](docs/index.html)** and the interactive,
click-through page in **[`showcase/index.html`](showcase/index.html)** (open either in a browser).

**Setting:** non-IID, **1 digit per client**, 10 clients, 5 sampled/round, 15 local epochs, 20 rounds.
Headline metric = **mean accuracy over the last 10 rounds** (robust to partial-participation noise).

| Model | Accuracy (last-10 mean) | Final round | Round-to-round std |
|---|---|---|---|
| **Centralized baseline** | — | **97.71%** | — |
| **FedAvg** | **57.88%** | 65.09% | 5.46 |
| **FedProx** (μ=0.5) | **54.01%** | 59.27% | **4.05** |

**The key finding — FedProx trades accuracy for stability.** Under this extreme heterogeneity, raising
the proximal strength μ *lowers* accuracy a little but also *lowers* the round-to-round variance, i.e.
training becomes steadier:

| μ | Accuracy (last-10) | Std (instability) |
|---:|---:|---:|
| 0 (FedAvg) | 57.88% | 5.46 |
| 0.01 | 55.52% | 4.76 |
| 0.1 | 54.55% | 4.44 |
| 0.5 | 54.01% | 4.05 |
| 1.0 | 53.19% | **3.71** |

This is a measured, well-explained trade-off — a valid scientific result, not a failure. It holds up
across **3 seeds** (FedAvg 58.86% ± 1.12, FedProx 53.91% ± 0.77).

**Scaling — same result, less time** (identical FedAvg run, varying processes):

| Processes | Layout | Wall time | Speedup |
|---:|---|---:|---:|
| 2 | 1 server + 1 worker | 40.9 s | 1.00× |
| 3 | 1 server + 2 workers | 32.9 s | 1.24× |
| 4 | 1 server + 3 workers | 30.9 s | 1.32× |
| 6 | 1 server + 5 workers | 28.1 s | **1.46×** |

The accuracy is identical at every process count — only the time changes.

---

## How it works

1. **Model** — a 2-layer MLP `784 → 128 (ReLU) → 10 (softmax)`, hand-written in NumPy, exposed as one
   flat vector so averaging models over MPI is a plain weighted sum. → [`src/model.py`](src/model.py)
2. **Non-IID split** — MNIST sorted by label and sharded so each client owns ~1 digit class (the
   hardest case). → [`src/datasets.py`](src/datasets.py)
3. **FedAvg** — sample-weighted average of the participating clients' models each round.
   → `aggregate()` in [`src/fedcore.py`](src/fedcore.py)
4. **FedProx** — adds the proximal term `(μ/2)·‖w − w_global‖²` to each client's local loss (one line),
   whose gradient is `μ·(w − w_global)`. FedAvg is exactly FedProx with μ=0. → [`src/model.py`](src/model.py)
5. **Distributed with MPI** — rank 0 is the server/aggregator; ranks 1…N are workers. Partial
   participation each round forms and dissolves a fresh sub-communicator with `Comm.Split`.
   → [`src/federated.py`](src/federated.py)
6. **Correctness** — the MPI driver and the single-process oracle ([`src/simulate.py`](src/simulate.py))
   share the same core, seeds, per-`(client, round)` RNG and a **client-id-sorted** aggregation, so the
   result does not depend on the number of processes. The timing study confirms accuracy is identical
   across 2/3/4/6 processes.

---

## Repository structure

```
.
├── README.md
├── setup.sh                      # one command: env + data + run everything
├── requirements.txt              # numpy, matplotlib, mpi4py
├── requirements-local.txt        # self-contained MPICH for no-sudo local MPI
├── src/
│   ├── model.py                  # NumPy MLP + local training (FedAvg / FedProx)
│   ├── datasets.py               # MNIST loader + non-IID client split
│   ├── fedcore.py                # aggregation, client selection, deterministic seeding
│   ├── federated.py              # DISTRIBUTED driver (MPI, Comm.Split)
│   ├── simulate.py               # SEQUENTIAL oracle (1 process) — the reference
│   ├── centralized.py            # centralized (non-federated) baseline
│   └── plot_results.py           # all figures + results/summary.json
├── scripts/
│   ├── download_mnist.py         # cache MNIST -> data/mnist.npz
│   ├── env.sh                    # activate .venv + MPI env for local runs
│   ├── run_all.sh                # reproduce the main run end-to-end
│   ├── run_experiments.sh        # full suite: μ-sweep + extra seeds + timing
│   └── build_showcase.py (+ _template.py)   # builds showcase/index.html
├── docker/                       # Dockerfile, docker-compose.yml, hostfile (3-node cluster)
├── docs/                         # written HTML report: index / presentation / how-to-run
├── showcase/
│   └── index.html                # interactive "command → result" page
└── results/                      # run artifacts (JSON) + figures (PNG) + summary.json
```

---

## Getting started

### One command (recommended)
```bash
bash setup.sh
```
Creates a virtual-env, installs dependencies, sets up MPI if available (falls back to the sequential
runner, which gives identical numbers), downloads MNIST, runs everything, and draws every figure.

### Manual, step by step
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy matplotlib mpi4py impi-rt      # impi-rt = no-sudo MPI on Linux

python scripts/download_mnist.py
bash scripts/run_all.sh          # main run (FedAvg + FedProx + centralized + figures)
bash scripts/run_experiments.sh  # μ-sweep + seeds 43/44 + timing study
```

### On the Docker cluster (the "real" distributed demo)
```bash
docker compose -f docker/docker-compose.yml up -d --build
docker compose -f docker/docker-compose.yml exec -u mpiuser node1 \
    mpiexec --hostfile docker/hostfile -n 6 \
    python src/federated.py --algo fedprox --seed 42 --mu 0.5 \
    --split noniid --shards-per-client 1 --local-epochs 15 --rounds 20
docker compose -f docker/docker-compose.yml down
```

### See the results
Open **`showcase/index.html`** (interactive) or **`docs/index.html`** (report) in any browser, and
find the numbers in `results/summary.json` and the figures in `results/*.png`.

---

## Reproducing the headline numbers

| Command | Produces |
|---|---|
| `python src/centralized.py --epochs 15 --seed 42` | Centralized **97.71%** |
| `python src/simulate.py --algo fedavg --mu 0.0 --split noniid --seed 42 --shards-per-client 1 --local-epochs 15 --rounds 20` | FedAvg **57.88%** (last-10) |
| `python src/simulate.py --algo fedprox --mu 0.5 --split noniid --seed 42 --shards-per-client 1 --local-epochs 15 --rounds 20` | FedProx **54.01%** (last-10) |
| `mpiexec -n 6 python src/federated.py --algo fedavg --mu 0.0 ...` | Same result, distributed |
| `bash scripts/run_experiments.sh` | μ-sweep, robustness, timing |

---

## Course requirements — where each is satisfied

| # | Requirement | How this project meets it |
|---|---|---|
| 1 | A distributed tool | **MPI** via `mpi4py` — `src/federated.py` |
| 2 | Runs on a cluster | 3-node **Docker** cluster — `docker/` |
| 3 | Result matches a non-distributed version | Shared core + seeds + sorted aggregation; accuracy identical across 2–6 processes — `src/simulate.py` |
| 4 | Timing with different process counts | 2/3/4/6 processes, **1.46×** speedup — `results/timing.json` |
| 5 | A real problem, found and fixed, with evidence | See *Engineering problems we solved* below |
| ⭐ | (Bonus) extension on top of the baseline | **FedProx** proximal term + μ-sweep / robustness study |

---

## Engineering problems we solved

1. **"6 processes must give the same answer as 2."** A naive version ties the random numbers and the
   aggregation order to the process layout, so a 6-process run silently differs from a 2-process run.
   **Fix:** a deterministic RNG keyed on `(seed, client, round)` and a **client-id-sorted** average.
   *Evidence:* `client_rng()` / `aggregate()` in `src/fedcore.py`, and accuracy identical across all
   process counts in `results/timing.json`.
2. **Reading a "no accuracy gain" result correctly.** FedProx scored *below* FedAvg on raw accuracy.
   Instead of hiding it, we ran the μ-sweep and found the real effect — **variance reduction** — and
   reported the trade-off honestly.
3. **Running MPI without root.** `impi-rt` / a self-contained MPICH wheel in the virtual-env gives a
   working `mpiexec` without `sudo` (`requirements-local.txt`, `scripts/env.sh`).
4. **Reproducible, offline data.** MNIST cached once to `data/mnist.npz` so every node uses identical
   bytes and the cluster runs with no internet (`scripts/download_mnist.py`).

---

## Team & contributions (7 members)

The project is split into **7 independent areas**, one per member, mapped to distinct files so each
person's contribution is clear in the commit history.

| # | Member | Area | Key files |
|---|---|---|---|
| 1 | **Ahmed Zizu** | Neural-network model (NumPy MLP) + centralized baseline | `src/model.py`, `src/centralized.py` |
| 2 | **Abdelrahman** | Data pipeline: MNIST loader + non-IID split | `scripts/download_mnist.py`, `src/datasets.py` |
| 3 | **Ali Abdeltawab** | FedAvg aggregation + FedProx proximal term + sequential (serial) oracle | `src/fedcore.py`, `src/simulate.py` |
| 4 | **Ammar Tarek Salama** | Distributed MPI engine (server/workers, `Comm.Split`) | `src/federated.py` |
| 5 | **Ammar Yasser** | Cluster & DevOps: Docker cluster + run scripts + timing study | `docker/`, `setup.sh`, `scripts/run_all.sh`, `scripts/env.sh` |
| 6 | **Abdel Wahab** | Experiments & analysis: μ-sweep + robustness over seeds | `scripts/run_experiments.sh`, `results/` |
| 7 | **Ahmed Hamdy** | Figures, report & interactive page | `src/plot_results.py`, `scripts/build_showcase*.py`, `docs/`, `showcase/`, `README.md` |

---

## References
- McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data* (**FedAvg**), AISTATS 2017.
- Li et al., *Federated Optimization in Heterogeneous Networks* (**FedProx**), MLSys 2020 — §3, the proximal term μ.
