# Federated Learning on MNIST with MPI

> **Distributed Computing — Capstone Project.** A privacy-preserving machine-learning
> system that trains a handwritten-digit classifier **across many clients**, each holding
> different data, and aggregates their models on a central server — distributed with **MPI**,
> runnable on a real **Docker cluster**, and proven to match a non-distributed reference.

<p align="center">
  <img src="results/accuracy_per_round.png" alt="Accuracy per round — FedAvg vs FedProx" width="760">
</p>

Instead of collecting everyone's data on one machine, **federated learning** keeps the data
where it lives and only exchanges model weights. Each round, the server sends the current
global model to a subset of clients, each client trains on its *own* local data, and the
server averages the returned models. This is how banks detect fraud and how phones improve
keyboards without uploading private data.

This project implements that end-to-end **from scratch in NumPy** (no PyTorch/TensorFlow),
distributes it with **`mpi4py`**, and validates it against the course requirements: it runs
on a cluster, its result is **bit-for-bit identical** to a single-machine oracle, and it gets
**faster** as we add processes.

---

## Results at a glance

All numbers are from real runs on this repository with a fixed seed (`--seed 42`), so they
reproduce exactly. The interactive version — every command with its captured output — is in
**[`showcase/index.html`](showcase/index.html)** (open it in any browser, no server needed).

| Model | Setup | Final test accuracy |
|---|---|---|
| **Centralized baseline** | 1 machine, all data, 15 epochs | **97.71%** |
| **FedAvg** | 10 non-IID clients, 30 rounds | **83.12%** |
| **FedProx** (μ = 0.1) | same, + proximal term | **82.33%** |

**Correctness — distributed equals sequential** (course requirement #3):

| Algorithm | Sequential oracle | MPI (6 processes) | Max difference over all 30 rounds |
|---|---|---|---|
| FedAvg | 83.12% | 83.12% | **0.0** |
| FedProx | 82.33% | 82.33% | **0.0** |

**Scaling — same result, less time** (course requirement #4), identical 30-round FedAvg run:

| Processes | Layout | Wall time | Speedup | Final accuracy |
|---:|---|---:|---:|---:|
| 2 | 1 server + 1 worker | 20.82 s | 1.00× | 83.12% |
| 3 | 1 server + 2 workers | 14.52 s | 1.43× | 83.12% |
| 4 | 1 server + 3 workers | 13.19 s | 1.58× | 83.12% |
| 6 | 1 server + 5 workers | 12.59 s | **1.65×** | 83.12% |

---

## How it works

### 1. The model — a 2-layer MLP, hand-written in NumPy
`784 → 128 (ReLU) → 10 (softmax)`, cross-entropy loss, plain SGD. Writing it from scratch
keeps every line explainable in the discussion and makes the whole model a single flat
float64 vector (`flatten`/`unflatten`), which is exactly what we send over MPI.
→ [`src/model.py`](src/model.py)

### 2. Non-IID data — the hard, realistic case
MNIST is sorted by label and cut into shards; each client gets only **2 shards**, so each
client owns roughly **2 of the 10 digit classes**. This "pathological" split (from the FedAvg
paper) is what makes client drift — and therefore FedProx — meaningful.
→ [`src/datasets.py`](src/datasets.py)

### 3. FedAvg — the baseline algorithm
Each round the server samples a fraction of clients, each trains locally for a few epochs, and
the server takes a **sample-weighted average** of their models.
→ `aggregate()` in [`src/fedcore.py`](src/fedcore.py)

### 4. FedProx — the extension
FedProx adds a single **proximal term** to each client's local objective to stop its model
from drifting too far from the global one:

```
h(w) = F_local(w) + (μ / 2) · ‖ w − w_global ‖²
```

whose extra gradient is exactly `μ · (w − w_global)` — literally one line of code. **FedAvg is
exactly FedProx with μ = 0.** → `local_train()` in [`src/model.py`](src/model.py)

### 5. The distributed design (MPI)
- **rank 0** is the **server / aggregator / evaluator**; **ranks 1…N** are **workers**.
- Logical clients are spread across workers (`client % n_workers`). Changing the number of
  processes changes **who** computes a client, never the result.
- **Partial participation uses `Comm.Split`**: every round, the server plus the workers that
  hold a selected client form a fresh sub-communicator, run the round, then dissolve it —
  groups form and dissolve each round, exactly like the labs.
→ [`src/federated.py`](src/federated.py)

### 6. Why the distributed run equals the single-machine run
Both the MPI driver and the sequential **oracle** call the *same* core functions with the
*same* seeds: a per-`(client, round)` RNG that is independent of the process layout, and an
aggregation that **sorts updates by client id** before summing. So the floating-point result
is independent of how many processes ran it. The oracle ([`src/simulate.py`](src/simulate.py))
is our non-distributed reference.

---

## Repository structure

```
.
├── README.md                     # this file
├── requirements.txt              # numpy, matplotlib, mpi4py
├── requirements-local.txt        # self-contained MPICH for no-sudo local MPI
├── src/
│   ├── model.py                  # NumPy MLP + local training (FedAvg / FedProx)
│   ├── datasets.py               # MNIST loader + IID / non-IID client split
│   ├── fedcore.py                # shared federated helpers (aggregation, seeding, config)
│   ├── federated.py              # DISTRIBUTED driver (MPI, Comm.Split)
│   ├── simulate.py               # SEQUENTIAL oracle (1 process, no MPI) — the reference
│   └── centralized.py            # centralized (non-federated) baseline
├── scripts/
│   ├── download_mnist.py         # cache MNIST once -> data/mnist.npz
│   ├── env.sh                    # activate .venv + MPI env for local runs
│   ├── plot_results.py           # build results/accuracy_per_round.png
│   ├── build_showcase.py         # build showcase/index.html from real results
│   └── build_showcase_template.py
├── docker/
│   ├── Dockerfile                # cluster node image (Python + OpenMPI + SSH)
│   ├── docker-compose.yml        # 3-node cluster (node1 master + node2/3 workers)
│   └── hostfile                  # 3 nodes × 2 slots = 6 ranks
├── data/                         # mnist.npz (git-ignored; regenerate with the script)
├── results/                      # run artifacts (JSON) + accuracy_per_round.png
│   └── logs/                     # captured console output
└── showcase/
    └── index.html                # interactive "command → output" results page
```

---

## Getting started

### Prerequisites
- **Python 3.10+** and `pip`
- For the distributed run: either **Docker** (recommended — it *is* the cluster) or a local MPI
  runtime. For the sequential/centralized parts you only need NumPy.

### Step 1 — get the data (once, needs internet)
```bash
python scripts/download_mnist.py      # writes data/mnist.npz
```

### Step 2 — run it

You have three ways to run, from easiest to most "real":

**(a) Sequential / centralized — only needs NumPy (no MPI):**
```bash
python src/centralized.py --epochs 15 --seed 42
python src/simulate.py   --algo fedavg  --split noniid --seed 42
python src/simulate.py   --algo fedprox --split noniid --seed 42 --mu 0.1
```

**(b) Distributed on the Docker cluster (recommended for the "cluster" demo):**
```bash
docker compose -f docker/docker-compose.yml up -d --build
docker compose -f docker/docker-compose.yml exec -u mpiuser node1 \
    mpiexec --hostfile docker/hostfile -n 6 \
    python src/federated.py --algo fedavg --split noniid --seed 42
docker compose -f docker/docker-compose.yml down
```

**(c) Distributed locally without root** (self-contained MPICH in a virtualenv):
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-local.txt   # MPICH first
.venv/bin/pip install -r requirements.txt         # then numpy / matplotlib / mpi4py
.venv/bin/mpiexec -n 6 .venv/bin/python src/federated.py --algo fedavg --split noniid --seed 42
```

### Step 3 — see the results
```bash
python scripts/plot_results.py        # -> results/accuracy_per_round.png
python scripts/build_showcase.py      # -> showcase/index.html
```
Then open **`showcase/index.html`** in a browser: a clickable list of every command with its
real output, the accuracy chart, the timing table, and the correctness proof.

---

## Reproducing the headline numbers

Every number above is tied to an exact command (course requirement: *reproducibility*).

| Command | Produces |
|---|---|
| `python src/centralized.py --epochs 15 --seed 42` | Centralized **97.71%** |
| `python src/simulate.py --algo fedavg --split noniid --seed 42` | FedAvg **83.12%** |
| `python src/simulate.py --algo fedprox --split noniid --seed 42 --mu 0.1` | FedProx **82.33%** |
| `mpiexec -n 6 python src/federated.py --algo fedavg --split noniid --seed 42` | Same **83.12%**, distributed |
| `for N in 2 3 4 6; do mpiexec -n $N python src/federated.py --algo fedavg --split noniid --seed 42 --quiet; done` | Timing table |

---

## Results & analysis

- **Federated vs centralized.** Centralized training reaches 97.7%. Under a hard **non-IID**
  split (each client sees ~2 digits) FedAvg still reaches **83.1%** while never pooling the
  data — the expected gap between "all data in one place" and "privacy-preserving federated".
- **The curves are noisy.** Because only 5 of 10 clients are sampled per round and each holds
  very skewed data, round-to-round accuracy swings (e.g. 85% → 76% → 81%). The *trend* is what
  matters.
- **FedProx did not beat FedAvg here (82.33% vs 83.12%) — and that is a valid result.** With a
  *mild* non-IID split and only **one** local epoch, clients barely drift during a round, so
  the proximal term has little drift to correct and mostly adds a small pull back toward the
  (still imperfect) global model. FedProx's advantage shows up when heterogeneity and local
  computation are larger (more local epochs, fewer shards per client). This matches the
  literature and the assignment's note that a measured "no improvement", explained, is a
  correct finding.
- **Scaling is real but sub-linear.** Going from 2 → 6 processes cuts wall time from 20.8 s to
  12.6 s (**1.65×**). It is sub-linear because the server's evaluation and aggregation are
  serial and only a handful of clients train each round — a textbook case of Amdahl's law.

---

## Course requirements — where each is satisfied

| # | Requirement | How this project meets it |
|---|---|---|
| 1 | A distributed tool | **MPI** via `mpi4py` — `src/federated.py` |
| 2 | Runs on a cluster | 3-node **Docker** cluster — `docker/` |
| 3 | Result matches a non-distributed version | MPI history == oracle history, **max diff 0.0** — `src/simulate.py` |
| 4 | Timing with different process counts | 2/3/4/6 processes, **1.65×** speedup — timing table |
| 5 | A real problem, found and fixed with evidence | See *Engineering problems we solved* below |
| ⭐ | (Bonus) extension on top of the baseline | **FedProx** proximal term — one line in `src/model.py` |

---

## Engineering problems we solved

1. **"6 processes must give the same answer as 2."** A naive implementation ties the random
   numbers and the aggregation order to the process layout, so a 6-process run silently differs
   from a 2-process run. **Fix:** a deterministic RNG keyed on `(seed, client, round)` and an
   aggregation that **sorts by client id** before summing. *Evidence:* `client_rng()` and
   `aggregate()` in `src/fedcore.py`, and the measured **max difference of 0.0** between the MPI
   and sequential histories.
2. **OpenMPI refuses to run as root.** Inside the container the default user is root, and
   `mpiexec` aborts. **Fix:** the image creates a non-root `mpiuser` with passwordless SSH so
   `mpiexec` can launch across nodes. *Evidence:* `docker/Dockerfile`, and we run with
   `exec -u mpiuser`.
3. **Running MPI on a machine with no system MPI and no root.** **Fix:** a self-contained
   **MPICH** wheel installed into a virtualenv (`requirements-local.txt`) gives a working
   `mpiexec` without `apt`/`sudo`.
4. **Reproducible, offline data.** MNIST is cached once to `data/mnist.npz` so every node and
   every teammate uses identical bytes and the cluster can run with no internet.
   *Evidence:* `scripts/download_mnist.py`.

---

## Team & contributions

The project is split into **7 independent areas**, one per team member, so each person
commits their own part from their own GitHub account (the areas map to distinct files to keep
individual contributions clear in the commit history).

| # | Member | Area | Key files |
|---|---|---|---|
| 1 | **Ahmed Zizu** | Neural-network model (from-scratch NumPy MLP) + centralized baseline | `src/model.py`, `src/centralized.py` |
| 2 | **Abdelrahman** | Data pipeline: MNIST loader + non-IID client partitioning | `scripts/download_mnist.py`, `src/datasets.py` |
| 3 | **Ali Abdeltawab** | FedAvg aggregation + FedProx proximal term + **sequential (serial) oracle** | `src/fedcore.py`, `src/simulate.py` |
| 4 | **Ammar Tarek Salama** | Distributed MPI engine (server/workers, `Comm.Split` partial participation) | `src/federated.py` |
| 5 | **_(member 5 — name)_** | Cluster & DevOps: Docker cluster + timing-vs-processes study + reproducible setup | `docker/`, `scripts/env.sh`, `requirements-local.txt` |
| 6 | **_(member 6 — name)_** | Results & visualization: accuracy-per-round chart + FedAvg-vs-FedProx analysis | `scripts/plot_results.py`, `results/` |
| 7 | **_(member 7 — name)_** | Interactive results page + project documentation | `scripts/build_showcase.py`, `scripts/build_showcase_template.py`, `showcase/`, `README.md` |

> Fill in the three new members' real names above. Each member should make at least one commit
> to their own area from their own account — the TA grades individual contributions by comparing
> the commit history against this table.

---

## References
- McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data*
  (**FedAvg**), AISTATS 2017.
- Li et al., *Federated Optimization in Heterogeneous Networks* (**FedProx**), MLSys 2020 —
  §3, the proximal term μ.
