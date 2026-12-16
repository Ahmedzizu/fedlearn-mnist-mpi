"""
Build the self-contained results page:  showcase/index.html

It reads the REAL run artifacts in results/ (JSON + captured logs) and bakes
them into a single offline HTML file. Each project command becomes a clickable
card; opening a card reveals the exact command, what it does, its captured
terminal output, and the result (final accuracy, a timing table, the match
proof, or the accuracy-per-round chart).

Run (after the runs in results/ exist):
    python scripts/build_showcase.py
Output:
    showcase/index.html
"""
from __future__ import annotations

import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
RES = os.path.join(PROJECT, "results")
LOGS = os.path.join(RES, "logs")
OUT_DIR = os.path.join(PROJECT, "showcase")

_SCAFFOLD = re.compile(r"^=====.*=====\s*$")


def read_json(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def read_log(name):
    path = os.path.join(LOGS, name)
    if not os.path.exists(path):
        return "(log not found: %s)" % name
    with open(path) as f:
        lines = [ln.rstrip("\n") for ln in f]
    # drop our own "===== ... =====" scaffold lines
    lines = [ln for ln in lines if not _SCAFFOLD.match(ln)]
    # trim leading/trailing blank lines
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def pct(x):
    return None if x is None else round(x * 100, 2)


def main():
    centralized = read_json("centralized_seed42.json")
    fedavg = read_json("fedavg_noniid_seed42.json")
    fedprox = read_json("fedprox_noniid_seed42.json")
    fedavg_mpi = read_json("fedavg_noniid_seed42_mpi.json")
    fedprox_mpi = read_json("fedprox_noniid_seed42_mpi.json")

    # ---- timing table (procs, workers, wall, speedup, final_acc) ----
    timing = []
    for f in sorted(glob.glob(os.path.join(RES, "_timing_np*.json")),
                    key=lambda p: int(re.search(r"np(\d+)", p).group(1))):
        d = json.load(open(f))
        timing.append({
            "procs": d["n_processes"], "workers": d["n_workers"],
            "wall": round(d["wall_time_sec"], 2), "acc": pct(d["final_accuracy"]),
        })
    if timing:
        slowest = max(r["wall"] for r in timing)
        for r in timing:
            r["speedup"] = round(slowest / r["wall"], 2)

    # ---- correctness: distributed history == sequential history ----
    def max_abs_diff(a, b):
        if not a or not b:
            return None
        return max(abs(x - y) for x, y in zip(a, b))

    match = []
    if fedavg and fedavg_mpi:
        match.append({
            "algo": "FedAvg",
            "seq": pct(fedavg["final_accuracy"]),
            "mpi": pct(fedavg_mpi["final_accuracy"]),
            "max_abs_diff": max_abs_diff(fedavg["history"], fedavg_mpi["history"]),
        })
    if fedprox and fedprox_mpi:
        match.append({
            "algo": "FedProx",
            "seq": pct(fedprox["final_accuracy"]),
            "mpi": pct(fedprox_mpi["final_accuracy"]),
            "max_abs_diff": max_abs_diff(fedprox["history"], fedprox_mpi["history"]),
        })

    # ---- chart series ----
    chart = {
        "rounds": list(range(1, len(fedavg["history"]) + 1)),
        "fedavg": [round(x * 100, 2) for x in fedavg["history"]],
        "fedprox": [round(x * 100, 2) for x in fedprox["history"]],
        "centralized_final": pct(centralized["final_accuracy"]),
        "mu": fedprox["mu"],
    }

    # ---- command cards ----
    commands = [
        {
            "id": "download",
            "tag": "Setup",
            "title": "Download & cache the MNIST dataset",
            "cmd": "python scripts/download_mnist.py",
            "what": "Fetches the 70,000 handwritten-digit images once and caches them as "
                    "data/mnist.npz so every teammate and every MPI node uses the exact "
                    "same bytes (reproducibility) and the cluster can run fully offline.",
            "output": read_log("download.log"),
            "result": None,
        },
        {
            "id": "centralized",
            "tag": "Baseline",
            "title": "Centralized training (the non-distributed reference)",
            "cmd": "python src/centralized.py --epochs 15 --seed 42",
            "what": "Trains the same 784–128–10 network the traditional way: one machine, "
                    "all the data together. This is the upper-bound accuracy the federated "
                    "runs are compared against.",
            "output": read_log("centralized.log"),
            "result": {"type": "badge", "label": "Final test accuracy",
                       "value": f"{pct(centralized['final_accuracy'])}%"},
        },
        {
            "id": "fedavg-seq",
            "tag": "FedAvg",
            "title": "FedAvg — sequential run (single process, no MPI)",
            "cmd": "python src/simulate.py --algo fedavg --split noniid --seed 42",
            "what": "Runs the full federated algorithm in one plain Python loop over 10 "
                    "non-IID clients, 30 rounds, 5 clients sampled per round. Because it "
                    "shares the same core + seeds as the MPI version, it is the oracle we "
                    "check the distributed run against.",
            "output": read_log("fedavg_oracle.log"),
            "result": {"type": "badge", "label": "Final test accuracy",
                       "value": f"{pct(fedavg['final_accuracy'])}%"},
        },
        {
            "id": "fedprox-seq",
            "tag": "FedProx",
            "title": "FedProx — sequential run (the extension)",
            "cmd": "python src/simulate.py --algo fedprox --split noniid --seed 42 --mu 0.1",
            "what": "Same as FedAvg plus the proximal term μ·‖w − w_global‖² added to each "
                    "client's local loss (one line), which fights client drift under "
                    "non-IID data. FedAvg is exactly FedProx with μ = 0.",
            "output": read_log("fedprox_oracle.log"),
            "result": {"type": "badge", "label": "Final test accuracy",
                       "value": f"{pct(fedprox['final_accuracy'])}%"},
        },
        {
            "id": "fedavg-mpi",
            "tag": "Distributed",
            "title": "FedAvg — distributed on the MPI cluster",
            "cmd": "mpiexec -n 6 python src/federated.py --algo fedavg --split noniid --seed 42",
            "what": "The real distributed run: 6 processes = 1 server (rank 0) + 5 workers. "
                    "Logical clients are spread across workers; each round the server picks "
                    "participants and a fresh sub-communicator is formed with Comm.Split and "
                    "then dissolved. Changing the process count changes WHO computes a client, "
                    "not the result.",
            "output": read_log("fedavg_mpi.log"),
            "result": {"type": "badge", "label": "Final test accuracy",
                       "value": f"{pct(fedavg_mpi['final_accuracy'])}%"} if fedavg_mpi else None,
        },
        {
            "id": "fedprox-mpi",
            "tag": "Distributed",
            "title": "FedProx — distributed on the MPI cluster",
            "cmd": "mpiexec -n 6 python src/federated.py --algo fedprox --split noniid --seed 42 --mu 0.1",
            "what": "The extension running distributed across the same 6-process cluster.",
            "output": read_log("fedprox_mpi.log"),
            "result": {"type": "badge", "label": "Final test accuracy",
                       "value": f"{pct(fedprox_mpi['final_accuracy'])}%"} if fedprox_mpi else None,
        },
        {
            "id": "match",
            "tag": "Correctness",
            "title": "Proof: the distributed result matches the sequential oracle",
            "cmd": "# compare results/<algo>_noniid_seed42.json  (sequential)\n"
                   "# with    results/<algo>_noniid_seed42_mpi.json (MPI)",
            "what": "Course requirement: the distributed output must equal a non-distributed "
                    "reference. The two runs share the same seeds, per-(client,round) RNG and "
                    "a client-id-sorted aggregation, so their whole accuracy histories are "
                    "bit-for-bit identical.",
            "output": None,
            "result": {"type": "match", "rows": match},
        },
        {
            "id": "timing",
            "tag": "Scaling",
            "title": "Timing vs. number of processes (same result, less time)",
            "cmd": "for N in 2 3 4 6; do mpiexec -n $N python src/federated.py "
                   "--algo fedavg --split noniid --seed 42 --quiet; done",
            "what": "The same 30-round FedAvg run on 2, 3, 4 and 6 processes. The final "
                    "accuracy is identical every time; only the wall-clock time changes — "
                    "more workers share the per-round client training, so the run gets faster.",
            "output": read_log("timing.log"),
            "result": {"type": "timing", "rows": timing},
        },
        {
            "id": "chart",
            "tag": "Result",
            "title": "Accuracy per round — FedAvg vs FedProx (the required chart)",
            "cmd": "python scripts/plot_results.py   # saves results/accuracy_per_round.png",
            "what": "The single chart required for the discussion: global test accuracy at "
                    "every communication round for FedAvg and FedProx (same seed), with the "
                    "centralized baseline as a dashed reference line.",
            "output": None,
            "result": {"type": "chart"},
        },
    ]

    data = {
        "meta": {
            "title": "Federated Learning on MNIST with MPI",
            "subtitle": "Distributed Computing — Capstone project",
            "seed": fedavg["seed"],
            "rounds": fedavg["rounds"],
            "clients": fedavg["clients"],
            "participants": fedavg["participants_per_round"],
            "split": fedavg["split"],
            "model": "784 → 128 → 10 MLP (pure NumPy)",
        },
        "summary": {
            "centralized": pct(centralized["final_accuracy"]),
            "fedavg": pct(fedavg["final_accuracy"]),
            "fedprox": pct(fedprox["final_accuracy"]),
            "best_speedup": max((r["speedup"] for r in timing), default=None),
        },
        "chart": chart,
        "commands": commands,
    }

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "index.html")
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")  # never break </script>
    tpl = TEMPLATE.replace("/*__DATA__*/null", blob)
    with open(out, "w", encoding="utf-8") as f:
        f.write(tpl)
    print("wrote", out, f"({os.path.getsize(out)} bytes)")


# The HTML/CSS/JS template is defined in build_showcase_template.py to keep this
# file focused on data; it is imported here.
from build_showcase_template import TEMPLATE  # noqa: E402

if __name__ == "__main__":
    main()
