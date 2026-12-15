"""
Shared federated-learning helpers used by BOTH drivers:

  * federated.py  -> the real distributed run on the MPI cluster
  * simulate.py   -> the sequential "oracle" (one process, no MPI)

Because both drivers call these exact functions with the exact same seeds, the
distributed run and the sequential run produce the SAME numbers. That is how we
satisfy course requirement #3 ("result matches a non-distributed version").
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"
)


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--algo", choices=["fedavg", "fedprox"], default="fedavg")
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--clients", type=int, default=10,
                    help="number of LOGICAL clients (data partitions)")
    ap.add_argument("--frac", type=float, default=0.5,
                    help="fraction of clients selected each round (partial participation)")
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--mu", type=float, default=0.1, help="FedProx proximal strength")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", choices=["iid", "noniid"], default="noniid")
    ap.add_argument("--shards-per-client", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--out", default=None)
    ap.add_argument("--quiet", action="store_true")


def effective_mu(args) -> float:
    """FedAvg is exactly FedProx with mu = 0."""
    return args.mu if args.algo == "fedprox" else 0.0


def participants_per_round(args) -> int:
    return max(1, round(args.frac * args.clients))


def select_participants(part_rng, n_clients, m):
    """Server-side choice of which clients take part this round. Sorted for determinism."""
    return sorted(part_rng.choice(n_clients, size=m, replace=False).tolist())


def client_rng(seed, client_id, rnd):
    """A unique, reproducible RNG per (client, round). Independent of mu and of
    the number of processes -> FedAvg vs FedProx differ ONLY by the proximal term,
    and a 6-process run equals a 2-process run."""
    s = (int(seed) * 1_000_003) ^ (int(client_id) * 9176) ^ (int(rnd) * 131)
    return np.random.default_rng(s & 0x7FFFFFFFFFFFFFFF)


def aggregate(updates):
    """
    FedAvg aggregation: sample-weighted average of client models.
    `updates` = list of (client_id, flat_weights, n_samples).
    Sorted by client_id so the floating-point sum is identical regardless of the
    order updates arrived in (i.e. regardless of process count).
    """
    updates = sorted(updates, key=lambda t: t[0])
    total = sum(n for _, _, n in updates)
    agg = np.zeros_like(updates[0][1])
    for _, w, n in updates:
        agg += (n / total) * w
    return agg


def build_config(args, n_processes, n_workers, wall_time, history):
    mu = effective_mu(args)
    return {
        "algo": args.algo,
        "mu": mu,
        "split": args.split,
        "shards_per_client": args.shards_per_client,
        "rounds": args.rounds,
        "clients": args.clients,
        "frac": args.frac,
        "participants_per_round": participants_per_round(args),
        "local_epochs": args.local_epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "hidden": args.hidden,
        "n_processes": n_processes,
        "n_workers": n_workers,
        "wall_time_sec": wall_time,
        "final_accuracy": history[-1] if history else None,
        "history": history,
    }


def default_out(args):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return os.path.join(RESULTS_DIR, f"{args.algo}_{args.split}_seed{args.seed}.json")


def save(record, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(record, f, indent=2)
    return path
