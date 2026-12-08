"""
CENTRALIZED baseline -- the "traditional" way: one machine, all the data, no
federation. This is the upper-reference line we compare the federated runs against.

Same model, same seed as the federated runs, so the comparison is fair.

Run:
  python src/centralized.py --epochs 15 --seed 42
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import datasets as D
import fedcore as F
import model as M


def main():
    ap = argparse.ArgumentParser(description="Centralized (non-federated) baseline")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--out", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    x_train, y_train, x_test, y_test = D.load_mnist()
    params = M.init_params([784, args.hidden, 10], seed=args.seed)
    shapes = M.param_shapes(params)
    w = M.flatten(params)

    rng = np.random.default_rng(args.seed)
    n = x_train.shape[0]
    history = []
    t0 = time.time()
    for e in range(args.epochs):
        perm = rng.permutation(n)
        for s in range(0, n, args.batch_size):
            idx = perm[s:s + args.batch_size]
            _, grads = M.loss_and_grads(M.unflatten(w, shapes), x_train[idx], y_train[idx])
            w = w - args.lr * M.flatten(grads)
        acc = M.accuracy(M.unflatten(w, shapes), x_test, y_test)
        history.append(acc)
        if not args.quiet:
            print(f"[centralized] epoch {e + 1:3d}/{args.epochs}  acc={acc:.4f}", flush=True)
    wall = time.time() - t0

    os.makedirs(F.RESULTS_DIR, exist_ok=True)
    out = args.out or os.path.join(F.RESULTS_DIR, f"centralized_seed{args.seed}.json")
    record = {
        "algo": "centralized", "epochs": args.epochs, "lr": args.lr,
        "batch_size": args.batch_size, "seed": args.seed, "hidden": args.hidden,
        "wall_time_sec": wall, "final_accuracy": history[-1], "history": history,
    }
    with open(out, "w") as f:
        json.dump(record, f, indent=2)
    print(f"\nDONE centralized: final acc={history[-1]:.4f}  wall={wall:.2f}s  -> {out}")


if __name__ == "__main__":
    main()
