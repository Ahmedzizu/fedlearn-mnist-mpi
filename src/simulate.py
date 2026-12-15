"""
SEQUENTIAL ORACLE  -- one process, no MPI.

Runs the exact same federated algorithm as federated.py, but in a single plain
Python loop. Because it shares fedcore.py (same seeds, same aggregation), it
produces the SAME accuracy history as the distributed MPI run.

Uses:
  1. Generate results on any machine, even one without MPI installed.
  2. Serve as the "non-distributed reference" (course requirement #3): compare its
     numbers against the MPI run -- they must match.

Run:
  python src/simulate.py --algo fedavg  --split noniid --seed 42
  python src/simulate.py --algo fedprox --split noniid --seed 42 --mu 0.1
"""
from __future__ import annotations

import argparse
import time

import numpy as np

import datasets as D
import fedcore as F
import model as M


def main():
    ap = argparse.ArgumentParser(description="Sequential federated-learning oracle")
    F.add_common_args(ap)
    args = ap.parse_args()

    mu = F.effective_mu(args)
    layer_sizes = [784, args.hidden, 10]

    x_train, y_train, x_test, y_test = D.load_mnist()
    if args.split == "noniid":
        parts = D.noniid_split(y_train, args.clients, args.shards_per_client, seed=args.seed)
    else:
        parts = D.iid_split(y_train, args.clients, seed=args.seed)
    client_data = [(x_train[ix], y_train[ix]) for ix in parts]

    g_params = M.init_params(layer_sizes, seed=args.seed)
    shapes = M.param_shapes(g_params)
    global_w = M.flatten(g_params)

    part_rng = np.random.default_rng(args.seed + 12345)
    m = F.participants_per_round(args)

    history = []
    t0 = time.time()
    for r in range(args.rounds):
        selected = F.select_participants(part_rng, args.clients, m)
        updates = []
        for c in selected:
            Xc, yc = client_data[c]
            w_c = M.local_train(
                global_w, shapes, Xc, yc,
                epochs=args.local_epochs, lr=args.lr,
                batch_size=args.batch_size, mu=mu, rng=F.client_rng(args.seed, c, r),
            )
            updates.append((c, w_c, int(Xc.shape[0])))
        global_w = F.aggregate(updates)
        acc = M.accuracy(M.unflatten(global_w, shapes), x_test, y_test)
        history.append(acc)
        if not args.quiet:
            print(f"[{args.algo:7s} | SEQ] round {r + 1:3d}/{args.rounds}  "
                  f"acc={acc:.4f}  selected={selected}", flush=True)
    wall = time.time() - t0

    record = F.build_config(args, n_processes=1, n_workers=1, wall_time=wall, history=history)
    record["runner"] = "sequential"
    out = args.out or F.default_out(args)
    F.save(record, out)
    print(f"\nDONE {args.algo} [sequential]: final acc={history[-1]:.4f}  "
          f"wall={wall:.2f}s  -> {out}")


if __name__ == "__main__":
    main()
