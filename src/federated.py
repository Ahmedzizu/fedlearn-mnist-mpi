"""
DISTRIBUTED federated learning with MPI (mpi4py).

Topology
  rank 0            = the SERVER / aggregator (and evaluator)
  rank 1 .. size-1  = WORKER processes (the cluster nodes)

Logical clients (data partitions) are spread across the workers:
  worker w owns every client c with  (c % n_workers == w).
Changing the number of processes changes WHO computes a client, not the result
-> the final accuracy is identical to the sequential oracle (requirement #3),
while the wall-clock time goes down with more processes (requirement #4).

Partial participation uses MPI Comm.Split: every round, the server + the workers
that hold at least one selected client form a fresh sub-communicator, do the
round inside it, then dissolve it. Groups form and dissolve each round -- exactly
the behaviour practised in the labs.

Run (1 server + 5 workers, 10 clients => 2 clients per worker):
  mpiexec -n 6 python src/federated.py --algo fedavg  --split noniid --seed 42
  mpiexec -n 6 python src/federated.py --algo fedprox --split noniid --seed 42 --mu 0.1
"""
from __future__ import annotations

import argparse

import numpy as np
from mpi4py import MPI

import datasets as D
import fedcore as F
import model as M


def owner(client_id, n_workers):
    return client_id % n_workers


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    n_workers = size - 1

    ap = argparse.ArgumentParser(description="Distributed federated learning (MPI)")
    F.add_common_args(ap)
    args = ap.parse_args()

    if n_workers < 1:
        if rank == 0:
            print("ERROR: need at least 2 processes (1 server + >=1 worker). "
                  "Example: mpiexec -n 6 python src/federated.py")
        return

    mu = F.effective_mu(args)
    layer_sizes = [784, args.hidden, 10]

    # Every rank loads data and computes the SAME split (deterministic by seed).
    x_train, y_train, x_test, y_test = D.load_mnist()
    if args.split == "noniid":
        parts = D.noniid_split(y_train, args.clients, args.shards_per_client, seed=args.seed)
    else:
        parts = D.iid_split(y_train, args.clients, seed=args.seed)

    # Each worker keeps only the client shards it owns.
    my_clients = {}
    if rank != 0:
        widx = rank - 1
        for c in range(args.clients):
            if owner(c, n_workers) == widx:
                ix = parts[c]
                my_clients[c] = (x_train[ix], y_train[ix])

    # Shared starting model (same seed everywhere; server is the source of truth).
    g_params = M.init_params(layer_sizes, seed=args.seed)
    shapes = M.param_shapes(g_params)
    global_w = M.flatten(g_params)

    part_rng = np.random.default_rng(args.seed + 12345)   # identical on every run
    m = F.participants_per_round(args)

    history = []
    comm.Barrier()
    t0 = MPI.Wtime()

    for r in range(args.rounds):
        # 1) server picks the participating clients, tells everyone
        selected = F.select_participants(part_rng, args.clients, m) if rank == 0 else None
        selected = comm.bcast(selected, root=0)

        # 2) which of MY clients are in this round?
        my_sel = [] if rank == 0 else [c for c in selected if owner(c, n_workers) == (rank - 1)]
        participate = (rank == 0) or (len(my_sel) > 0)

        # 3) build the round's communicator (server + active workers only)
        color = 0 if participate else MPI.UNDEFINED
        key = 0 if rank == 0 else rank                     # keep server as sub-rank 0
        sub = comm.Split(color, key)

        if sub != MPI.COMM_NULL:
            # 4) server broadcasts the current global model to the active workers
            global_w = sub.bcast(global_w if rank == 0 else None, root=0)

            # 5) each active worker trains all of its selected clients locally
            if rank != 0:
                ups = []
                for c in my_sel:
                    Xc, yc = my_clients[c]
                    w_c = M.local_train(
                        global_w, shapes, Xc, yc,
                        epochs=args.local_epochs, lr=args.lr,
                        batch_size=args.batch_size, mu=mu,
                        rng=F.client_rng(args.seed, c, r),
                    )
                    ups.append((c, w_c, int(Xc.shape[0])))
                payload = ups
            else:
                payload = None

            # 6) gather every client's update back to the server
            gathered = sub.gather(payload, root=0)

            # 7) server performs FedAvg aggregation
            if rank == 0:
                flat_updates = []
                for g in gathered:
                    if g:
                        flat_updates.extend(g)
                global_w = F.aggregate(flat_updates)

            sub.Free()                                      # dissolve the group

        # 8) server evaluates + logs this round
        if rank == 0:
            acc = M.accuracy(M.unflatten(global_w, shapes), x_test, y_test)
            history.append(acc)
            if not args.quiet:
                print(f"[{args.algo:7s} | MPI x{size}] round {r + 1:3d}/{args.rounds}  "
                      f"acc={acc:.4f}  selected={selected}", flush=True)

    comm.Barrier()
    wall = MPI.Wtime() - t0

    if rank == 0:
        record = F.build_config(args, n_processes=size, n_workers=n_workers,
                                wall_time=wall, history=history)
        record["runner"] = "mpi"
        out = args.out or F.default_out(args)
        F.save(record, out)
        print(f"\nDONE {args.algo} [MPI, {size} procs]: final acc={history[-1]:.4f}  "
              f"wall={wall:.2f}s  -> {out}")


if __name__ == "__main__":
    main()
