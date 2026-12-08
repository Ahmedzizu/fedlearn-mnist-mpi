"""
Load cached MNIST and split it across clients.

Two split strategies:
  * iid_split     : every client gets a random, balanced slice (all 10 digits).
  * noniid_split  : the "pathological" sharding from the FedAvg paper
                    (McMahan et al., 2017). Data is sorted by label and cut into
                    shards; each client gets only a FEW shards, so each client
                    ends up owning only ~2 digit classes. This is the hard,
                    realistic case that makes client drift (and FedProx) matter.
"""
from __future__ import annotations

import os

import numpy as np

_DATA = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "mnist.npz"
)


def load_mnist(normalize=True):
    if not os.path.exists(_DATA):
        raise FileNotFoundError(
            f"{_DATA} not found. Run:  python scripts/download_mnist.py"
        )
    d = np.load(_DATA)
    x_train = d["x_train"].astype(np.float64)
    y_train = d["y_train"].astype(np.int64)
    x_test = d["x_test"].astype(np.float64)
    y_test = d["y_test"].astype(np.int64)
    if normalize:
        x_train /= 255.0
        x_test /= 255.0
    return x_train, y_train, x_test, y_test


def iid_split(y, n_clients, seed):
    """Return a list of index-arrays, one per client (balanced / IID)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    return [idx[c::n_clients].copy() for c in range(n_clients)]


def noniid_split(y, n_clients, shards_per_client, seed):
    """
    Pathological non-IID sharding. Same `seed` => same split on every process,
    which is why all MPI ranks can compute the split locally and still agree.
    """
    rng = np.random.default_rng(seed)
    n_shards = n_clients * shards_per_client
    order = np.argsort(y, kind="stable")            # indices sorted by digit label
    shards = np.array_split(order, n_shards)         # contiguous (nearly single-label) shards
    shard_order = rng.permutation(n_shards)          # shuffle which client gets which shard
    clients = []
    for c in range(n_clients):
        chosen = shard_order[c * shards_per_client:(c + 1) * shards_per_client]
        clients.append(np.concatenate([shards[s] for s in chosen]))
    return clients


def label_histogram(y, client_indices):
    """How many of each digit (0-9) each client owns -> used to visualise non-IID-ness."""
    return [np.bincount(y[ix], minlength=10).tolist() for ix in client_indices]
