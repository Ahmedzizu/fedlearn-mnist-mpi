"""
A tiny neural network written in pure NumPy (no PyTorch / TensorFlow).

Why from scratch?
- The course is about DISTRIBUTED computing, not deep learning. A small, readable
  model keeps every line explainable in the discussion.
- The FedProx "proximal term" becomes literally ONE line (see `local_train`).
- No heavy dependencies -> runs offline inside the Docker MPI cluster.

Model: a 2-layer MLP   784 -> hidden(128) -> 10   (ReLU hidden, softmax output).

The whole model is also exposed as a single flat float64 vector (`flatten` /
`unflatten`). That is what we send over MPI: averaging models (FedAvg) becomes a
plain weighted sum of vectors, and the proximal term becomes vector subtraction.
"""
from __future__ import annotations

import numpy as np

# ----------------------------------------------------------------------------
# Parameter creation / (de)serialisation
# ----------------------------------------------------------------------------

def init_params(layer_sizes, seed):
    """He-initialised weights. Same seed -> same starting model everywhere."""
    rng = np.random.default_rng(seed)
    params = []
    for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]):
        W = rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / n_in)
        b = np.zeros(n_out, dtype=np.float64)
        params.append([W.astype(np.float64), b])
    return params


def param_shapes(params):
    return [(W.shape, b.shape) for W, b in params]


def flatten(params):
    """List of (W, b) -> one 1-D float64 vector."""
    chunks = []
    for W, b in params:
        chunks.append(W.ravel())
        chunks.append(b.ravel())
    return np.concatenate(chunks)


def unflatten(flat, shapes):
    """Inverse of `flatten`, using the shapes from `param_shapes`."""
    params = []
    i = 0
    for (w_shape, b_shape) in shapes:
        w_size = int(np.prod(w_shape))
        b_size = int(np.prod(b_shape))
        W = flat[i:i + w_size].reshape(w_shape); i += w_size
        b = flat[i:i + b_size].reshape(b_shape); i += b_size
        params.append([W, b])
    return params


# ----------------------------------------------------------------------------
# Forward / backward
# ----------------------------------------------------------------------------

def _relu(x):
    return np.maximum(0.0, x)


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def forward(params, X):
    """Returns (activations, pre_activations). activations[-1] = class probs."""
    a = X
    acts = [X]
    pre = []
    last = len(params) - 1
    for l, (W, b) in enumerate(params):
        z = a @ W + b
        pre.append(z)
        a = _softmax(z) if l == last else _relu(z)
        acts.append(a)
    return acts, pre


def predict(params, X):
    acts, _ = forward(params, X)
    return acts[-1].argmax(axis=1)


def accuracy(params, X, y):
    return float((predict(params, X) == y).mean())


def loss_and_grads(params, X, y):
    """Cross-entropy loss and gradients (back-propagation) for one batch."""
    N = X.shape[0]
    acts, pre = forward(params, X)
    probs = acts[-1]
    loss = -np.mean(np.log(probs[np.arange(N), y] + 1e-12))

    grads = [None] * len(params)
    onehot = np.zeros_like(probs)
    onehot[np.arange(N), y] = 1.0
    dz = (probs - onehot) / N                      # gradient at output pre-activation
    for l in reversed(range(len(params))):
        W, _ = params[l]
        a_prev = acts[l]
        dW = a_prev.T @ dz
        db = dz.sum(axis=0)
        grads[l] = [dW, db]
        if l > 0:
            da_prev = dz @ W.T
            dz = da_prev * (pre[l - 1] > 0)        # ReLU derivative
    return loss, grads


# ----------------------------------------------------------------------------
# Local training on ONE client  (this is the only place FedAvg & FedProx differ)
# ----------------------------------------------------------------------------

def local_train(global_flat, shapes, X, y, *, epochs, lr, batch_size, mu, rng):
    """
    Train the model locally starting from the current GLOBAL weights.

    FedAvg:  mu = 0            -> plain local SGD.
    FedProx: mu > 0            -> add a proximal term that keeps the local model
                                  close to the global model and fights client drift.

    The FedProx objective (Li et al., 2020, section 3) is:

        h(w) = F_local(w) + (mu/2) * || w - w_global ||^2

    whose extra gradient is exactly  mu * (w - w_global)  -> the single line below.
    """
    w = global_flat.copy()
    w_global = global_flat          # reference point for the proximal term
    n = X.shape[0]
    for _ in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            _, grads = loss_and_grads(unflatten(w, shapes), X[idx], y[idx])
            g = flatten(grads)
            if mu > 0.0:
                g = g + mu * (w - w_global)         # <<< FedProx proximal term (the one line)
            w = w - lr * g
    return w
