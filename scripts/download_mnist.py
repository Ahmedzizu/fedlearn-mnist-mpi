"""
Download the MNIST handwritten-digits dataset ONCE and cache it as a single
compressed NumPy file (data/mnist.npz).

Why we cache it:
- The Docker containers (the MPI cluster) can then run fully OFFLINE.
- Everyone on the team gets the exact same bytes -> reproducible results.

Run:  python scripts/download_mnist.py
Output: data/mnist.npz  with arrays  x_train, y_train, x_test, y_test
        images are uint8 of shape (N, 784), labels are uint8 of shape (N,)
"""
import gzip
import os
import struct
import urllib.request

import numpy as np

# Google's public mirror of MNIST (the original Yann LeCun site is often down).
BASE_URLS = [
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
]

FILES = {
    "x_train": "train-images-idx3-ubyte.gz",
    "y_train": "train-labels-idx1-ubyte.gz",
    "x_test": "t10k-images-idx3-ubyte.gz",
    "y_test": "t10k-labels-idx1-ubyte.gz",
}

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
RAW_DIR = os.path.join(PROJECT, "data", "_raw")
OUT = os.path.join(PROJECT, "data", "mnist.npz")


def download(fname: str) -> str:
    os.makedirs(RAW_DIR, exist_ok=True)
    dst = os.path.join(RAW_DIR, fname)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst
    last_err = None
    for base in BASE_URLS:
        url = base + fname
        try:
            print(f"  downloading {url}")
            urllib.request.urlretrieve(url, dst)
            return dst
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"    failed: {e}")
    raise RuntimeError(f"could not download {fname}: {last_err}")


def read_idx_images(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"bad image magic {magic}"
        buf = f.read(num * rows * cols)
        data = np.frombuffer(buf, dtype=np.uint8).reshape(num, rows * cols)
    return data.copy()


def read_idx_labels(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        assert magic == 2049, f"bad label magic {magic}"
        buf = f.read(num)
        data = np.frombuffer(buf, dtype=np.uint8)
    return data.copy()


def main() -> None:
    if os.path.exists(OUT):
        print(f"already cached -> {OUT}")
        return
    arrays = {}
    for key, fname in FILES.items():
        path = download(fname)
        if "images" in fname or key.startswith("x"):
            arrays[key] = read_idx_images(path)
        else:
            arrays[key] = read_idx_labels(path)
    np.savez_compressed(OUT, **arrays)
    print("\nSaved:", OUT)
    print("  x_train", arrays["x_train"].shape, arrays["x_train"].dtype)
    print("  y_train", arrays["y_train"].shape, arrays["y_train"].dtype)
    print("  x_test ", arrays["x_test"].shape, arrays["x_test"].dtype)
    print("  y_test ", arrays["y_test"].shape, arrays["y_test"].dtype)
    print("  label counts (train):", np.bincount(arrays["y_train"]))


if __name__ == "__main__":
    main()
