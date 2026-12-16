"""
Build every figure + a machine-readable summary from the result JSON files.

Produces (into results/):
  accuracy_per_round.png   <- THE deliverable chart (FedAvg vs FedProx, same seed)
  noniid_distribution.png  <- heatmap showing how non-IID the client data is
  mu_sweep.png             <- effect of the FedProx mu (if sweep files exist)
  robustness.png           <- mean +/- std over seeds (if extra seeds exist)
  timing.png               <- wall-clock vs #processes (if results/timing.json exists)
  summary.json             <- headline numbers for the HTML report / slides

Headline metric = mean test accuracy over the LAST 10 rounds (robust to the
round-to-round noise that partial participation introduces), alongside the
single-round final accuracy.

Run:  python src/plot_results.py --seed 42 --split noniid
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.path.dirname(HERE), "results")
LAST = 10

# Palette: no blue / no purple. Slate = FedAvg (baseline), orange = FedProx,
# green = centralized oracle, amber = neutral accent.
FEDAVG, FEDPROX, CENTRAL, ACCENT = "#475569", "#ea580c", "#16a34a", "#d97706"


def load(path):
    with open(path) as f:
        return json.load(f)


def tail_mean(hist, k=LAST):
    k = min(k, len(hist))
    return float(np.mean(hist[-k:]))


def tail_std(hist, k=LAST):
    k = min(k, len(hist))
    return float(np.std(hist[-k:]))


def moving_avg(x, w=5):
    x = np.asarray(x, dtype=float)
    if len(x) < w:
        return x
    kernel = np.ones(w) / w
    return np.convolve(x, kernel, mode="valid")


# ----------------------------------------------------------------------------
# 1) main chart: accuracy per round
# ----------------------------------------------------------------------------
def chart_accuracy(fedavg, fedprox, centralized, seed, split):
    plt.figure(figsize=(9, 5.5))
    ra = range(1, len(fedavg["history"]) + 1)
    rp = range(1, len(fedprox["history"]) + 1)
    plt.plot(ra, fedavg["history"], lw=1, alpha=0.35, color=FEDAVG)
    plt.plot(rp, fedprox["history"], lw=1, alpha=0.35, color=FEDPROX)
    # smoothed overlays (easier to read through the noise)
    wa = moving_avg(fedavg["history"]); wp = moving_avg(fedprox["history"])
    off = (len(fedavg["history"]) - len(wa)) // 2 + 1
    plt.plot(range(off, off + len(wa)), wa, lw=2.5, color=FEDAVG,
             label=f"FedAvg  (last-10 mean {tail_mean(fedavg['history'])*100:.2f}%)")
    off = (len(fedprox["history"]) - len(wp)) // 2 + 1
    plt.plot(range(off, off + len(wp)), wp, lw=2.5, color=FEDPROX,
             label=f"FedProx mu={fedprox['mu']}  (last-10 mean {tail_mean(fedprox['history'])*100:.2f}%)")
    if centralized is not None:
        plt.axhline(centralized["final_accuracy"], ls="--", lw=1.6, color=CENTRAL,
                    label=f"Centralized oracle ({centralized['final_accuracy']*100:.2f}%)")
    plt.title(f"Accuracy per round  |  non-IID MNIST ({split}), seed {seed}",
              fontsize=13, fontweight="bold")
    plt.xlabel("Communication round"); plt.ylabel("Test accuracy")
    plt.grid(True, alpha=0.3); plt.legend(loc="lower right", framealpha=0.95)
    plt.tight_layout()
    p = os.path.join(RESULTS, "accuracy_per_round.png")
    plt.savefig(p, dpi=150); plt.close(); print("saved", p)


# ----------------------------------------------------------------------------
# 2) non-IID distribution heatmap
# ----------------------------------------------------------------------------
def chart_distribution(seed, clients, shards):
    try:
        import datasets as D
        _, y_train, _, _ = D.load_mnist()
        parts = D.noniid_split(y_train, clients, shards, seed=seed)
        hist = np.array(D.label_histogram(y_train, parts))     # (clients, 10)
    except Exception as e:  # noqa: BLE001
        print("skip distribution heatmap:", e); return
    plt.figure(figsize=(8, 5))
    plt.imshow(hist, aspect="auto", cmap="viridis")
    plt.colorbar(label="# training images")
    plt.title(f"Non-IID data split: each client owns only ~{shards} digit(s)",
              fontsize=12, fontweight="bold")
    plt.xlabel("Digit class"); plt.ylabel("Client")
    plt.xticks(range(10)); plt.yticks(range(clients))
    plt.tight_layout()
    p = os.path.join(RESULTS, "noniid_distribution.png")
    plt.savefig(p, dpi=150); plt.close(); print("saved", p)


# ----------------------------------------------------------------------------
# 3) mu sweep
# ----------------------------------------------------------------------------
def chart_mu_sweep():
    files = sorted(glob.glob(os.path.join(RESULTS, "mu_sweep", "mu_*.json")))
    if not files:
        return None
    pts = []
    for f in files:
        d = load(f)
        pts.append((d["mu"], tail_mean(d["history"]), tail_std(d["history"])))
    pts.sort()
    mus = [p[0] for p in pts]; acc = [p[1] * 100 for p in pts]; std = [p[2] * 100 for p in pts]
    xlab = [("0\n(FedAvg)" if m == 0 else str(m)) for m in mus]
    x = range(len(mus))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("The FedProx trade-off: raising mu costs accuracy but buys stability",
                 fontsize=13, fontweight="bold")
    # left: accuracy goes DOWN with mu
    ax1.plot(x, acc, marker="o", lw=2.5, color=FEDPROX)
    for xi, a in zip(x, acc):
        ax1.annotate(f"{a:.1f}", (xi, a), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
    ax1.set_title("Accuracy  ↓  (lower is worse)", color=FEDPROX, fontweight="bold")
    ax1.set_xlabel("mu"); ax1.set_ylabel("last-10 mean accuracy (%)")
    ax1.set_xticks(list(x)); ax1.set_xticklabels(xlab); ax1.grid(True, alpha=0.3)
    # right: instability (std) also goes DOWN -> more stable
    ax2.plot(x, std, marker="s", lw=2.5, color=CENTRAL)
    for xi, s in zip(x, std):
        ax2.annotate(f"{s:.2f}", (xi, s), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
    ax2.set_title("Instability  ↓  (lower is BETTER = steadier)", color=CENTRAL, fontweight="bold")
    ax2.set_xlabel("mu"); ax2.set_ylabel("round-to-round std")
    ax2.set_xticks(list(x)); ax2.set_xticklabels(xlab); ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    p = os.path.join(RESULTS, "mu_sweep.png")
    plt.savefig(p, dpi=150); plt.close(); print("saved", p)
    return pts


# ----------------------------------------------------------------------------
# 4) robustness over seeds
# ----------------------------------------------------------------------------
def chart_robustness(split):
    def collect(algo):
        vals = []
        for f in sorted(glob.glob(os.path.join(RESULTS, f"{algo}_{split}_seed*.json"))):
            vals.append(tail_mean(load(f)["history"]))
        return vals
    fa, fp = collect("fedavg"), collect("fedprox")
    if len(fa) < 2 or len(fp) < 2:
        return None
    means = [np.mean(fa) * 100, np.mean(fp) * 100]
    stds = [np.std(fa) * 100, np.std(fp) * 100]
    plt.figure(figsize=(6, 5))
    plt.bar(["FedAvg", "FedProx"], means, yerr=stds, capsize=6, color=[FEDAVG, FEDPROX], alpha=0.85)
    for i, m in enumerate(means):
        plt.text(i, m + 0.3, f"{m:.2f}%", ha="center", fontweight="bold")
    plt.title(f"Robustness over {len(fa)} seeds (last-10 mean +/- std)",
              fontsize=12, fontweight="bold")
    plt.ylabel("accuracy (%)"); plt.tight_layout()
    p = os.path.join(RESULTS, "robustness.png")
    plt.savefig(p, dpi=150); plt.close(); print("saved", p)
    return {"fedavg": fa, "fedprox": fp,
            "fedavg_mean": float(np.mean(fa)), "fedprox_mean": float(np.mean(fp)),
            "fedavg_std": float(np.std(fa)), "fedprox_std": float(np.std(fp)),
            "n_seeds": len(fa)}


# ----------------------------------------------------------------------------
# 5) timing
# ----------------------------------------------------------------------------
def chart_timing():
    path = os.path.join(RESULTS, "timing.json")
    if not os.path.exists(path):
        return None
    timing = load(path)
    runs = sorted(timing["runs"], key=lambda r: r["n_processes"])
    procs = [r["n_processes"] for r in runs]
    times = [r["wall_time_sec"] for r in runs]
    base = times[0]
    speedup = [base / t for t in times]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(procs, times, marker="o", lw=2, color=ACCENT)
    for x, y in zip(procs, times):
        ax1.annotate(f"{y:.1f}s", (x, y), textcoords="offset points", xytext=(0, 8), ha="center")
    ax1.set_title("Wall-clock time vs #processes", fontweight="bold")
    ax1.set_xlabel("processes (1 server + workers)"); ax1.set_ylabel("seconds")
    ax1.grid(True, alpha=0.3)
    ax2.plot(procs, speedup, marker="o", lw=2, color=CENTRAL, label="measured")
    ax2.plot(procs, [p / procs[0] for p in procs], ls="--", color="gray", label="ideal (linear)")
    ax2.set_title("Speed-up vs #processes", fontweight="bold")
    ax2.set_xlabel("processes"); ax2.set_ylabel(f"speed-up (vs {procs[0]} procs)")
    ax2.grid(True, alpha=0.3); ax2.legend()
    plt.tight_layout()
    p = os.path.join(RESULTS, "timing.png")
    plt.savefig(p, dpi=150); plt.close(); print("saved", p)
    return {"procs": procs, "times": times, "speedup": speedup}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", default="noniid")
    args = ap.parse_args()

    fedavg = load(os.path.join(RESULTS, f"fedavg_{args.split}_seed{args.seed}.json"))
    fedprox = load(os.path.join(RESULTS, f"fedprox_{args.split}_seed{args.seed}.json"))
    cpath = os.path.join(RESULTS, f"centralized_seed{args.seed}.json")
    centralized = load(cpath) if os.path.exists(cpath) else None

    chart_accuracy(fedavg, fedprox, centralized, args.seed, args.split)
    chart_distribution(args.seed, fedavg["clients"], fedavg["shards_per_client"])
    mu_pts = chart_mu_sweep()
    robust = chart_robustness(args.split)
    timing = chart_timing()

    summary = {
        "config": {k: fedavg[k] for k in ("split", "shards_per_client", "clients", "frac",
                                          "participants_per_round", "local_epochs", "lr",
                                          "batch_size", "rounds", "seed", "hidden")},
        "fedavg": {
            "final_accuracy": fedavg["final_accuracy"],
            "last10_mean": tail_mean(fedavg["history"]),
            "last10_std": tail_std(fedavg["history"]),
            "wall_time_sec": fedavg["wall_time_sec"],
            "history": fedavg["history"],
        },
        "fedprox": {
            "mu": fedprox["mu"],
            "final_accuracy": fedprox["final_accuracy"],
            "last10_mean": tail_mean(fedprox["history"]),
            "last10_std": tail_std(fedprox["history"]),
            "wall_time_sec": fedprox["wall_time_sec"],
            "history": fedprox["history"],
        },
        "centralized": (None if centralized is None else {
            "final_accuracy": centralized["final_accuracy"],
            "history": centralized["history"]}),
        "improvement_last10_pts": round(
            (tail_mean(fedprox["history"]) - tail_mean(fedavg["history"])) * 100, 3),
        "stability_fedavg_std": round(tail_std(fedavg["history"]) * 100, 3),
        "stability_fedprox_std": round(tail_std(fedprox["history"]) * 100, 3),
        "mu_sweep": ([{"mu": m, "last10_mean": a, "last10_std": s} for m, a, s in mu_pts]
                     if mu_pts else None),
        "robustness": robust,
        "timing": timing,
    }
    with open(os.path.join(RESULTS, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("saved", os.path.join(RESULTS, "summary.json"))
    print(f"\nHEADLINE  FedAvg last-10 = {summary['fedavg']['last10_mean']*100:.2f}% | "
          f"FedProx last-10 = {summary['fedprox']['last10_mean']*100:.2f}% | "
          f"delta {summary['improvement_last10_pts']:+.2f} pts | "
          f"stability std {summary['stability_fedavg_std']:.2f} -> {summary['stability_fedprox_std']:.2f}")


if __name__ == "__main__":
    main()
