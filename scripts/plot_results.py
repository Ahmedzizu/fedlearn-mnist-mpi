"""
Produce the ONE required chart for the discussion slide:
accuracy per round, FedAvg vs FedProx (same seed), with the centralized
baseline drawn as a reference line.

Run (uses matplotlib from the project .venv):
    python scripts/plot_results.py

Input : results/fedavg_noniid_seed42.json, results/fedprox_noniid_seed42.json,
        results/centralized_seed42.json
Output: results/accuracy_per_round.png
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")  # headless: no display needed
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
RES = os.path.join(PROJECT, "results")


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def main():
    fedavg = load("fedavg_noniid_seed42.json")
    fedprox = load("fedprox_noniid_seed42.json")
    central = load("centralized_seed42.json")

    rounds = list(range(1, len(fedavg["history"]) + 1))

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    ax.plot(rounds, [a * 100 for a in fedavg["history"]],
            marker="o", ms=3, lw=1.8, color="#2563eb", label="FedAvg")
    ax.plot(rounds, [a * 100 for a in fedprox["history"]],
            marker="s", ms=3, lw=1.8, color="#ea580c",
            label=f"FedProx (μ={fedprox['mu']})")
    cfin = central["final_accuracy"] * 100
    ax.axhline(cfin, ls="--", lw=1.4, color="#16a34a",
               label=f"Centralized baseline ({cfin:.1f}%)")

    ax.set_title("Federated learning on non-IID MNIST — accuracy per round\n"
                 "(FedAvg vs FedProx, same seed=42)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Global test accuracy (%)")
    ax.set_xlim(1, len(rounds))
    ax.set_ylim(30, 100)
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="lower right", framealpha=0.95)

    txt = (f"FedAvg final {fedavg['final_accuracy']*100:.2f}%  |  "
           f"FedProx final {fedprox['final_accuracy']*100:.2f}%")
    ax.text(0.02, 0.03, txt, transform=ax.transAxes, fontsize=9,
            color="#334155", va="bottom")

    fig.tight_layout()
    out = os.path.join(RES, "accuracy_per_round.png")
    fig.savefig(out)
    print("saved", out)


if __name__ == "__main__":
    main()
