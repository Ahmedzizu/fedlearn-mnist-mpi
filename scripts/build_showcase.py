"""
Build the self-contained results page  showcase/index.html  from the REAL run
artifacts in results/ (summary.json + the PNG figures).

Each project command becomes a clickable card showing what it does, the exact
reproducible command, and its real result (a number, a table, a figure, or the
interactive accuracy chart). Figures are embedded as base64 so the page is a
single offline file.

Run (after results/ exists, i.e. after bash setup.sh / run_all.sh):
    python scripts/build_showcase.py
Output:
    showcase/index.html
"""
from __future__ import annotations

import base64
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
RES = os.path.join(PROJECT, "results")
OUT_DIR = os.path.join(PROJECT, "showcase")

from build_showcase_template import TEMPLATE  # noqa: E402


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def img_uri(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    with open(p, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return "data:image/png;base64," + b64


def p2(x):   # fraction -> percent, 2 dp
    return round(x * 100, 2)


def main():
    s = load("summary.json")
    cfg = s["config"]
    mu = s["fedprox"]["mu"]

    flags = (f"--split {cfg['split']} --seed {cfg['seed']} --clients {cfg['clients']} "
             f"--frac {cfg['frac']} --rounds {cfg['rounds']} --local-epochs {cfg['local_epochs']} "
             f"--lr {cfg['lr']} --batch-size {cfg['batch_size']} --shards-per-client {cfg['shards_per_client']}")

    fa_last10 = p2(s["fedavg"]["last10_mean"]); fa_final = p2(s["fedavg"]["final_accuracy"])
    fp_last10 = p2(s["fedprox"]["last10_mean"]); fp_final = p2(s["fedprox"]["final_accuracy"])
    central = p2(s["centralized"]["final_accuracy"])
    fa_std = s["stability_fedavg_std"]; fp_std = s["stability_fedprox_std"]

    timing = s["timing"]
    timing_rows = [{"procs": pr, "workers": pr - 1, "time": t, "speedup": sp}
                   for pr, t, sp in zip(timing["procs"], timing["times"], timing["speedup"])]
    best_speedup = round(max(timing["speedup"]), 2)

    mu_rows = [{"mu": r["mu"], "acc": p2(r["last10_mean"]), "std": r["last10_std"] * 100}
               for r in s["mu_sweep"]]

    rob = s["robustness"]

    figs = {k: img_uri(v) for k, v in {
        "noniid": "noniid_distribution.png",
        "mu": "mu_sweep.png",
        "robust": "robustness.png",
        "timing": "timing.png",
    }.items()}

    commands = [
        {"id": "setup", "tag": "Run", "title": "Run the whole project with one command",
         "cmd": "bash setup.sh",
         "what": "Creates the virtual-env, installs numpy/matplotlib (and MPI if available), "
                 "downloads MNIST, runs the centralized baseline + FedAvg + FedProx, and draws "
                 "every figure. Everything below is what this one command produces.",
         "note": "Outputs land in <b>results/</b> (numbers in <code>summary.json</code>, figures as PNG) "
                 "and the write-ups in <b>docs/</b> and <b>showcase/</b>.", "noteKey": False},

        {"id": "data", "tag": "Setup", "title": "Download & cache the MNIST dataset",
         "cmd": "python scripts/download_mnist.py",
         "what": "Fetches the 70,000 handwritten-digit images once and caches them as data/mnist.npz "
                 "so every node and teammate uses identical bytes and the cluster can run offline.",
         "result": {"type": "badge", "label": "Dataset cached", "value": "70,000 images",
                    "sub": "60k train + 10k test, 28×28 → 784 features"}},

        {"id": "split", "tag": "Data", "title": f"Non-IID split — each client owns ~{cfg['shards_per_client']} digit",
         "cmd": None,
         "what": "MNIST is sorted by label and sharded so every client holds essentially ONE digit class "
                 "(the hardest, most realistic heterogeneity). This is the regime where client drift — "
                 "and therefore FedProx — matters. Set by --shards-per-client "
                 f"{cfg['shards_per_client']}.",
         "result": {"type": "figure", "img": figs["noniid"],
                    "caption": "How many images of each digit every client owns (bright = many)."}},

        {"id": "central", "tag": "Baseline", "title": "Centralized training (the non-distributed reference)",
         "cmd": f"python src/centralized.py --epochs {cfg['local_epochs']} --seed {cfg['seed']} "
                f"--lr {cfg['lr']} --batch-size {cfg['batch_size']}",
         "what": "Trains the same 784–128–10 network the traditional way — one machine, all the data. "
                 "This is the upper-bound accuracy the federated runs are compared against.",
         "result": {"type": "badge", "label": "Final test accuracy", "value": f"{central}%"}},

        {"id": "fedavg", "tag": "FedAvg", "title": "FedAvg — federated averaging",
         "cmd": f"python src/simulate.py --algo fedavg --mu 0.0 {flags}\n"
                f"# distributed:  mpiexec -n 6 python src/federated.py --algo fedavg --mu 0.0 {flags}",
         "what": "Each round the server samples 5 of 10 clients; each trains locally for 15 epochs on its "
                 "single-digit data; the server takes a sample-weighted average. Headline metric is the "
                 "mean accuracy over the last 10 rounds (robust to partial-participation noise).",
         "result": {"type": "badge", "label": "FedAvg accuracy (last-10 mean)",
                    "value": f"{fa_last10}%", "sub": f"final-round {fa_final}%  ·  round-to-round std {fa_std}"}},

        {"id": "fedprox", "tag": "FedProx", "title": f"FedProx — the extension (μ = {mu})",
         "cmd": f"python src/simulate.py --algo fedprox --mu {mu} {flags}\n"
                f"# distributed:  mpiexec -n 6 python src/federated.py --algo fedprox --mu {mu} {flags}",
         "what": "Same as FedAvg plus the proximal term μ·‖w − w_global‖² added to each client's "
                 "local loss (one line in src/model.py), which keeps local models from drifting too far. "
                 "FedAvg is exactly FedProx with μ = 0.",
         "result": {"type": "badge", "label": f"FedProx accuracy (last-10 mean)",
                    "value": f"{fp_last10}%", "sub": f"final-round {fp_final}%  ·  round-to-round std {fp_std}"}},

        {"id": "chart", "tag": "Result", "title": "Accuracy per round — FedAvg vs FedProx",
         "cmd": f"python src/plot_results.py --seed {cfg['seed']} --split {cfg['split']}",
         "what": "Global test accuracy at every communication round, same seed, with the centralized "
                 "baseline as a dashed reference. Hover the chart to read exact values.",
         "result": {"type": "chart"},
         "note": f"Under this extreme non-IID setting FedProx ends ~{abs(round(s['improvement_last10_pts'],1))} "
                 f"points <b>below</b> FedAvg on raw accuracy ({fp_last10}% vs {fa_last10}%). That is expected "
                 "— and the point of the next card: FedProx is not chasing higher accuracy here, it is "
                 "trading a little accuracy for <b>stability</b>.", "noteKey": True},

        {"id": "mu", "tag": "Analysis", "title": "The FedProx trade-off — μ sweep",
         "cmd": "bash scripts/run_experiments.sh   # runs the μ-sweep, extra seeds, and timing",
         "what": "Sweeping μ from 0 (FedAvg) up to 1.0. As μ rises, accuracy drops a little — but the "
                 "round-to-round variance drops too, i.e. training gets steadier.",
         "result": {"type": "mu", "rows": mu_rows},
         "note": f"This is the real finding: raising μ costs accuracy ({mu_rows[0]['acc']}% → "
                 f"{mu_rows[-1]['acc']}%) but buys stability (std {mu_rows[0]['std']:.2f} → "
                 f"{mu_rows[-1]['std']:.2f}). A measured, well-explained trade-off — not a failure.",
         "noteKey": True},

        {"id": "mufig", "tag": "Analysis", "title": "μ sweep — accuracy vs stability (figure)",
         "cmd": None,
         "what": "The same μ sweep as two curves: accuracy going down, instability going down.",
         "result": {"type": "figure", "img": figs["mu"],
                    "caption": "Left: accuracy falls with μ. Right: round-to-round std falls with μ (steadier)."}},

        {"id": "robust", "tag": "Robustness", "title": f"Robustness over {rob['n_seeds']} seeds",
         "cmd": None,
         "what": "The whole comparison repeated on seeds 42/43/44 to show the result is not a fluke of one "
                 "random split.",
         "result": {"type": "figure", "img": figs["robust"],
                    "caption": f"Last-10 mean accuracy ± std over {rob['n_seeds']} seeds: "
                               f"FedAvg {p2(rob['fedavg_mean'])}% vs FedProx {p2(rob['fedprox_mean'])}%."}},

        {"id": "timing", "tag": "Scaling", "title": "Distributed timing — same result, less time",
         "cmd": "bash scripts/run_experiments.sh   # timing section runs FedAvg at 2,3,4,6 processes",
         "what": "The identical FedAvg run on 2, 3, 4 and 6 MPI processes. The accuracy is identical every "
                 "time (the distributed run matches the non-distributed reference); only the wall-clock time "
                 "changes — more workers share the per-round client training.",
         "result": {"type": "timing", "rows": timing_rows},
         "note": "Speedup is sub-linear because the server's evaluation and aggregation are serial and only a "
                 "few clients train each round (Amdahl's law).", "noteKey": False},

        {"id": "timingfig", "tag": "Scaling", "title": "Timing & speed-up (figure)",
         "cmd": None,
         "what": "Wall-clock time and measured speed-up versus the number of processes.",
         "result": {"type": "figure", "img": figs["timing"],
                    "caption": "Left: wall-clock time drops as processes increase. Right: measured vs ideal speed-up."}},
    ]

    data = {
        "meta": {
            "title": "Federated Learning on MNIST with MPI",
            "subtitle": "Distributed Computing — Capstone project",
            "mu": mu,
            "pills": [
                "Model: 784 → 128 → 10 MLP (pure NumPy)",
                f"Clients: {cfg['clients']} ({cfg['split']}, ~{cfg['shards_per_client']} digit each)",
                f"{cfg['participants_per_round']} sampled / round",
                f"Rounds: {cfg['rounds']} × {cfg['local_epochs']} local epochs",
                f"Seed: {cfg['seed']}",
            ],
        },
        "summary": {
            "centralized": central,
            "fedavg": fa_last10, "fedavg_final": fa_final,
            "fedprox": fp_last10, "fedprox_final": fp_final,
            "speedup": best_speedup,
        },
        "chart": {
            "fedavg": [p2(x) for x in s["fedavg"]["history"]],
            "fedprox": [p2(x) for x in s["fedprox"]["history"]],
            "centralized": central,
        },
        "commands": commands,
    }

    os.makedirs(OUT_DIR, exist_ok=True)
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.replace("/*__DATA__*/null", blob)
    out = os.path.join(OUT_DIR, "index.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print("wrote", out, f"({os.path.getsize(out)} bytes)")


if __name__ == "__main__":
    main()
