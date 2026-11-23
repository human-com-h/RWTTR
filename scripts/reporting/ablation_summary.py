"""Paired summaries of Stage 4.5 Task 1 with the registered eta0 decision."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[2])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import csv
import json
from pathlib import Path
from statistics import mean


RESULTS = Path(__file__).resolve().parents[2] / "results"
SEEDS = (17, 43, 89)
DATASETS = ("ETTh1", "ETTm1", "Weather", "Air-Quality", "Electricity")
BACKBONES = ("patch", "itrans")
VIEWS = ("Pure-Blackout", "Random-Spike", "Recovery-Spike", "SF-RecSpike")


def load(wave, dataset, seed, model):
    path = RESULTS / wave / f"{dataset}_r50_B16_s{seed}_{model}" / "result.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    if result["status"] != "complete":
        raise ValueError(f"Trial not complete: {path}")
    return result


def get_metric(result, view, metric):
    if view.startswith("SF-"):
        return result["sensor_fault_metrics"][view][metric]
    return result["metrics"]["fixed-rate"][view][metric]


def read_pair(wave, dataset, backbone, variant, views, controls):
    trials = {variant: [load(wave, dataset, seed, variant) for seed in SEEDS]}
    for control in controls:
        trials[control] = [load("stage4-main", dataset, seed, control) for seed in SEEDS]
    rows = []
    for view in views:
        for metric in ("mae", "mse"):
            observed = [get_metric(r, view, metric) for r in trials[variant]]
            for control in controls:
                reference = [get_metric(r, view, metric) for r in trials[control]]
                rows.append(dict(dataset=dataset, backbone=backbone, variant=variant, control=control,
                                 view=view, metric=metric, variant_mean=mean(observed),
                                 control_mean=mean(reference),
                                 delta_pct=100 * (mean(observed) / mean(reference) - 1),
                                 wins=sum(a < b for a, b in zip(observed, reference)), seeds="17/43/89"))
    return rows


def decide_eta(rows):
    matching = [r for r in rows if r["control"].endswith("_full")]
    allowed = all(r["delta_pct"] < .5 for r in matching if r["view"] != "Pure-Blackout")
    primary = [r for r in rows if (r["dataset"], r["backbone"], r["view"], r["metric"]) ==
               ("Electricity", "patch", "Pure-Blackout", "mae")]
    full = next(r for r in primary if r["control"] == "patch_full")
    hard = next(r for r in primary if r["control"] == "patch_hard")
    old_gap = full["control_mean"] - hard["control_mean"]
    new_gap = full["variant_mean"] - hard["control_mean"]
    closed = 1 - new_gap / old_gap if old_gap > 0 else None
    closed_enough = (closed is not None and closed >= .5) or new_gap <= 0
    return dict(eta0=0.0 if allowed and closed_enough and full["wins"] == 3 else .5,
                robustness_pass=allowed, worst_spike_delta_pct=max(
                    r["delta_pct"] for r in matching if r["view"] != "Pure-Blackout"),
                electricity_patch=dict(full_mae=full["control_mean"], hard_mae=hard["control_mean"],
                                       zero_mae=full["variant_mean"], fraction_gap_closed=closed,
                                       wins_vs_full=full["wins"]))


def main():
    carrier = [r for ds in DATASETS[:4] for bb in BACKBONES
               for r in read_pair("stage45-carrier", ds, bb, f"{bb}_confirmed_locf", VIEWS, [f"{bb}_full"])]
    eta = [r for ds in ("ETTh1", "Electricity") for bb in BACKBONES
           for r in read_pair(f"stage45-eta-{ds.lower()}", ds, bb, f"{bb}_eta0_zero", VIEWS,
                              [f"{bb}_full", f"{bb}_hard"])]
    crest = [r for ds in DATASETS
             for r in read_pair(f"stage45-crest-{ds.lower() if ds in ('Weather', 'Electricity') else 'other'}",
                                ds, "crest", "crest_ralw", (*VIEWS, "SF-Clean"), ["crest"])]
    root = RESULTS / "stage45-analysis"
    root.mkdir(exist_ok=True)
    for filename, rows in (("carrier_paired.csv", carrier), ("eta0_paired.csv", eta), ("crest_paired.csv", crest)):
        with (root / filename).open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    decision = decide_eta(eta)
    (root / "eta0_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
