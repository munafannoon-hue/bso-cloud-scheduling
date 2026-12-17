"""
Run the full revised experiment grid (resumable).

Examples
  python run_v2.py --data borg_traces_1000000.csv                     # everything (main grid + ablation)
  python run_v2.py --data borg_traces_1000000.csv --part main --scales 500 1000 10000
  python run_v2.py --data borg_traces_1000000.csv --part ablation

Each finished run is appended to results/*.csv immediately, so the script can be stopped
and started again: runs that are already in results/results.csv are skipped.
"""
import argparse
import csv
import os
import random
import time

import numpy as np

from scheduler_v2 import ABLATION, ALGORITHMS, SchedulerV2

MAIN_SCALES = [500, 1000, 10000, 15000, 18000, 1000000]
ABLATION_SCALES = [10000, 1000000]
DETERMINISTIC = {"Round Robin", "Min-Min", "LPT"}   # same schedule for every seed: run once, copy
BUDGET = 5100                                       # = 100 initial + 50 generations x 100 (original GA budget)


def append(path, rows, fields):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerows(rows)


def done_keys(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {(r["algorithm"], int(r["num_tasks"]), int(r["seed"])) for r in csv.DictReader(f)}


RES_F = ["group", "algorithm", "num_tasks", "seed", "makespan", "load_balance", "memory_balance",
         "runtime_s", "evals", "front_size", "improved_by_BSO", "improved_by_GA"]
FRONT_F = ["algorithm", "num_tasks", "seed", "load_balance", "makespan", "memory_balance"]
HIST_F = ["algorithm", "num_tasks", "seed", "generation", "evals", "time", "best_F",
          "best_lb", "best_ms", "best_mb"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--part", choices=["all", "main", "ablation"], default="all")
    ap.add_argument("--scales", type=int, nargs="*", default=None)
    ap.add_argument("--ablation-scales", type=int, nargs="*", default=ABLATION_SCALES)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--algs", nargs="*", default=None, help="run only these algorithm names")
    ap.add_argument("--out", default="results")
    ap.add_argument("--heuristic-init", action="store_true",
                    help="put the LPT and Min-Min schedules into every initial population")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    res_p, fr_p, hi_p = (os.path.join(a.out, f) for f in ("results.csv", "fronts.csv", "history.csv"))
    done = done_keys(res_p)

    s = SchedulerV2(budget=BUDGET, population_size=100, generations=50, heuristic_init=a.heuristic_init)
    s.load_data(a.data, max_rows=None)
    avail = len(s.all_tasks)

    jobs = []
    if a.part in ("all", "main"):
        for n in (a.scales or MAIN_SCALES):
            jobs += [("main", n, name, fn) for name, fn in ALGORITHMS.items()]
    if a.part in ("all", "ablation"):
        for n in a.ablation_scales:
            jobs += [("ablation", n, name, fn) for name, fn in ABLATION.items()]
    if a.algs:
        jobs = [j for j in jobs if j[2] in a.algs]
    skipped = sorted({j[1] for j in jobs if j[1] > avail})
    if skipped:
        print(f"WARNING: the data has {avail:,} tasks; skipping scales {skipped}")
    jobs = [j for j in jobs if j[1] <= avail]

    total = len(jobs) * a.seeds
    k = 0
    for group, n, name, fn in jobs:
        s.set_active_tasks(n)
        assert len(s.tasks) == n
        cached = None
        for seed in range(a.seeds):
            k += 1
            if (name, n, seed) in done:
                continue
            random.seed(seed); np.random.seed(seed)
            if name in DETERMINISTIC and cached is not None:
                r = cached
            else:
                r = fn(s)
                cached = r if name in DETERMINISTIC else None
            lb, ms, mb = r["best"]
            append(res_p, [{"group": group, "algorithm": name, "num_tasks": n, "seed": seed,
                            "makespan": ms, "load_balance": lb, "memory_balance": mb,
                            "runtime_s": r["runtime"], "evals": r["evals"], "front_size": len(r["front"]),
                            "improved_by_BSO": r.get("improved_by_BSO", ""),
                            "improved_by_GA": r.get("improved_by_GA", "")}], RES_F)
            append(fr_p, [{"algorithm": name, "num_tasks": n, "seed": seed, "load_balance": v[0],
                           "makespan": v[1], "memory_balance": v[2]} for v in r["front"]], FRONT_F)
            if r["history"]:
                append(hi_p, [dict(algorithm=name, num_tasks=n, seed=seed, **h) for h in r["history"]], HIST_F)
            print(f"[{k}/{total}] {name:26s} n={n:>9,} seed={seed:2d} | MS={ms:12.1f} LB={lb:.4f} "
                  f"MB={mb:6.2f}% | {r['runtime']:7.1f}s | evals={r['evals']}", flush=True)
    print("Done.")


if __name__ == "__main__":
    main()
