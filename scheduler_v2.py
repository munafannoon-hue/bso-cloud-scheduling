"""
Scheduler v2 for the SWEVO revision.

Extends HybridGABSOScheduler (original file, unchanged) with:
  * heterogeneous VMs: per-VM speed and memory capacity
  * feasibility: a task may only run on a VM whose memory capacity >= its memory request
    (infeasible genes are repaired to a random feasible VM before evaluation)
  * an equal budget of fitness evaluations for every algorithm
  * per-generation history (for convergence plots) and the final population (for HV / IGD)
  * baselines: Random, Round Robin, Min-Min, LPT (Max-Min), SPEA2, NSGA-III, MOEA/D
  * ablation variants: random-partition+BSO, K-Means+BSO with c clusters, Hybrid with N_idea ideas

Model (all algorithms use the same evaluation function):
  time_j  = sum_{i on j} d_i / s_j              (d_i = trace duration on a speed-1 VM)
  load_j  = sum_{i on j} cpu_i / s_j            (CPU demand relative to VM speed)
  mem_j   = sum_{i on j} mem_i / M_j            (memory demand relative to VM capacity)
  LB = 1 / (1 + CV(load))      makespan = max_j time_j      MB = mean(mem) / max(mem) * 100
"""
import math
import random
import time

import numpy as np
from deap import creator, tools
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from Hybrid_GABSO_Scheduler_for_Cloud_Task_Scheduling import HybridGABSOScheduler

# name, count, speed (relative), memory capacity as a fraction of the largest Borg machine
# (Borg 2019 normalises memory to the largest machine, so 1.0 = a whole machine and every task fits).
VM_TYPES = [
    ("small", 40, 1.0, 1 / 16),
    ("medium", 30, 1.5, 1 / 8),
    ("large", 20, 2.0, 1 / 4),
    ("xlarge", 10, 3.0, 1.0),
]


class SchedulerV2(HybridGABSOScheduler):
    def __init__(self, vm_types=VM_TYPES, budget=5100, heuristic_init=False, **kw):
        n_vm = sum(t[1] for t in vm_types)
        super().__init__(num_machines=n_vm, **kw)
        self.vm_types = vm_types
        self.speed = np.concatenate([[s] * c for _, c, s, _ in vm_types]).astype(float)
        self.mem_cap = np.concatenate([[m] * c for _, c, _, m in vm_types]).astype(float)
        # VMs sorted by memory capacity: feasible VMs of a task = a suffix of this order
        self.vm_order = np.argsort(self.mem_cap, kind="stable")
        self.cap_sorted = self.mem_cap[self.vm_order]
        self.budget = budget
        self.heuristic_init = heuristic_init   # put the LPT and Min-Min schedules in every initial population
        self._seeds_cache = None
        self.n_evals = 0
        if self.task_mem is not None:
            self._prepare()

    # ------------------------------------------------------------ data
    def load_data(self, filename, max_rows=None):
        out = super().load_data(filename, max_rows=max_rows)
        return out

    def set_active_tasks(self, n):
        super().set_active_tasks(n)
        self._prepare()

    def _prepare(self):
        self._seeds_cache = None
        self.first_feasible = np.searchsorted(self.cap_sorted, self.task_mem, side="left")
        if (self.first_feasible >= self.num_machines).any():
            bad = int((self.first_feasible >= self.num_machines).sum())
            raise ValueError(f"{bad} tasks do not fit on any VM; raise the largest memory capacity")

    # ------------------------------------------------------------ feasibility
    def _sample_feasible(self, ff):
        """One random feasible VM for each task, given first-feasible indices ff."""
        r = np.random.random(len(ff))
        pos = ff + (r * (self.num_machines - ff)).astype(np.int64)
        return self.vm_order[np.minimum(pos, self.num_machines - 1)]

    def _random_individual(self, n, ff=None):
        ff = self.first_feasible[:n] if ff is None else ff
        return creator.Individual(self._sample_feasible(ff).tolist())

    def _repair(self, ind, mem, ff):
        a = np.fromiter(ind, dtype=np.int64, count=len(ind))
        bad = np.flatnonzero(self.mem_cap[a] < mem)
        if len(bad):
            new = self._sample_feasible(ff[bad])
            a[bad] = new
            for i, v in zip(bad.tolist(), new.tolist()):
                ind[i] = v
        return a

    # ------------------------------------------------------------ evaluation
    def _objectives(self, a, cpu, d, mem, base=None):
        loads = np.bincount(a, weights=cpu, minlength=self.num_machines)
        times = np.bincount(a, weights=d, minlength=self.num_machines)
        mems = np.bincount(a, weights=mem, minlength=self.num_machines)
        if base is not None:
            loads, times, mems = loads + base[0], times + base[1], mems + base[2]
        loads, times, mems = loads / self.speed, times / self.speed, mems / self.mem_cap
        ml = loads.mean()
        lb = 1.0 / (1.0 + (loads.std() / ml if ml > 0 else 0.0))
        ms = times.max()
        mx = mems.max()
        mb = (mems.mean() / mx) * 100 if mx > 0 else 100.0
        return lb, ms, mb

    def evaluate_schedule(self, individual):
        self.n_evals += 1
        a = self._repair(individual, self.task_mem, self.first_feasible)
        return self._objectives(a, self.task_cpu, self.task_exec, self.task_mem)

    def _evaluate_nocount(self, individual):
        a = np.asarray(individual, dtype=np.int64)
        return self._objectives(a, self.task_cpu, self.task_exec, self.task_mem)

    # ------------------------------------------------------------ helpers
    def F(self, fv, ms_ref):
        return self.weighted_fitness(fv, ms_ref)

    def _log(self, hist, gen, pop, ms_ref, t0):
        fv = [i.fitness.values for i in pop]
        hist.append({"generation": gen, "evals": self.n_evals, "time": time.time() - t0,
                     "best_F": max(self.F(v, ms_ref) for v in fv),
                     "best_lb": max(v[0] for v in fv), "best_ms": min(v[1] for v in fv),
                     "best_mb": max(v[2] for v in fv)})

    def _result(self, pop, ms_ref, hist, t0, extra=None):
        best = max(pop, key=lambda i: self.F(i.fitness.values, ms_ref))
        out = {"best": best.fitness.values, "front": [i.fitness.values for i in pop],
               "history": hist, "runtime": time.time() - t0, "evals": self.n_evals}
        if extra:
            out.update(extra)
        return out

    def _heuristic_seeds(self):
        if self._seeds_cache is None:
            st = (random.getstate(), np.random.get_state())
            self._seeds_cache = [self._ect(np.argsort(-self.task_exec, kind="stable")),
                                 self._ect(np.argsort(self.task_exec, kind="stable"))]
            random.setstate(st[0]); np.random.set_state(st[1])
        return self._seeds_cache

    def _init_pop(self, idx=None, ff=None):
        n = len(self.tasks) if idx is None else len(idx)
        pop = [self._random_individual(n, ff) for _ in range(self.population_size)]
        if self.heuristic_init:
            for k, a in enumerate(self._heuristic_seeds()):
                pop[k] = creator.Individual((a if idx is None else a[idx]).tolist())
        if idx is not None:
            return pop
        for ind in pop:
            ind.fitness.values = self.evaluate_schedule(ind)
        return pop

    def _vary(self, parents):
        off = [creator.Individual(list(p)) for p in parents]
        for i in range(1, len(off), 2):
            if random.random() < self.crossover_rate:
                self.toolbox.mate(off[i - 1], off[i])
        for ind in off:
            if random.random() < self.mutation_rate:
                self.toolbox.mutate(ind)
        for ind in off:
            ind.fitness.values = self.evaluate_schedule(ind)
        return off

    def _set_T(self, gens):
        """BSO step size xi(t) uses T = number of generations actually run (Eq. 3)."""
        self.generations = max(1, gens)

    # ============================================================ GA (NSGA-II) and Hybrid GA+BSO
    def run_ga(self, use_bso=False, n_ideas=None):
        t0 = time.time(); self.n_evals = 0
        n_ideas = self.bso_ideas_per_gen if n_ideas is None else n_ideas
        pop = tools.selNSGA2(self._init_pop(), self.population_size)
        ms_ref = max(i.fitness.values[1] for i in pop)
        n_off = self.population_size - self.population_size % 4
        cost = n_off + (n_ideas if use_bso else 0)
        gens = (self.budget - self.n_evals) // cost
        self._set_T(gens)
        hist = []; self._log(hist, 0, pop, ms_ref, t0)
        src = {"BSO": 0, "GA": 0}
        best_so_far = max(self.F(i.fitness.values, ms_ref) for i in pop)
        for gen in range(gens):
            off = self._vary(tools.selTournamentDCD(pop, n_off))
            ideas = self.bso_phase(pop + off, gen, num_ideas=n_ideas) if use_bso else []
            pop = tools.selNSGA2(pop + off + ideas, self.population_size)
            # which mechanism produced the new best solution (if improved)
            bF = max(self.F(i.fitness.values, ms_ref) for i in pop)
            if bF > best_so_far + 1e-12:
                bi = max(ideas, key=lambda i: self.F(i.fitness.values, ms_ref)) if ideas else None
                src["BSO" if bi is not None and self.F(bi.fitness.values, ms_ref) >= bF - 1e-12 else "GA"] += 1
                best_so_far = bF
            self._log(hist, gen + 1, pop, ms_ref, t0)
        return self._result(pop, ms_ref, hist, t0,
                            {"improved_by_BSO": src["BSO"], "improved_by_GA": src["GA"]} if use_bso else None)

    # ============================================================ standalone BSO
    def run_bso(self):
        t0 = time.time(); self.n_evals = 0
        pop = tools.selNSGA2(self._init_pop(), self.population_size)
        ms_ref = max(i.fitness.values[1] for i in pop)
        gens = (self.budget - self.n_evals) // self.population_size
        self._set_T(gens)
        hist = []; self._log(hist, 0, pop, ms_ref, t0)
        for gen in range(gens):
            ideas = self.bso_phase(pop, gen, num_ideas=self.population_size)
            pop = tools.selNSGA2(pop + ideas, self.population_size)
            self._log(hist, gen + 1, pop, ms_ref, t0)
        return self._result(pop, ms_ref, hist, t0)

    # ============================================================ K-Means+BSO (and random-partition ablation)
    def run_kmeans_bso(self, n_task_clusters=5, partition="kmeans"):
        t0 = time.time(); self.n_evals = 0
        n = len(self.tasks)
        k = min(n_task_clusters, n)
        if partition == "kmeans":
            feats = np.column_stack([self.task_cpu, self.task_mem,
                                     [t["priority"] for t in self.tasks],
                                     [t["scheduling_class"] for t in self.tasks]])
            labels = KMeans(n_clusters=k, n_init=5).fit_predict(StandardScaler().fit_transform(feats))
        else:  # ablation: same decomposition into k groups, but random membership
            labels = np.random.permutation(np.arange(n) % k)

        full = np.zeros(n, dtype=np.int64)
        base = [np.zeros(self.num_machines) for _ in range(3)]
        per_cluster = self.budget // k
        gens = max(1, (per_cluster - self.population_size) // self.population_size)
        self._set_T(gens)
        last = None
        for c in range(k):
            idx = np.flatnonzero(labels == c)
            if len(idx) == 0:
                continue
            cpu_c, d_c, mem_c, ff_c = self.task_cpu[idx], self.task_exec[idx], self.task_mem[idx], self.first_feasible[idx]

            def eval_sub(ind, cpu_c=cpu_c, d_c=d_c, mem_c=mem_c, ff_c=ff_c):
                self.n_evals += 1
                a = self._repair(ind, mem_c, ff_c)
                return self._objectives(a, cpu_c, d_c, mem_c, base)

            pop = self._init_pop(idx, ff_c)
            for ind in pop:
                ind.fitness.values = eval_sub(ind)
            pop = tools.selNSGA2(pop, self.population_size)
            ms_ref_c = max(i.fitness.values[1] for i in pop)
            for gen in range(gens):
                ideas = self.bso_phase(pop, gen, num_ideas=self.population_size, eval_fn=eval_sub)
                pop = tools.selNSGA2(pop + ideas, self.population_size)
            best = np.asarray(max(pop, key=lambda i: self.F(i.fitness.values, ms_ref_c)), dtype=np.int64)
            full[idx] = best
            base[0] += np.bincount(best, weights=cpu_c, minlength=self.num_machines)
            base[1] += np.bincount(best, weights=d_c, minlength=self.num_machines)
            base[2] += np.bincount(best, weights=mem_c, minlength=self.num_machines)
            last = (idx, pop)
        # final population: committed clusters + each member of the last cluster's population
        front_pop = []
        for ind in last[1]:
            a = full.copy(); a[last[0]] = np.asarray(ind, dtype=np.int64)
            x = creator.Individual(a.tolist()); x.fitness.values = self._evaluate_nocount(x)
            front_pop.append(x)
        final = creator.Individual(full.tolist()); final.fitness.values = self._evaluate_nocount(final)
        ms_ref = max(i.fitness.values[1] for i in front_pop + [final])
        out = self._result(front_pop, ms_ref, [], t0)
        out["best"] = final.fitness.values
        return out

    # ============================================================ SPEA2 and NSGA-III (same operators)
    def _binary_tournament(self, pop, k):
        out = []
        for _ in range(k):
            a, b = random.sample(pop, 2)
            if a.fitness.dominates(b.fitness):
                out.append(a)
            elif b.fitness.dominates(a.fitness):
                out.append(b)
            else:
                out.append(random.choice((a, b)))
        return out

    def run_spea2(self):
        t0 = time.time(); self.n_evals = 0
        pop = tools.selSPEA2(self._init_pop(), self.population_size)
        ms_ref = max(i.fitness.values[1] for i in pop)
        gens = (self.budget - self.n_evals) // self.population_size
        hist = []; self._log(hist, 0, pop, ms_ref, t0)
        for gen in range(gens):
            off = self._vary(self._binary_tournament(pop, self.population_size))
            pop = tools.selSPEA2(pop + off, self.population_size)
            self._log(hist, gen + 1, pop, ms_ref, t0)
        return self._result(pop, ms_ref, hist, t0)

    def run_nsga3(self):
        t0 = time.time(); self.n_evals = 0
        ref = tools.uniform_reference_points(3, 12)
        pop = self._init_pop()
        ms_ref = max(i.fitness.values[1] for i in pop)
        gens = (self.budget - self.n_evals) // self.population_size
        hist = []; self._log(hist, 0, pop, ms_ref, t0)
        for gen in range(gens):
            off = self._vary([random.choice(pop) for _ in range(self.population_size)])
            pop = tools.selNSGA3(pop + off, self.population_size, ref)
            self._log(hist, gen + 1, pop, ms_ref, t0)
        return self._result(pop, ms_ref, hist, t0)

    # ============================================================ MOEA/D (Tchebycheff, Zhang & Li 2007)
    def run_moead(self, T=20, delta=0.9, nr=2):
        t0 = time.time(); self.n_evals = 0
        N = self.population_size
        W = np.array(tools.uniform_reference_points(3, 12))
        if len(W) < N:
            extra = np.random.dirichlet(np.ones(3), N - len(W))
            W = np.vstack([W, extra])
        W = np.maximum(W[:N], 1e-6)
        B = np.argsort(((W[:, None, :] - W[None, :, :]) ** 2).sum(-1), axis=1)[:, :T]
        pop = self._init_pop()
        ms_ref = max(i.fitness.values[1] for i in pop)

        def g(fv):  # minimisation form, roughly in [0, 1]
            return np.array([1 - fv[0], fv[1] / ms_ref, 1 - fv[2] / 100.0])

        G = np.array([g(i.fitness.values) for i in pop])
        z = G.min(0)
        gens = (self.budget - self.n_evals) // N
        hist = []; self._log(hist, 0, pop, ms_ref, t0)
        for gen in range(gens):
            for i in np.random.permutation(N):
                P = B[i] if random.random() < delta else np.arange(N)
                k, l = random.sample(list(P), 2)
                c1, c2 = creator.Individual(list(pop[k])), creator.Individual(list(pop[l]))
                if random.random() < self.crossover_rate:
                    self.toolbox.mate(c1, c2)
                if random.random() < self.mutation_rate:
                    self.toolbox.mutate(c1)
                c1.fitness.values = self.evaluate_schedule(c1)
                gc = g(c1.fitness.values)
                z = np.minimum(z, gc)
                replaced = 0
                for j in np.random.permutation(P):
                    if replaced >= nr:
                        break
                    if (W[j] * np.abs(gc - z)).max() <= (W[j] * np.abs(G[j] - z)).max():
                        pop[j] = creator.Individual(list(c1)); pop[j].fitness.values = c1.fitness.values
                        G[j] = gc; replaced += 1
            self._log(hist, gen + 1, pop, ms_ref, t0)
        return self._result(pop, ms_ref, hist, t0)

    # ============================================================ simple baselines
    def _single(self, a, t0):
        ind = creator.Individual(np.asarray(a, dtype=np.int64).tolist())
        ind.fitness.values = self._evaluate_nocount(ind)
        return {"best": ind.fitness.values, "front": [ind.fitness.values], "history": [],
                "runtime": time.time() - t0, "evals": 1}

    def run_random(self):
        t0 = time.time()
        return self._single(self._sample_feasible(self.first_feasible), t0)

    def run_round_robin(self):
        """Task i goes to the next VM in turn; if it does not fit, to the next VM in turn that fits."""
        t0 = time.time()
        n, m = len(self.tasks), self.num_machines
        a = np.arange(n) % m
        bad = np.flatnonzero(self.mem_cap[a] < self.task_mem)
        ff = self.first_feasible[bad]
        # deterministic: cycle through the feasible suffix of VMs
        a[bad] = self.vm_order[ff + (bad % (m - ff))]
        return self._single(a, t0)

    def _ect(self, order):
        """Assign tasks in the given order, each to the feasible VM with the earliest completion time."""
        ready = np.zeros(self.num_machines)
        sp_sorted = self.speed[self.vm_order]
        a = np.empty(len(order), dtype=np.int64)
        d, ff, vo = self.task_exec, self.first_feasible, self.vm_order
        for i in order:
            f = ff[i]
            ct = ready[vo[f:]] + d[i] / sp_sorted[f:]
            j = vo[f + int(np.argmin(ct))]
            ready[j] += d[i] / self.speed[j]
            a[i] = j
        return a

    def run_minmin(self):
        """Min-Min for uniform (related) machines: shortest task first to the earliest-completion VM."""
        t0 = time.time()
        return self._single(self._ect(np.argsort(self.task_exec, kind="stable")), t0)

    def run_lpt(self):
        """LPT / Max-Min: longest task first to the earliest-completion VM."""
        t0 = time.time()
        return self._single(self._ect(np.argsort(-self.task_exec, kind="stable")), t0)


ALGORITHMS = {
    "Random": lambda s: s.run_random(),
    "Round Robin": lambda s: s.run_round_robin(),
    "Min-Min": lambda s: s.run_minmin(),
    "LPT": lambda s: s.run_lpt(),
    "GA (NSGA-II)": lambda s: s.run_ga(use_bso=False),
    "SPEA2": lambda s: s.run_spea2(),
    "NSGA-III": lambda s: s.run_nsga3(),
    "MOEA/D": lambda s: s.run_moead(),
    "BSO": lambda s: s.run_bso(),
    "K-Means+BSO": lambda s: s.run_kmeans_bso(5),
    "Hybrid GA+BSO": lambda s: s.run_ga(use_bso=True),
}

ABLATION = {
    "RandPart+BSO (c=5)": lambda s: s.run_kmeans_bso(5, partition="random"),
    "K-Means+BSO (c=3)": lambda s: s.run_kmeans_bso(3),
    "K-Means+BSO (c=7)": lambda s: s.run_kmeans_bso(7),
    "K-Means+BSO (c=10)": lambda s: s.run_kmeans_bso(10),
    "Hybrid GA+BSO (N_idea=10)": lambda s: s.run_ga(use_bso=True, n_ideas=10),
    "Hybrid GA+BSO (N_idea=50)": lambda s: s.run_ga(use_bso=True, n_ideas=50),
}
