"""
Hybrid GA-BSO Scheduler for Cloud Task Scheduling
Dataset: Google Borg Traces
Algorithms: Hybrid GA+BSO, GA-only, BSO-only (Shi 2011), K-means+BSO
Objectives: maximize CPU load balance (CV-based), minimize makespan,
            maximize memory utilization efficiency
"""

import pandas as pd
import numpy as np
import random
import time
import math
import re
import warnings
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from deap import base, creator, tools

warnings.filterwarnings('ignore', category=ConvergenceWarning)

# Reset DEAP creators if they exist
if 'FitnessMulti' in creator.__dict__:
    del creator.FitnessMulti
if 'Individual' in creator.__dict__:
    del creator.Individual

creator.create("FitnessMulti", base.Fitness, weights=(1.0, -1.0, 1.0))
creator.create("Individual", list, fitness=creator.FitnessMulti)


class HybridGABSOScheduler:
    def __init__(self, num_machines=100, population_size=100, generations=50,
                 # ---- GA parameters ----
                 crossover_rate=0.7, mutation_rate=0.2, gene_mutation_prob=0.05,
                 # ---- Fitness aggregation weights (alpha, beta, gamma) ----
                 alpha=0.40, beta=0.35, gamma=0.25,
                 # ---- BSO parameters (Shi, 2011) ----
                 bso_num_clusters=5,
                 bso_ideas_per_gen=30,
                 p_replace=0.2,
                 p_one=0.8,
                 p_one_center=0.4,
                 p_two_center=0.5,
                 k_slope=20,
                 base_perturb_rate=0.10):
        self.num_machines = num_machines
        self.population_size = population_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.gene_mutation_prob = gene_mutation_prob
        self.alpha, self.beta, self.gamma = alpha, beta, gamma
        assert abs(alpha + beta + gamma - 1.0) < 1e-9, "alpha+beta+gamma must equal 1"
        self.bso_num_clusters = bso_num_clusters
        self.bso_ideas_per_gen = bso_ideas_per_gen
        self.p_replace = p_replace
        self.p_one = p_one
        self.p_one_center = p_one_center
        self.p_two_center = p_two_center
        self.k_slope = k_slope
        self.base_perturb_rate = base_perturb_rate

        self.tasks = None
        self.task_cpu = None
        self.task_exec = None
        self.task_mem = None
        self.ms_ref = None        # fixed makespan reference for F (set at generation 0)

        self.toolbox = base.Toolbox()
        self.toolbox.register("mate", self._crossover)
        self.toolbox.register("mutate", self._mutation)
        self.toolbox.register("select", tools.selNSGA2)
        self.toolbox.register("evaluate", self.evaluate_schedule)

    # ------------------------------------------------------------------ #
    # Data loading
    # ------------------------------------------------------------------ #
    def load_data(self, filename, max_rows=1000000):
        df = pd.read_csv(filename, nrows=max_rows)

        def parse_cpu_usage(cpu_str):
            try:
                if pd.isna(cpu_str):
                    return 0.0
                if isinstance(cpu_str, str):
                    parts = re.split(r'[,\s]+', cpu_str.strip('[]').strip())
                    values = [float(x) for x in parts if x]
                    return float(np.mean(values)) if values else 0.0
                return float(cpu_str)
            except Exception:
                return 0.0

        df['memory_request'] = pd.to_numeric(df['assigned_memory'].fillna(0), errors='coerce').fillna(0)
        df['cpu_request'] = df['cpu_usage_distribution'].apply(parse_cpu_usage)
        df['priority'] = pd.to_numeric(df['priority'], errors='coerce').fillna(1).astype(int)
        df['scheduling_class'] = pd.to_numeric(df['scheduling_class'], errors='coerce').fillna(0).astype(int)
        # Borg 2019 timestamps are integers in MICROSECONDS. pd.to_datetime() would read
        # plain integers as nanoseconds and shrink every duration 1000x, so convert
        # numeric timestamps explicitly; text timestamps are parsed as dates.
        st_raw, en_raw = df.get('start_time'), df.get('end_time')
        if pd.api.types.is_numeric_dtype(st_raw) and pd.api.types.is_numeric_dtype(en_raw):
            df['execution_time'] = ((pd.to_numeric(en_raw, errors='coerce')
                                     - pd.to_numeric(st_raw, errors='coerce')) / 1e6)
            df['execution_time'] = df['execution_time'].fillna(0).clip(lower=0)
        else:
            start = pd.to_datetime(st_raw, errors='coerce')
            end = pd.to_datetime(en_raw, errors='coerce')
            df['execution_time'] = (end - start).dt.total_seconds().fillna(0).clip(lower=0)

        self.tasks = df[['collection_id', 'cpu_request', 'memory_request', 'priority',
                         'scheduling_class', 'execution_time']].rename(
                         columns={'collection_id': 'task_id'}).to_dict('records')
        self.task_cpu = df['cpu_request'].to_numpy()
        self.task_exec = df['execution_time'].to_numpy()
        self.task_mem = df['memory_request'].to_numpy()

        print(f"CPU parse check: {(self.task_cpu > 0).sum()} of {len(self.task_cpu)} "
              f"tasks have nonzero CPU, mean={self.task_cpu.mean():.6f}")

        # Master copies so experiments can run at multiple task sizes
        self.all_tasks = self.tasks
        self.all_task_cpu = self.task_cpu
        self.all_task_exec = self.task_exec
        self.all_task_mem = self.task_mem

        print(f"Loaded {len(self.tasks)} tasks; median task duration = "
              f"{np.median(self.task_exec):.1f} s (check this is realistic)")
        return self.tasks

    def set_active_tasks(self, n):
        """Use only the first n loaded tasks (for experiments at multiple sizes)."""
        n = min(n, len(self.all_tasks))
        self.tasks = self.all_tasks[:n]
        self.task_cpu = self.all_task_cpu[:n]
        self.task_exec = self.all_task_exec[:n]
        self.task_mem = self.all_task_mem[:n]

    def _random_individual(self, n):
        """Uniformly random assignment vector (vectorised: fast at 1M tasks)."""
        return creator.Individual(np.random.randint(0, self.num_machines, n).tolist())

    # ------------------------------------------------------------------ #
    # Fitness (vectorised)
    # ------------------------------------------------------------------ #
    def evaluate_schedule(self, individual):
        assign = np.fromiter(individual, dtype=np.int64, count=len(individual))
        machine_loads = np.bincount(assign, weights=self.task_cpu, minlength=self.num_machines)
        machine_times = np.bincount(assign, weights=self.task_exec, minlength=self.num_machines)
        machine_mem = np.bincount(assign, weights=self.task_mem, minlength=self.num_machines)
        # CPU load balance via coefficient of variation (scale-invariant)
        mean_load = machine_loads.mean()
        cv = machine_loads.std() / mean_load if mean_load > 0 else 0.0
        load_balance = 1.0 / (1.0 + cv)
        makespan = machine_times.max()
        # Memory utilization efficiency: mean/peak memory load (unit-free, 0-100)
        max_mem = machine_mem.max()
        utilization = (machine_mem.mean() / max_mem) * 100 if max_mem > 0 else 100.0
        return load_balance, makespan, utilization

    def weighted_fitness(self, fitness_values, ms_norm_ref):
        """Scalar F = alpha*LB + beta*(1 - MS/MS_ref) + gamma*(U/100).
        Used ONLY inside BSO for ranking ideas / picking centers and for reporting;
        survival selection remains fully multi-objective (NSGA-II)."""
        lb, ms, ut = fitness_values
        ms_norm = ms / ms_norm_ref if ms_norm_ref > 0 else 0.0
        return self.alpha * lb + self.beta * (1.0 - ms_norm) + self.gamma * (ut / 100.0)

    # ------------------------------------------------------------------ #
    # GA operators
    # ------------------------------------------------------------------ #
    def _crossover(self, ind1, ind2):
        size = len(ind1)
        if size >= 2:
            cx = random.randint(1, size - 1)
            ind1[cx:], ind2[cx:] = ind2[cx:], ind1[cx:]
        return ind1, ind2

    def _mutation(self, individual):
        # random-reset mutation, vectorised: each gene reset with prob. gene_mutation_prob
        idx = np.flatnonzero(np.random.random(len(individual)) < self.gene_mutation_prob)
        vals = np.random.randint(0, self.num_machines, len(idx))
        for i, v in zip(idx.tolist(), vals.tolist()):
            individual[i] = v
        return individual,

    # ------------------------------------------------------------------ #
    # BSO COMPONENT 1: adaptive step size  xi(t) = logsig((0.5*T - t)/k) * rand
    # ------------------------------------------------------------------ #
    def bso_step_size(self, gen):
        x = (0.5 * self.generations - gen) / self.k_slope
        x = max(min(x, 50), -50)
        logsig = 1.0 / (1.0 + math.exp(-x))
        return logsig * random.random()

    # ------------------------------------------------------------------ #
    # BSO COMPONENT 2: discrete analogue of Gaussian perturbation
    # ------------------------------------------------------------------ #
    def bso_perturb(self, individual, gen):
        xi = self.bso_step_size(gen)
        n_change = max(1, int(round(xi * self.base_perturb_rate * len(individual))))
        idxs = random.sample(range(len(individual)), n_change)
        vals = np.random.randint(0, self.num_machines, n_change).tolist()
        for i, v in zip(idxs, vals):
            individual[i] = v
        return individual

    # ------------------------------------------------------------------ #
    # BSO COMPONENT 3: idea combination (two-cluster generation)
    # ------------------------------------------------------------------ #
    def bso_combine(self, ind_a, ind_b):
        a = np.fromiter(ind_a, dtype=np.int64, count=len(ind_a))
        b = np.fromiter(ind_b, dtype=np.int64, count=len(ind_b))
        mask = np.random.random(len(a)) < 0.5
        return creator.Individual(np.where(mask, a, b).tolist())

    # ------------------------------------------------------------------ #
    # BSO COMPONENT 4: full brainstorming phase
    # ------------------------------------------------------------------ #
    def bso_phase(self, population, gen, num_ideas=None, eval_fn=None):
        n_ideas = num_ideas if num_ideas is not None else self.bso_ideas_per_gen
        if eval_fn is None:
            eval_fn = self.evaluate_schedule

        # --- Cluster the ideas (solutions) in OBJECTIVE space ---
        obj = np.array([ind.fitness.values for ind in population])
        ms_max = obj[:, 1].max() if obj[:, 1].max() > 0 else 1.0
        obj_norm = np.column_stack([obj[:, 0],
                                    obj[:, 1] / ms_max,
                                    obj[:, 2] / 100.0])
        unique_pts = np.unique(np.round(obj_norm, 6), axis=0)
        k = max(1, min(self.bso_num_clusters, len(unique_pts)))
        labels = KMeans(n_clusters=k, n_init=5, random_state=None).fit_predict(obj_norm)

        clusters = [[] for _ in range(k)]
        for idx, lab in enumerate(labels):
            clusters[lab].append(idx)
        clusters = [c for c in clusters if c]
        k = len(clusters)

        # --- Identify cluster centers (best weighted fitness per cluster) ---
        centers = []
        for c in clusters:
            best = max(c, key=lambda i: self.weighted_fitness(population[i].fitness.values, ms_max))
            centers.append(best)

        # --- Center replacement (escape local optima) ---
        if random.random() < self.p_replace:
            j = random.randrange(k)
            centers[j] = random.choice(clusters[j])

        cluster_probs = [len(c) / len(population) for c in clusters]

        # --- Generate new ideas ---
        new_ideas = []
        for _ in range(n_ideas):
            if random.random() < self.p_one:
                j = random.choices(range(k), weights=cluster_probs)[0]
                src = centers[j] if random.random() < self.p_one_center else random.choice(clusters[j])
                idea = creator.Individual(list(population[src]))
            else:
                if k >= 2:
                    j1, j2 = random.sample(range(k), 2)
                else:
                    j1 = j2 = 0
                if random.random() < self.p_two_center:
                    idea = self.bso_combine(population[centers[j1]], population[centers[j2]])
                else:
                    idea = self.bso_combine(population[random.choice(clusters[j1])],
                                            population[random.choice(clusters[j2])])
            idea = self.bso_perturb(idea, gen)
            idea.fitness.values = eval_fn(idea)
            new_ideas.append(idea)
        return new_ideas

    # ------------------------------------------------------------------ #
    # Hybrid GA+BSO (use_bso=False -> pure GA)
    # ------------------------------------------------------------------ #
    def run_optimization(self, use_bso=True, verbose=True):
        start_time = time.time()
        n = len(self.tasks)
        pop = [self._random_individual(n) for _ in range(self.population_size)]
        for ind in pop:
            ind.fitness.values = self.evaluate_schedule(ind)
        pop = self.toolbox.select(pop, len(pop))

        # Fixed reference for F: worst makespan of the initial population
        self.ms_ref = max(ind.fitness.values[1] for ind in pop)

        metrics_history = []
        best_weighted_so_far = -np.inf

        for gen in range(self.generations):
            # ---------------- GA PHASE ----------------
            offspring = tools.selTournamentDCD(pop, len(pop) - (len(pop) % 4))
            offspring = [creator.Individual(list(ind)) for ind in offspring]
            for i in range(1, len(offspring), 2):
                if random.random() < self.crossover_rate:
                    self.toolbox.mate(offspring[i - 1], offspring[i])
            for ind in offspring:
                if random.random() < self.mutation_rate:
                    self.toolbox.mutate(ind)
            for ind in offspring:
                ind.fitness.values = self.evaluate_schedule(ind)

            # ---------------- BSO PHASE ----------------
            bso_ideas = self.bso_phase(pop + offspring, gen) if use_bso else []

            # ------- Environmental selection (mu + lambda, NSGA-II) -------
            pop = self.toolbox.select(pop + offspring + bso_ideas, self.population_size)

            # ---------------- Metrics ----------------
            wf = [self.weighted_fitness(ind.fitness.values, self.ms_ref) for ind in pop]
            bso_wf = ([self.weighted_fitness(i.fitness.values, self.ms_ref) for i in bso_ideas]
                      if bso_ideas else [])
            source = 'BSO' if (bso_wf and max(bso_wf) >= max(wf) - 1e-12) else 'GA'
            improved = max(wf) > best_weighted_so_far
            best_weighted_so_far = max(best_weighted_so_far, max(wf))

            metrics_history.append({
                'generation': gen,
                'time_elapsed': time.time() - start_time,
                'best_load_balance': max(i.fitness.values[0] for i in pop),
                'best_makespan': min(i.fitness.values[1] for i in pop),
                'best_utilization': max(i.fitness.values[2] for i in pop),
                'best_weighted_fitness': max(wf),
                'avg_weighted_fitness': float(np.mean(wf)),
                'num_bso_ideas': len(bso_ideas),
                'bso_ideas_survived': sum(1 for i in pop if i in bso_ideas),
                'improvement_source': source if improved else 'none',
            })
            if verbose and gen % 5 == 0:
                print(f"Gen {gen:3d} | F={max(wf):.4f} | "
                      f"makespan={min(i.fitness.values[1] for i in pop):.1f} "
                      f"| BSO survivors: {sum(1 for i in pop if i in bso_ideas)}")

        best = max(pop, key=lambda i: self.weighted_fitness(i.fitness.values, self.ms_ref))
        return best, metrics_history

    # ------------------------------------------------------------------ #
    # Pure BSO (Shi 2011), no GA operators
    # ------------------------------------------------------------------ #
    def run_bso_only(self):
        start_time = time.time()
        n = len(self.tasks)
        pop = [self._random_individual(n) for _ in range(self.population_size)]
        for ind in pop:
            ind.fitness.values = self.evaluate_schedule(ind)
        pop = self.toolbox.select(pop, len(pop))
        self.ms_ref = max(ind.fitness.values[1] for ind in pop)
        for gen in range(self.generations):
            ideas = self.bso_phase(pop, gen, num_ideas=self.population_size)
            pop = self.toolbox.select(pop + ideas, self.population_size)
        best = max(pop, key=lambda i: self.weighted_fitness(i.fitness.values, self.ms_ref))
        return best, time.time() - start_time

    # ------------------------------------------------------------------ #
    # K-means + BSO: cluster TASKS by resource profile, then BSO per cluster
    # ------------------------------------------------------------------ #
    def run_kmeans_bso(self, n_task_clusters=5):
        start_time = time.time()
        n = len(self.tasks)

        # --- Step 1: K-means on task features ---
        feats = np.column_stack([
            self.task_cpu,
            [t['memory_request'] for t in self.tasks],
            [t['priority'] for t in self.tasks],
            [t['scheduling_class'] for t in self.tasks]])
        feats = StandardScaler().fit_transform(feats)
        k = min(n_task_clusters, n)
        labels = KMeans(n_clusters=k, n_init=5).fit_predict(feats)

        full_assign = np.zeros(n, dtype=int)
        base_loads = np.zeros(self.num_machines)
        base_times = np.zeros(self.num_machines)
        base_mem = np.zeros(self.num_machines)
        gens_per_cluster = max(5, self.generations // k)

        # --- Step 2: BSO within each task cluster, carrying loads forward ---
        for c in range(k):
            idx = np.where(labels == c)[0]
            if len(idx) == 0:
                continue
            cpu_c = self.task_cpu[idx]
            exec_c = self.task_exec[idx]
            mem_c = self.task_mem[idx]

            def eval_sub(ind):
                a = np.asarray(ind)
                loads = base_loads + np.bincount(a, weights=cpu_c,
                                                 minlength=self.num_machines)
                times = base_times + np.bincount(a, weights=exec_c,
                                                 minlength=self.num_machines)
                mems = base_mem + np.bincount(a, weights=mem_c,
                                              minlength=self.num_machines)
                mean_load = loads.mean()
                cv = loads.std() / mean_load if mean_load > 0 else 0.0
                lb = 1.0 / (1.0 + cv)
                ms = times.max()
                max_mem = mems.max()
                ut = (mems.mean() / max_mem) * 100 if max_mem > 0 else 100.0
                return lb, ms, ut

            pop = [self._random_individual(len(idx)) for _ in range(self.population_size)]
            for ind in pop:
                ind.fitness.values = eval_sub(ind)
            pop = self.toolbox.select(pop, len(pop))
            ms_ref = max(i.fitness.values[1] for i in pop)

            for gen in range(gens_per_cluster):
                ideas = self.bso_phase(pop, gen, num_ideas=self.population_size,
                                       eval_fn=eval_sub)
                pop = self.toolbox.select(pop + ideas, self.population_size)

            best_sub = max(pop, key=lambda i: self.weighted_fitness(i.fitness.values, ms_ref))

            # --- Step 3: merge this cluster's schedule into the global schedule ---
            full_assign[idx] = np.asarray(best_sub)
            best_arr = np.asarray(best_sub)
            base_loads += np.bincount(best_arr, weights=cpu_c, minlength=self.num_machines)
            base_times += np.bincount(best_arr, weights=exec_c, minlength=self.num_machines)
            base_mem += np.bincount(best_arr, weights=mem_c, minlength=self.num_machines)

        final = creator.Individual(full_assign.tolist())
        final.fitness.values = self.evaluate_schedule(final)
        return final, time.time() - start_time

    # ------------------------------------------------------------------ #
    # Excel export (single hybrid run, five sheets)
    # ------------------------------------------------------------------ #
    def export_results(self, best_solution, metrics_history, output_file='hybrid_ga_bso_results.xlsx'):
        assignments = []
        for i, m in enumerate(best_solution):
            t = self.tasks[i]
            assignments.append({'task_id': t['task_id'], 'machine_id': m,
                                'cpu_request': t['cpu_request'], 'memory_request': t['memory_request'],
                                'priority': t['priority'], 'execution_time': t['execution_time'],
                                'scheduling_class': t['scheduling_class']})
        assignments_df = pd.DataFrame(assignments)
        metrics_df = pd.DataFrame(metrics_history)

        machine_stats = assignments_df.groupby('machine_id').agg(
            num_tasks=('task_id', 'count'),
            total_cpu_usage=('cpu_request', 'sum'),
            total_memory_usage=('memory_request', 'sum'),
            avg_execution_time=('execution_time', 'mean'),
            high_priority_tasks=('priority', lambda p: (p > 3).sum())).reset_index()

        params_df = pd.DataFrame([
            ('alpha (load balance weight)', self.alpha),
            ('beta (makespan weight)', self.beta),
            ('gamma (utilization weight)', self.gamma),
            ('population_size', self.population_size),
            ('generations', self.generations),
            ('crossover_rate', self.crossover_rate),
            ('mutation_rate', self.mutation_rate),
            ('gene_mutation_prob', self.gene_mutation_prob),
            ('BSO num_clusters (m)', self.bso_num_clusters),
            ('BSO ideas_per_generation', self.bso_ideas_per_gen),
            ('BSO p_replace', self.p_replace),
            ('BSO p_one', self.p_one),
            ('BSO p_one_center', self.p_one_center),
            ('BSO p_two_center', self.p_two_center),
            ('BSO k (logsig slope)', self.k_slope),
            ('BSO base_perturb_rate', self.base_perturb_rate),
            ('num_machines', self.num_machines),
            ('num_tasks', len(self.tasks)),
        ], columns=['Parameter', 'Value'])

        fv = best_solution.fitness.values
        summary = pd.DataFrame([{
            'final_load_balance': fv[0], 'final_makespan': fv[1], 'final_utilization_pct': fv[2],
            'final_weighted_fitness': metrics_df['best_weighted_fitness'].iloc[-1],
            'total_runtime_sec': metrics_df['time_elapsed'].iloc[-1],
            'generations_where_BSO_led': (metrics_df['improvement_source'] == 'BSO').sum(),
            'generations_where_GA_led': (metrics_df['improvement_source'] == 'GA').sum(),
            'avg_bso_survivors_per_gen': metrics_df['bso_ideas_survived'].mean(),
        }])

        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            params_df.to_excel(writer, sheet_name='Parameters', index=False)
            summary.to_excel(writer, sheet_name='Summary_Statistics', index=False)
            metrics_df.to_excel(writer, sheet_name='Optimization_Metrics', index=False)
            machine_stats.to_excel(writer, sheet_name='Machine_Statistics', index=False)
            assignments_df.to_excel(writer, sheet_name='Task_Assignments', index=False)
        print(f"Results exported to {output_file}")


if __name__ == "__main__":
    random.seed(42); np.random.seed(42)
    scheduler = HybridGABSOScheduler(num_machines=100, population_size=100, generations=50)
    scheduler.load_data('borg_traces_data.csv')
    best, history = scheduler.run_optimization(use_bso=True)
    scheduler.export_results(best, history)
