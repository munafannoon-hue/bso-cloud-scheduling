REVISED EXPERIMENTS (SWEVO revision)
====================================

Files (put them in the same folder as your data file):
  Hybrid_GABSO_Scheduler_for_Cloud_Task_Scheduling.py   
  scheduler_v2.py    
  run_v2.py          runs the experiments; saves every run immediately (can be stopped and restarted)
  analyze_v2.py      HV, IGD, statistical tests, tables and figures

1) Install the packages once 
  

   
2) Run the experiments (30 seeds by default).
   Small scales first (about 1 hour):
     PY run_v2.py --data borg_traces_1000000.csv --part main --scales 500 1000 10000 15000 18000
   The 1M scale (about 10 hours, run overnight):
     PY run_v2.py --data borg_traces_1000000.csv --part main --scales 1000000
   Ablation at 10,000 and 1,000,000 tasks (about 5-6 hours):
     PY run_v2.py --data borg_traces_1000000.csv --part ablation

   If the computer stops, run the same command again: finished runs are skipped.
   Do not run other heavy programs at the same time, because runtime is one of the metrics.
   Keep the laptop plugged in and set Windows to never sleep while it runs.

3) Analyse (a few minutes)
     PY analyze_v2.py --res results --out analysis
   Output: analysis/tables.xlsx and figures (fig_convergence.png, fig_pareto_*.png, fig_hv_boxplot.png)
  

