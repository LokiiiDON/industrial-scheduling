"""
Run ATC and PT+WINQ baselines on the same instance as train_ppo.py uses.
Mean flow time computed over jobs[warm_j:] to match DJSSPGraphEnv.mean_flow_time().
"""
import sys
sys.path.insert(0, '/mnt/user-data/uploads')

from data_generation import data_gen
from DES_case_2 import simulate

no_j, warm_j = 500, 100
seeds = [565, 637, 126, 625, 437]

rules = ["ATC", "PT+WINQ"]

for seed in seeds:
    print(f"\nseed={seed}")
    for rule in rules:
        instance = data_gen(seed, no_j, 20, 10, 1, 49, 2.5, 0.81)
        simulate(rule, instance, no_j, warm_j)
        # compute mean flow time over eval jobs only (matching env)
        eval_jobs = instance[0][warm_j:]
        mft = sum(j[7] - j[1] for j in eval_jobs) / len(eval_jobs)
        print(f"  {rule:10s}: mean_flow_time = {mft:.2f}")