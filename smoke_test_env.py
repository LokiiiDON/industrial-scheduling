import random
from data_generation import data_gen
from djssp_graph_env import DJSSPGraphEnv

random.seed(0)

no_j, warm_j = 200, 50   # small for a quick smoke test
instance = data_gen(seed_value=7, no_jobs=no_j, no_operations=20, no_machines=10,
                     min_process=1, max_process=49, tightness_factor=2.5, utilization=0.85)

env = DJSSPGraphEnv(instance, no_j, warm_j)
obs = env.reset()

steps, total_reward = 0, 0.0
while obs is not None:
    action = random.choice(obs["eligible"])
    obs, reward, done, _ = env.step(action)
    total_reward += reward
    steps += 1
    if done:
        break

print("steps:", steps)
print("total reward (H(s0)-H(sT) telescoped):", round(total_reward, 2))
print("jobs finished:", env.no_finish, "/", no_j)
print("mean flow time (post warm-up, random policy):", round(env.mean_flow_time(), 2))
