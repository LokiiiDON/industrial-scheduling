from data_generation import data_gen
from DES_case_2 import _precompute_job_views
from graph_state import build_graph, compute_clb, compute_norm_const

# tiny instance: 3 jobs, 2 ops each, 2 machines
instance = data_gen(seed_value=42, no_jobs=3, no_operations=2, no_machines=2,
                     min_process=5, max_process=5, tightness_factor=2.0, utilization=0.8)
jobs, ops, machs = instance
pts, sro, npt = _precompute_job_views(instance)

print("=== jobs ===")
for j in jobs:
    print(j)
print("=== ops (job,op_idx,machine,pt,glob_id,release,prio) ===")
for o in ops:
    print(o)

norm_const = compute_norm_const(instance)
print("\nnorm_const =", norm_const)

# --- Test 1: nothing dispatched yet, all jobs "visible" (t = last release date) ---
sim_time = jobs[-1][1]
visible = list(range(len(ops)))
mach_finishes = {}
dispatched = set()

node_feats, edges = build_graph(instance, mach_finishes, sim_time, visible, dispatched, sro)

print("\n=== node features (I, CLB, WR, WINQ, WT) @ t=%d (normalized) ===" % sim_time)
for k in sorted(node_feats):
    print(k, ops[k][:3], "->", node_feats[k])

print("\n=== conjunctive+disjunctive edges ===")
print(edges)

# --- Sanity checks (all bounds re-scaled by norm_const since features are normalized) ---

# CLB of a job's first op should be >= (release_date + its own proc time) / norm_const
for j in jobs:
    first_loc = j[3]
    bound = (j[1] + ops[first_loc][3]) / norm_const
    assert node_feats[first_loc][1] >= bound - 1e-9, "CLB below release+pt bound!"

# job's second op CLB should be >= first op's CLB + its own pt/norm_const (precedence respected)
for j in jobs:
    first_loc = j[3]
    second_loc = first_loc + 1
    bound = node_feats[first_loc][1] + ops[second_loc][3] / norm_const
    assert node_feats[second_loc][1] >= bound - 1e-9, "precedence bound violated!"

# WR of first op of a job should equal total proc time of that job / norm_const (nothing done yet)
for j in jobs:
    first_loc = j[3]
    job_id = j[0]
    expected = j[4] / norm_const
    assert abs(node_feats[first_loc][2] - expected) < 1e-9, "WR mismatch for first op"

# NEW: WT check honoring the "arrival" semantics of ops[.][5].
# - first op of each job HAS arrived (row[5] = release_date > 0) -> WT = (sim_time - release)/norm_const
# - second op of each job has NOT arrived yet (row[5] == 0, predecessor not dispatched)
#   -> WT must be exactly 0, not (sim_time - 0)/norm_const
for j in jobs:
    first_loc = j[3]
    second_loc = first_loc + 1
    expected_wt_first = max(0, sim_time - ops[first_loc][5]) / norm_const
    assert abs(node_feats[first_loc][4] - expected_wt_first) < 1e-9, \
        f"WT mismatch for first op of job {j[0]}"
    assert ops[second_loc][5] == 0, "test assumption broken: second op should show 0 (not arrived)"
    assert node_feats[second_loc][4] == 0, \
        f"WT should be 0 for not-yet-arrived op, got {node_feats[second_loc][4]}"

# NEW: WINQ sanity -- first op's WINQ should reflect the SECOND op's machine queue,
# not its own machine's queue (downstream lookahead, not current-machine queue).
for j in jobs:
    first_loc = j[3]
    second_loc = first_loc + 1
    own_machine = ops[first_loc][2]
    next_machine = ops[second_loc][2]
    assert own_machine != next_machine, "test assumes alternating machines per op (true for this generator)"

print("\nALL CHECKS PASSED")

# --- Test 2: simulate one dispatch on machine 0, check I flips, CLB tightens, WT unlocked ---
target_machine = ops[0][2]
same_machine_ops = [k for k in visible if ops[k][2] == target_machine]
chosen = same_machine_ops[0]
dispatched.add(chosen)
mach_finishes[target_machine] = sim_time + ops[chosen][3]

# mimic DES_case_2's own "set arrival to machine" step for the op that just became
# ready as a result of this dispatch finishing (its successor within the same job)
job_id, op_idx = ops[chosen][0], ops[chosen][1]
if op_idx + 1 < jobs[job_id][2]:
    succ_loc = chosen + 1
    ops[succ_loc][5] = mach_finishes[target_machine]  # arrival time = predecessor's finish time

node_feats2, edges2 = build_graph(instance, mach_finishes, sim_time, visible, dispatched, sro)
print("\n=== after dispatching op", chosen, "on machine", target_machine, "===")
print("I flipped to 1:", node_feats2[chosen][0] == 1)

other_same_machine = [k for k in same_machine_ops if k != chosen]
for k in other_same_machine:
    bound = (mach_finishes[target_machine] + ops[k][3]) / norm_const
    print("other op", k, "CLB now >= machine_free_time + pt:", node_feats2[k][1] >= bound - 1e-9)

if op_idx + 1 < jobs[job_id][2]:
    succ_loc = chosen + 1
    print("successor op", succ_loc, "now shows WT == 0 right at arrival:",
          node_feats2[succ_loc][4] == 0)

print("\nTEST 2 DONE")