"""
Graph state builder for DJSSP, designed to hook directly into the existing
DES_case_2.py event loop (reuses instance = (jobs_list, operations_list, mach_list)).

Node = one operation. Node feature = (I, CLB, WR, WINQ, WT, PT, NS), 7-dim.
  PT: processing time of the operation (normalized), from L2D.
  NS: number of successor operations remaining in the same job, from L2D.
Edges:
  - conjunctive: precedence within the same job (directed, fixed)
  - disjunctive:  same-machine competition among currently visible ops (undirected
                  until dispatched; direction is implicitly resolved once dispatch order known)

Only operations belonging to jobs that have already been RELEASED (release_date <= sim_time)
are "visible" -> this is what makes the graph dynamic (Decima-style incremental reveal)
instead of L2D's static "all jobs known at t=0".

--------------------------------------------------------------------------------------
CHANGES vs previous version (see inline "FIX:" comments for the reasoning on each):
  1. CLB always respects sim_time as a hard lower bound (removed a spurious
     priority-based condition that silently dropped this bound for some ops).
  2. WT now reuses ops[.][5] directly -- exactly as DES_case_2.py's own dispatching-
     rule simulator defines it (ns["WT"] = sim_time - opr_row[5]). That field is NOT
     a static release date: data_generation.py only sets it for the first op of a
     job; DES_case_2.py's event loop sets it to sim_time on every later op the
     moment its predecessor finishes ("arrival to machine"). A value of 0 therefore
     means "this op has not actually arrived at its machine yet" (still possible in
     a Decima-style graph where a whole job is made visible before its later ops
     are reached) -- for those, WT is 0 rather than a bogus "waiting since t=0".
     The previous version's bug was treating not-yet-arrived ops as if they'd been
     queued since the start.
  3. WINQ now looks at the *downstream* machine (the machine of the next operation
     in the same job), matching the standard dispatching-rule definition of
     "Work-IN-Next-Queue" used for anticipating downstream congestion. The last
     operation of a job has no downstream queue -> WINQ = 0.
  4. All continuous features (CLB, WR, WINQ, WT) are normalized by a per-instance
     workload scale so they sit in a comparable, roughly O(1) range regardless of
     instance size -- instead of being fed to the GIN as raw absolute time units.
  5. compute_clb / compute_node_features / build_graph now accept an optional
     `op_finish_times` dict (opr_loc -> actual completion time) so that once an
     operation is *actually* dispatched and finished, its CLB is the exact known
     value rather than a re-derived lower bound. This is optional and defaults to
     {} so existing call sites keep working unchanged.
--------------------------------------------------------------------------------------
"""

from operator import itemgetter


# ---------------------------------------------------------------------------
# Normalization constant
# ---------------------------------------------------------------------------
def compute_norm_const(instance):
    """
    Rough per-machine workload estimate: total processing time across all ops,
    divided by number of machines. Used to bring CLB/WR/WINQ/WT into a comparable
    O(1)-ish scale regardless of instance size (more jobs/ops -> larger raw times,
    but the normalized features stay comparable across instances).
    Falls back to 1.0 to avoid div-by-zero on degenerate instances.
    """
    ops = instance[1]
    machs = instance[2]
    total_pt = sum(row[3] for row in ops)
    n_mach = max(len(machs), 1)
    const = total_pt / n_mach
    return const if const > 0 else 1.0


# ---------------------------------------------------------------------------
# CLB (completion-time lower bound), combining:
#   (a) job precedence chain  (L2D's original recursive definition)
#   (b) machine availability  (the machine can't start op before it's free)
#   (c) current simulation time (nothing can complete before "now")
# CLB(op) = max(CLB(prev_op_in_job), machine_free_time[machine], sim_time) + proc_time
# For an already-dispatched-and-finished op (present in op_finish_times), CLB is
# its exact completion time.
# ---------------------------------------------------------------------------
def compute_clb(instance, mach_finishes, sim_time, visible_op_ids, op_finish_times=None):
    """
    Returns dict: global_op_index -> CLB value, for all ops in visible_op_ids.
    visible_op_ids must be given in an order where a job's earlier ops precede
    its later ops (natural order from data_gen already satisfies this).
    """
    op_finish_times = op_finish_times or {}
    jobs = instance[0]
    ops = instance[1]
    clb = {}

    for opr_loc in visible_op_ids:
        if opr_loc in op_finish_times:
            # FIX (5): exact value known, no need to re-derive a bound.
            clb[opr_loc] = op_finish_times[opr_loc]
            continue

        row = ops[opr_loc]
        job_id, op_idx, machine_id, pt = row[0], row[1], row[2], row[3]

        # bound from job precedence
        if op_idx == 0:
            job_prec_bound = jobs[job_id][1]  # release_date
        else:
            prev_loc = opr_loc - 1  # ops are laid out contiguously per job by data_gen
            job_prec_bound = clb.get(prev_loc, jobs[job_id][1])

        # bound from machine availability (machine can't be free earlier than tracked)
        mach_bound = mach_finishes.get(machine_id, 0)

        # FIX (1): sim_time is ALWAYS a valid lower bound -- nothing can finish
        # before "now". The old code gated this behind an unrelated priority flag,
        # which silently understated CLB for a subset of ops.
        start_lb = max(job_prec_bound, mach_bound, sim_time)
        clb[opr_loc] = start_lb + pt

    return clb


# ---------------------------------------------------------------------------
# Arrival time lookup: ops[.][5] is NOT a static release date for every op.
# data_generation.py only fills it in for op_idx == 0 (job release date); every
# later op is seeded with 0 as a placeholder. DES_case_2.py's own event loop
# (see its "set arrival to machine" line) overwrites it with sim_time the moment
# the predecessor operation finishes. So ops[.][5] == 0 for a not-yet-dispatched
# non-first op means "hasn't actually arrived at its machine yet" -- it is NOT
# a legitimate zero release time (release dates from data_gen are always >= 1).
# WT must respect this distinction rather than treating "not yet arrived" the
# same as "arrived at t=0".
# ---------------------------------------------------------------------------
def _has_arrived(row):
    return row[5] > 0


# ---------------------------------------------------------------------------
# Node features: (I, CLB, WR, WINQ, WT)
# ---------------------------------------------------------------------------
def compute_node_features(instance, mach_finishes, sim_time, visible_op_ids,
                           dispatched_set, sro, op_finish_times=None, norm_const=None):
    """
    dispatched_set : set of opr_loc already dispatched (I=1) at sim_time
    sro            : precomputed suffix-sum work-remaining dict, sro[job_id][op_idx]
                     (reuse _precompute_job_views from DES_case_2.py)
    op_finish_times: optional dict opr_loc -> actual completion time, for ops that
                     have truly finished (tightens CLB/ready-time to exact values)
    norm_const     : optional pre-computed normalization constant; if None, computed
                     once from the instance via compute_norm_const().
    Returns dict: opr_loc -> [I, CLB_norm, WR_norm, WINQ_norm, WT_norm]
    """
    op_finish_times = op_finish_times or {}
    if norm_const is None:
        norm_const = compute_norm_const(instance)

    jobs = instance[0]
    ops = instance[1]
    clb = compute_clb(instance, mach_finishes, sim_time, visible_op_ids, op_finish_times)

    # group visible, not-yet-dispatched ops by machine (needed for WINQ lookahead)
    by_machine = {}
    for opr_loc in visible_op_ids:
        if opr_loc in dispatched_set:
            continue
        m = ops[opr_loc][2]
        by_machine.setdefault(m, []).append(opr_loc)

    feats = {}
    for opr_loc in visible_op_ids:
        row = ops[opr_loc]
        job_id, op_idx = row[0], row[1]

        I = 1 if opr_loc in dispatched_set else 0
        CLB = clb[opr_loc]
        WR = sro[job_id][op_idx]

        # FIX (2): WT reuses ops[.][5] exactly like DES_case_2.py's own rule
        # simulator (ns["WT"] = sim_time - opr_row[5]). If this op hasn't
        # actually arrived at its machine yet (row[5] == 0, only possible for
        # a later op of a job whose predecessor hasn't finished), WT = 0 --
        # it is genuinely not waiting anywhere yet, not "waiting since t=0".
        if I or not _has_arrived(row):
            WT = 0
        else:
            WT = max(0, sim_time - row[5])

        # FIX (3): WINQ looks at the DOWNSTREAM machine (next op in this job),
        # not this op's own machine -- this is what "Work-IN-Next-Queue" is
        # supposed to anticipate (congestion this job will hit next), matching
        # the classical dispatching-rule definition.
        n_ops_in_job = jobs[job_id][2]
        if op_idx + 1 < n_ops_in_job:
            next_loc = opr_loc + 1
            next_machine = ops[next_loc][2]
            queue_there = by_machine.get(next_machine, [])
            WINQ = (sum(ops[o][3] for o in queue_there) / len(queue_there)) if queue_there else 0
        else:
            WINQ = 0  # last op of the job has no downstream machine

        # PT: processing time of this operation (L2D feature)
        PT = row[3]

        # NS: number of successor operations in this job (L2D feature).
        # op_idx goes 0..n_ops-1, so successors = n_ops - 1 - op_idx.
        n_ops_in_job = jobs[job_id][2]
        NS = n_ops_in_job - 1 - op_idx

        # Normalize continuous time-scale features; NS normalized by job length.
        feats[opr_loc] = [
            I,
            CLB / norm_const,
            WR / norm_const,
            WINQ / norm_const,
            WT / norm_const,
            PT / norm_const,
            NS / max(n_ops_in_job - 1, 1),  # in [0, 1]
        ]

    return feats


# ---------------------------------------------------------------------------
# Edges
# ---------------------------------------------------------------------------
def build_conjunctive_edges(instance, visible_op_ids):
    """Directed edges (prev_op -> next_op) within the same job, both ends visible."""
    ops = instance[1]
    jobs = instance[0]
    visible = set(visible_op_ids)
    edges = []
    for opr_loc in visible_op_ids:
        job_id, op_idx = ops[opr_loc][0], ops[opr_loc][1]
        if op_idx < jobs[job_id][2] - 1:
            nxt = opr_loc + 1
            if nxt in visible:
                edges.append((opr_loc, nxt))
    return edges


def build_disjunctive_edges(instance, visible_op_ids, dispatched_set):
    """
    Undirected (represented as both-direction) edges between not-yet-dispatched ops
    sharing the same machine -- mirrors L2D's machine clique, restricted to the
    currently visible & not-yet-scheduled subset (adding-arc style: sparse, grows as
    more jobs are revealed rather than assuming the full future clique up front).
    """
    ops = instance[1]
    by_machine = {}
    for opr_loc in visible_op_ids:
        if opr_loc in dispatched_set:
            continue
        m = ops[opr_loc][2]
        by_machine.setdefault(m, []).append(opr_loc)

    edges = []
    for m, group in by_machine.items():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                edges.append((a, b))
                edges.append((b, a))
    return edges


def build_graph(instance, mach_finishes, sim_time, visible_op_ids, dispatched_set, sro,
                 op_finish_times=None, norm_const=None):
    """One-call convenience wrapper -> (node_feats: dict, edges: list[(src,dst)])."""
    node_feats = compute_node_features(instance, mach_finishes, sim_time,
                                        visible_op_ids, dispatched_set, sro,
                                        op_finish_times=op_finish_times,
                                        norm_const=norm_const)
    edges = build_conjunctive_edges(instance, visible_op_ids)
    edges += build_disjunctive_edges(instance, visible_op_ids, dispatched_set)
    return node_feats, edges