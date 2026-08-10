import math
from data_generation import data_gen
from DES_case_2 import _precompute_job_views
from graph_state import build_graph


class DJSSPGraphEnv:
    """
    Gym-like interface wrapping the DES event loop from DES_case_2.py.
    Instead of evaluating a fixed priority-rule string, step() takes an explicit
    action (which queued operation to dispatch) so a PPO policy can decide.

    Simplification vs. the original simulate(): when multiple machines finish at
    the exact same sim_time, they are resolved one at a time (first match) rather
    than as a batch. This only affects tie-breaking order on exact time ties and
    does not change the scheduling semantics otherwise.
    """

    def __init__(self, instance, no_jobs, no_warm):
        self.instance = instance
        self.no_jobs = no_jobs
        self.no_warm = no_warm
        self.jobs = instance[0]
        self.ops = instance[1]
        self.machs = instance[2]
        self.pts, self.sro, self.npt = _precompute_job_views(instance)

    # ------------------------------------------------------------------
    def reset(self):
        self.sim_time = 0
        self.no_finish = 0
        self.job_idx_scan = 0
        self.mach_finishes = {}
        self.dispatched = set()
        self.visible = []
        self.pending_machine = None

        self.sim_time = self.jobs[0][1]
        self._release_jobs_up_to(self.sim_time)
        self._advance_until_decision()
        return self._get_obs()

    def _release_jobs_up_to(self, t):
        while self.job_idx_scan < self.no_jobs and self.jobs[self.job_idx_scan][1] <= t:
            j = self.job_idx_scan
            first_loc = self.jobs[j][3]
            self.visible.append(first_loc)
            opr = self.ops[first_loc]
            m = opr[2]
            if self.machs[m].curr_opr != "Idle":
                self.machs[m].queue.append(opr)
            else:
                self.machs[m].curr_opr = opr
                self.mach_finishes[m] = t + opr[3]
                self.dispatched.add(first_loc)
            self.job_idx_scan += 1

    def _advance_until_decision(self):
        while True:
            if self.no_finish >= self.no_jobs:
                self.pending_machine = None
                return
            next_arrival = self.jobs[self.job_idx_scan][1] if self.job_idx_scan < self.no_jobs else math.inf
            next_finish = min(self.mach_finishes.values()) if self.mach_finishes else math.inf
            if next_arrival == math.inf and next_finish == math.inf:
                self.pending_machine = None
                return
            if next_arrival <= next_finish:
                self.sim_time = next_arrival
                self._release_jobs_up_to(self.sim_time)
                continue

            self.sim_time = next_finish
            fm = next(m for m, v in self.mach_finishes.items() if v == next_finish)
            opr = self.machs[fm].curr_opr
            if opr[1] < self.jobs[opr[0]][2] - 1:
                nxt = self.ops[opr[4] + 1]
                nxt[5] = self.sim_time
                self.visible.append(opr[4] + 1)
                m2 = nxt[2]
                if self.machs[m2].curr_opr != "Idle":
                    self.machs[m2].queue.append(nxt)
                else:
                    self.machs[m2].curr_opr = nxt
                    self.mach_finishes[m2] = self.sim_time + nxt[3]
                    self.dispatched.add(nxt[4])
            else:
                self.jobs[opr[0]][7] = self.sim_time
                self.no_finish += 1

            q = self.machs[fm].queue
            if q:
                self.pending_machine = fm
                return
            else:
                self.machs[fm].curr_opr = "Idle"
                del self.mach_finishes[fm]
            # else: machine idle, no queue -> keep advancing

    # ------------------------------------------------------------------
    def _get_obs(self):
        if self.pending_machine is None:
            return None
        q = self.machs[self.pending_machine].queue
        eligible = [opr[4] for opr in q]
        node_feats, edges = build_graph(self.instance, self.mach_finishes, self.sim_time,
                                         self.visible, self.dispatched, self.sro)
        return {"node_feats": node_feats, "edges": edges,
                "eligible": eligible, "machine": self.pending_machine}

    # ------------------------------------------------------------------
    def step(self, action_opr_loc):
        """action_opr_loc: global op index of the operation to dispatch next
        on self.pending_machine (must be one of obs['eligible'])."""
        m = self.pending_machine
        q = self.machs[m].queue
        idx = next(i for i, o in enumerate(q) if o[4] == action_opr_loc)
        opr = q.pop(idx)
        self.dispatched.add(opr[4])

        # Reward = negative waiting time of the dispatched operation.
        # opr[5] is set to sim_time when the op first arrives at its machine
        # (by data_gen for op_idx==0, by the event loop for later ops).
        # Normalized by per-instance workload scale for stable gradient magnitude.
        wait = (self.sim_time - opr[5]) if opr[5] > 0 else 0.0
        reward = -wait / self._norm_const()

        self.machs[m].curr_opr = opr
        self.mach_finishes[m] = self.sim_time + opr[3]

        self._advance_until_decision()

        done = self.pending_machine is None
        obs = self._get_obs()
        return obs, reward, done, {}

    def _norm_const(self):
        """Total processing time / n_machines -- same scale as graph_state.py."""
        total_pt = sum(row[3] for row in self.ops)
        n_mach = max(len(self.machs), 1)
        c = total_pt / n_mach
        return c if c > 0 else 1.0

    # ------------------------------------------------------------------
    def mean_flow_time(self):
        eval_jobs = self.jobs[self.no_warm:]
        return sum(j[7] - j[1] for j in eval_jobs) / len(eval_jobs)