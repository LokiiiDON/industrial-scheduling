# industrial-scheduling
# GIN+PPO for Dynamic Job Shop Scheduling (DJSSP)

A Deep Reinforcement Learning scheduler for the Dynamic Job Shop Scheduling Problem (DJSSP), combining Graph Isomorphism Networks (GIN) with Proximal Policy Optimization (PPO). Implemented as part of Master's research at Ritsumeikan University.

---

## Overview

Traditional dispatching rules (ATC, PT+WINQ) require manual design and lack adaptability across different shop floor configurations. This project trains an end-to-end GRL policy that learns scheduling decisions directly from a disjunctive graph representation of the shop floor state, evaluated inside a Discrete Event Simulation (DES) environment.

The architecture follows the L2D (Learning to Dispatch) design (Zhang et al., NeurIPS 2020), extended to handle **dynamic job arrivals** (release dates drawn from an exponential distribution) rather than the static JSSP setting assumed by the original paper.

---

## Results

Experimental setting: 10 machines, 20 operations/job, processing times U[1, 49], tightness factor 2.5, utilization 0.81, 500 jobs (first 100 discarded as warm-up).

| Method | Mean Flow Time | Notes |
|--------|:--------------:|-------|
| ATC | ~224 | State-of-the-art dispatching rule |
| PT+WINQ | ~213 | Composite dispatching rule |
| **GIN+PPO (ours)** | **~173** | Trained on single seed, 300 iterations |

GIN+PPO achieves approximately **23% reduction** in mean flow time vs. ATC and **19% reduction** vs. PT+WINQ.

> Note: Baseline figures are from May et al. (2026) under matched experimental parameters. Full multi-seed evaluation is in progress.

![Learning Curve](learning_curve.png)

The PPO loss converges cleanly by iteration ~150. Mean flow time decreases from ~183 at initialization to ~173 at convergence, with the 10-iteration moving average showing a clear downward trend.

---

## Architecture

```
Input: 7-dim node features per operation
  (I, CLB, WR, WINQ, WT, PT, NS)
       ↓
Linear(7 → 64) + ReLU
       ↓
GINLayer × 2   [h_v = MLP(h_v + Σ_{u→v} h_u)]
       ↓
Node embeddings h ∈ R^{N×64}
Graph embedding h_graph ∈ R^{1×64}  (mean pooling)
       ↓
Actor:  MLP([h_op ; h_graph] → 1) → softmax over eligible ops
Critic: MLP(h_graph → 1) → value estimate
```

**Key design choices:**
- GIN (vs. GCN) for stronger graph structure discrimination
- Shared GIN encoder between Actor and Critic
- Event-driven decision points: policy is only queried when a machine becomes idle with a non-empty queue
- Incremental graph reveal: only released jobs appear as nodes (Decima-style)
- 7-dim node features include PT and NS from L2D, plus WT/WINQ corrected for dynamic arrival semantics

---

## State Representation

The shop floor is modeled as a **disjunctive graph** with two edge types:

- **Conjunctive edges**: precedence within the same job (directed)
- **Disjunctive edges**: competition between undispatched ops on the same machine (undirected)

Node features are normalized by `C = total_processing_time / n_machines` to ensure scale-invariance across instance sizes.

| Feature | Description |
|---------|-------------|
| I | Dispatched flag (0/1) |
| CLB | Completion time lower bound |
| WR | Remaining work in job (suffix sum) |
| WINQ | Work in downstream machine queue |
| WT | Waiting time at current machine |
| PT | Processing time of this operation |
| NS | Number of successor operations |

---

## Training

| Hyperparameter | Value |
|----------------|-------|
| GIN hidden dim | 64 |
| GIN layers | 2 |
| PPO clip ε | 0.2 |
| PPO epochs K | 4 |
| γ (discount) | 1.0 |
| Entropy coef | 0.001 |
| Value coef | 0.1 |
| Grad clip | 0.5 |
| Actor/Encoder LR | 1e-3 |
| Critic LR | 1e-4 |

Reward: negative normalized waiting time `r = -(sim_time - arrival_time) / C`

---

## Project Structure

| File | Role |
|------|------|
| `data_generation.py` | Synthetic DJSSP instance generator |
| `DES_case_2.py` | Discrete Event Simulation engine + heuristic baselines |
| `graph_state.py` | Disjunctive graph builder + 7-dim node feature computation |
| `djssp_graph_env.py` | Gym-like RL environment wrapping the DES |
| `gin_ppo.py` | GIN encoder + Actor-Critic network |
| `train_ppo.py` | PPO training loop + learning curve plotting |
| `run_baseline.py` | ATC / PT+WINQ baseline evaluation |
| `smoke_test_env.py` | Environment sanity check (random policy) |
| `test_graph_state.py` | Unit tests for graph state correctness |

---

## Related Work

| Paper | Method | Difference from ours |
|-------|--------|----------------------|
| Zhang et al., NeurIPS 2020 (L2D) | GIN+PPO, static JSSP | Static job set; no dynamic arrivals |
| Liu et al., 2024 | GAT+PPO, DJSSP | Less realistic DES backbone |
| May et al., CIRP 2026 | LLM actor-critic, DES | Generates explicit priority functions; not end-to-end |
| PetriRL, 2024 | Colored Petri Net + Maskable PPO | Static JSSP only |

---

## Environment

```bash
conda create -n djssp python=3.11
conda activate djssp
pip install torch numpy pandas matplotlib
```

Run order:
```bash
python data_generation.py    # sanity check
python test_graph_state.py   # unit tests
python smoke_test_env.py     # env check
python run_baseline.py       # ATC / PT+WINQ baselines
python train_ppo.py          # PPO training
```

---

## Status

- [x] GIN+PPO training pipeline
- [x] DES-based evaluation environment
- [x] 7-dim node features with corrected WT/WINQ semantics
- [ ] Multi-seed evaluation (in progress)
- [ ] Scale-up to 2500 jobs (in progress)
- [ ] Comparison with GP-evolved rules from Salama et al. (2022)

---

## Author

Tang Duan (Loki) — Graduate School of Information Science and Engineering, Ritsumeikan University  
Research supervised under Prof. Kaihara Lab
