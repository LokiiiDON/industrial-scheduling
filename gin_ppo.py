import torch
import torch.nn as nn
import torch.nn.functional as F


def graph_to_tensors(node_feats, edges, device="cpu"):
    """dict{opr_loc:[5 feats]}, list[(src_opr_loc,dst_opr_loc)] -> tensors + index map."""
    op_ids = sorted(node_feats.keys())
    idx_map = {op: i for i, op in enumerate(op_ids)}
    x = torch.tensor([node_feats[op] for op in op_ids], dtype=torch.float32, device=device)
    if edges:
        src = torch.tensor([idx_map[s] for s, d in edges], dtype=torch.long, device=device)
        dst = torch.tensor([idx_map[d] for s, d in edges], dtype=torch.long, device=device)
    else:
        src = torch.zeros(0, dtype=torch.long, device=device)
        dst = torch.zeros(0, dtype=torch.long, device=device)
    return x, src, dst, idx_map, op_ids


class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(num_layers - 1):
            layers += [nn.Linear(d, hidden_dim), nn.ReLU()]
            d = hidden_dim
        layers += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class GINLayer(nn.Module):
    """h_v = MLP((1+eps)*h_v + sum_{u: (u,v) in E} h_u)   -- eps fixed to 0, per L2D/GIN paper."""
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.mlp = MLP(dim, hidden_dim, dim, num_layers=2)
        self.bn = nn.BatchNorm1d(dim)

    def forward(self, h, src, dst):
        agg = torch.zeros_like(h)
        if src.numel() > 0:
            agg.index_add_(0, dst, h[src])
        out = h + agg  # eps = 0
        out = self.mlp(out)
        if out.shape[0] > 1:
            out = self.bn(out)
        return F.relu(out)


class GINEncoder(nn.Module):
    """K=2 GIN layers, hidden_dim=64 (L2D defaults). Input: 7-dim node features
    (I, CLB, WR, WINQ, WT, PT, NS)."""
    def __init__(self, in_dim=7, hidden_dim=64, k=2):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList([GINLayer(hidden_dim, hidden_dim) for _ in range(k)])

    def forward(self, x, src, dst):
        h = F.relu(self.proj(x))
        for layer in self.layers:
            h = layer(h, src, dst)
        h_graph = h.mean(dim=0, keepdim=True)  # average pooling -> [1, hidden_dim]
        return h, h_graph


class ActorCritic(nn.Module):
    """Shares the GIN encoder between actor and critic (L2D design).
    Actor: score(a) = MLP([node_emb(a), graph_emb]) -> softmax over eligible actions.
    Critic: MLP(graph_emb) -> scalar value estimate.
    """
    def __init__(self, in_dim=7, gin_hidden=64, actor_hidden=32, critic_hidden=32, k=2):
        super().__init__()
        self.encoder = GINEncoder(in_dim, gin_hidden, k)
        self.actor_head = MLP(gin_hidden * 2, actor_hidden, 1, num_layers=2)
        self.critic_head = MLP(gin_hidden, critic_hidden, 1, num_layers=2)

    def forward(self, node_feats, edges, eligible_op_ids, device="cpu"):
        x, src, dst, idx_map, op_ids = graph_to_tensors(node_feats, edges, device)
        h, h_graph = self.encoder(x, src, dst)

        elig_local = [idx_map[o] for o in eligible_op_ids]
        elig_h = h[elig_local]                                   # [n_elig, hidden]
        g_rep = h_graph.expand(len(elig_local), -1)               # [n_elig, hidden]
        scores = self.actor_head(torch.cat([elig_h, g_rep], dim=1)).squeeze(-1)  # [n_elig]
        probs = F.softmax(scores, dim=0)

        value = self.critic_head(h_graph).squeeze()
        return probs, value