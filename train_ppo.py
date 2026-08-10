import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from data_generation import data_gen
from djssp_graph_env import DJSSPGraphEnv
from gin_ppo import ActorCritic


def rollout(env, model, device="cpu"):
    """Run one episode. Returns old_log_probs (detached), obs_list, a_idx_list,
    rewards, entropies, and mean_flow_time.
    obs_list + a_idx_list are kept so we can re-forward for multi-epoch PPO."""
    obs = env.reset()
    old_log_probs, obs_list, a_idx_list = [], [], []
    rewards, entropies = [], []

    while obs is not None:
        probs, _ = model(obs["node_feats"], obs["edges"], obs["eligible"], device)
        dist = Categorical(probs=probs)
        a_idx = dist.sample()
        action = obs["eligible"][a_idx.item()]

        old_log_probs.append(dist.log_prob(a_idx).detach())
        entropies.append(dist.entropy().detach())
        obs_list.append(obs)
        a_idx_list.append(a_idx.detach())

        obs, reward, done, _ = env.step(action)
        rewards.append(reward)
        if done:
            break

    return old_log_probs, obs_list, a_idx_list, rewards, entropies, env.mean_flow_time()


def ppo_update(optimizer, model, old_log_probs, obs_list, a_idx_list,
               rewards, K_epochs=4,
               clip_eps=0.2, vf_coef=0.1, pi_coef=1.0, ent_coef=0.001,
               gamma=1.0, device="cpu"):
    """Multi-epoch PPO update. Re-forwards the model on stored observations
    so that ratio != 1 from epoch 2 onward -- this is real PPO."""
    # ---- compute discounted returns (fixed target, not recomputed per epoch)
    returns = []
    R = 0.0
    for r in reversed(rewards):
        R = r + gamma * R
        returns.insert(0, R)
    returns = torch.tensor(returns, dtype=torch.float32)

    # normalize returns for value regression only
    ret_mean, ret_std = returns.mean(), returns.std() + 1e-8
    returns_norm = (returns - ret_mean) / ret_std

    old_lp = torch.stack(old_log_probs)  # [T], detached

    last_loss = 0.0
    for _ in range(K_epochs):
        # re-forward to get new log_probs and values
        new_log_probs, new_values, new_entropies = [], [], []
        for obs, a_idx in zip(obs_list, a_idx_list):
            probs, value = model(obs["node_feats"], obs["edges"],
                                 obs["eligible"], device)
            dist = Categorical(probs=probs)
            new_log_probs.append(dist.log_prob(a_idx))
            new_values.append(value)
            new_entropies.append(dist.entropy())

        new_lp = torch.stack(new_log_probs)       # [T]
        values_t = torch.stack(new_values)         # [T]
        entropy_t = torch.stack(new_entropies)     # [T]

        # advantages from raw returns minus current value estimate
        advantages = returns - values_t.detach()
        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # PPO clipped surrogate -- ratio != 1 from epoch 2 onward
        ratio = torch.exp(new_lp - old_lp)
        print(f"adv mean={advantages.mean():.4f} std={advantages.std():.4f} "
              f"ratio mean={ratio.mean():.4f} std={ratio.std():.4f}")
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        value_loss = F.mse_loss(values_t, returns_norm)
        entropy_loss = -entropy_t.mean()

        loss = pi_coef * policy_loss + vf_coef * value_loss + ent_coef * entropy_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()
        last_loss = loss.item()

    return last_loss


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    torch.manual_seed(0)
    device = "cpu"

    model = ActorCritic().to(device)
    optimizer = torch.optim.Adam([
    {'params': model.encoder.parameters(), 'lr': 1e-3},
    {'params': model.actor_head.parameters(), 'lr': 1e-3},
    {'params': model.critic_head.parameters(), 'lr': 1e-4},  # critic慢10倍
])

    no_j, warm_j = 500, 100
    n_iters = 300
    train_seeds = [565]   # single seed: overfit check first

    mft_history, loss_history = [], []

    for it in range(n_iters):
        seed = train_seeds[it % len(train_seeds)]
        instance = data_gen(seed_value=seed, no_jobs=no_j, no_operations=20,
                    no_machines=10, min_process=1, max_process=49,
                    tightness_factor=2.5, utilization=0.81)
        env = DJSSPGraphEnv(instance, no_j, warm_j)

        old_log_probs, obs_list, a_idx_list, rewards, entropies, mft = rollout(
            env, model, device)
        loss = ppo_update(optimizer, model, old_log_probs, obs_list, a_idx_list,
                          rewards, K_epochs=4)

        mft_history.append(mft)
        loss_history.append(loss)

        if it % 10 == 0 or it == n_iters - 1:
            print(f"iter {it:3d} | steps {len(rewards):4d} | "
                  f"mean_flow_time {mft:8.2f} | loss {loss:8.4f}")

    # ---- plot ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(mft_history, alpha=0.3, label="raw (per-iter)")
    window = 10
    if len(mft_history) >= window:
        ma = [sum(mft_history[max(0, i - window + 1):i + 1]) /
              len(mft_history[max(0, i - window + 1):i + 1])
              for i in range(len(mft_history))]
        axes[0].plot(ma, label=f"{window}-iter moving avg")
    axes[0].set_xlabel("training iteration")
    axes[0].set_ylabel("mean flow time")
    axes[0].set_title("Flow time during training")
    axes[0].legend()

    axes[1].plot(loss_history)
    axes[1].set_xlabel("training iteration")
    axes[1].set_ylabel("PPO loss")
    axes[1].set_title("Training loss")

    plt.tight_layout()
    plt.savefig("learning_curve.png", dpi=150)
    print("saved learning_curve.png")