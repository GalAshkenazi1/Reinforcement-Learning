"""Train, evaluate and compare REINFORCE with and without a value-function baseline on CartPole-v1.

Every (agent, learning rate, seed) is trained in its own process. Output:

    results/runs/<agent>_lr<lr>_seed<seed>.json   everything measured in one run
    results/summary.csv                           one row per agent and learning rate (mean/std over seeds)
    results/tensorboard/                          view with: tensorboard --logdir <this folder>
    figures/                                      all the plots

Finished runs are skipped, so an interrupted experiment can simply be started again.
Delete results/runs (or pass --results-dir) to train from scratch after changing the agents.
"""
import argparse
import os
import time

import gymnasium as gym
import numpy as np
import torch
from torch.distributions import Categorical

import plots
from common import (ENV_NAME, GAMMA, SOLVED_REWARD, SOLVED_WINDOW, export_tensorboard, print_comparison, rollout,
                    run_all, save_run, seed_run, summarize, write_csv)
from reinforce_agents import REINFORCE_Agent, REINFORCE_Baseline_Agent

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = {"reinforce": "REINFORCE", "reinforce_baseline": "REINFORCE with baseline"}

MAIN_LR = 1e-2                  # learning rate of the main comparison
CHECKPOINT_EVERY = 100          # episodes between gradient-variance measurements
CHECKPOINT_EPISODES = 30        # episodes sampled per gradient-variance measurement


def make_agent(name, lr, state_dim, action_dim):
    if name == "reinforce":
        return REINFORCE_Agent(state_dim, action_dim, lr=lr, gamma=GAMMA)
    return REINFORCE_Baseline_Agent(state_dim, action_dim, lr_policy=lr, lr_value=lr, gamma=GAMMA)


def gradient_variance(agent, seed):
    """Total variance of the one-episode policy gradient, with and without the baseline, measured on the
    SAME frozen policy and the SAME episodes, so the only difference is the baseline itself."""
    params = list(agent.policy.parameters())
    grads = {"without": [], "with": []}
    for states, actions in rollout(agent.policy, CHECKPOINT_EPISODES, seed, greedy=False):
        T = len(actions)
        discounts = GAMMA ** torch.arange(T, dtype=torch.float32)
        returns = (1 - GAMMA ** torch.arange(T, 0, -1, dtype=torch.float32)) / (1 - GAMMA)  # reward is always 1
        with torch.no_grad():
            values = agent.value_net(states)
        log_probs = Categorical(agent.policy(states)).log_prob(actions)
        for key, weight in (("without", returns), ("with", returns - values)):
            grad = torch.autograd.grad((discounts * weight * log_probs).sum(), params, retain_graph=True)
            grads[key].append(torch.cat([g.flatten() for g in grad]))
    return {key: torch.stack(g).var(dim=0).sum().item() for key, g in grads.items()}


def train(agent, num_episodes, seed):
    """Train an agent. Returns the per-episode history"""
    env = gym.make(ENV_NAME)
    history = {"rewards": [], "updates": [], "grad_norms": [], "time": []}
    variances = []
    train_time = 0.0

    for episode in range(num_episodes):
        start = time.perf_counter()
        state, _ = env.reset(seed=seed if episode == 0 else None)
        done = False
        total_reward = 0.0
        while not done:
            action = agent.select_action(state)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            agent.store_reward(reward)
            total_reward += reward

        history["updates"].append(agent.update())
        train_time += time.perf_counter() - start  # measurements below are not counted as training time

        history["rewards"].append(total_reward)
        history["time"].append(train_time)
        # the gradients of the last update are still stored in the policy network
        history["grad_norms"].append(
            torch.sqrt(sum((p.grad ** 2).sum() for p in agent.policy.parameters())).item())

        if isinstance(agent, REINFORCE_Baseline_Agent) and (episode + 1) % CHECKPOINT_EVERY == 0:
            variances.append({"episode": episode + 1, **gradient_variance(agent, seed=10_000 + episode)})

    env.close()
    return history, variances


def run_one(name, lr, seed, num_episodes, path):
    """Train and test one agent with one seed, and save everything measured to `path`."""
    seed_run(seed)
    env = gym.make(ENV_NAME)
    agent = make_agent(name, lr, env.observation_space.shape[0], env.action_space.n)
    env.close()

    history, variances = train(agent, num_episodes, seed)
    return save_run({"agent": name, "lr": lr, "seed": seed}, {"gradient_variance": variances, **history},
                    agent.policy, path)


def report(results, results_dir, figures_dir, sweep_seeds):
    """Write results/summary.csv and all the figures, and print the comparison table."""
    groups = {}
    for r in sorted(results, key=lambda r: (r["lr"], list(AGENTS).index(r["agent"]), r["seed"])):
        groups.setdefault((r["agent"], r["lr"]), []).append(r)
    rows = [summarize(runs) for runs in groups.values()]
    write_csv(rows, os.path.join(results_dir, "summary.csv"))
    for r in results:
        export_tensorboard(r, os.path.join(results_dir, "tensorboard", f"{r['agent']}_lr{r['lr']:g}_seed{r['seed']}"))

    main_runs = {AGENTS[name]: groups[name, MAIN_LR] for name in AGENTS}
    window, out = SOLVED_WINDOW, {"out_dir": figures_dir}

    # Individual training curves of the first seed, in the Assignment 1 style
    for name, label in AGENTS.items():
        run = groups[name, MAIN_LR][0]
        label = f"{label} (seed {run['seed']})"
        updates = run["updates"]
        if name == "reinforce_baseline":    # its update() returns (policy objective, value loss)
            updates, value_losses = zip(*updates)
            plots.plot_loss_per_step(value_losses, filename=f"{name}_value_loss_per_step.png", label=label,
                                     quantity="Value loss (MSE)", **out)
        plots.plot_loss_per_step(updates, filename=f"{name}_policy_objective_per_step.png", label=label,
                                 quantity="Policy objective", **out)
        plots.plot_reward_per_episode(run["rewards"], filename=f"{name}_reward_per_episode.png", label=label, **out)

    # Comparisons over all seeds
    plots.plot_mean_curves({k: [r["rewards"] for r in v] for k, v in main_runs.items()}, window,
                           "Total reward per training episode", "Total reward", "comparison_reward.png",
                           hline=(SOLVED_REWARD, "Solved (475)"), ylim=(0, 510), **out)
    plots.plot_mean_curves({k: [r["grad_norms"] for r in v] for k, v in main_runs.items()}, window,
                           "Policy gradient norm per update", "Gradient norm", "comparison_gradient_norm.png", **out)
    plots.plot_solved_fraction({k: [r["solved_episode"] for r in v] for k, v in main_runs.items()},
                               main_runs[AGENTS["reinforce"]][0]["num_episodes"], "comparison_convergence.png", **out)
    plots.plot_test_rewards({k: [np.mean(r["test_greedy"]) for r in v] for k, v in main_runs.items()},
                            "comparison_test_reward.png", **out)
    variances = [r["gradient_variance"] for r in main_runs[AGENTS["reinforce_baseline"]]]
    if variances[0]:
        plots.plot_gradient_variance(variances, "comparison_gradient_variance.png", **out)
    if len({r["lr"] for r in rows}) > 1:
        # the same seeds for every learning rate
        sweep = [summarize([r for r in runs if r["seed"] < sweep_seeds]) for runs in groups.values()]
        plots.plot_lr_sweep({label: [r for r in sweep if r["agent"] == name] for name, label in AGENTS.items()},
                            "comparison_learning_rate.png", **out)
    print_comparison([r for r in rows if r["lr"] == MAIN_LR], AGENTS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seeds", type=int, default=10, help="seeds of the main comparison")
    parser.add_argument("--sweep-seeds", type=int, default=5, help="seeds per learning rate in the sweep")
    parser.add_argument("--lrs", type=float, nargs="+", default=[1e-3, 5e-3, 1e-2])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                        help="more is hardly faster, and distorts the measured training times")
    parser.add_argument("--results-dir", default=os.path.join(HERE, "results"))
    parser.add_argument("--figures-dir", default=os.path.join(HERE, "figures"))
    args = parser.parse_args()

    runs_dir = os.path.join(args.results_dir, "runs")
    os.makedirs(runs_dir, exist_ok=True)

    jobs = [(name, lr, seed, args.episodes, os.path.join(runs_dir, f"{name}_lr{lr:g}_seed{seed}.json"))
            for lr in sorted({MAIN_LR, *args.lrs}, key=lambda lr: (lr != MAIN_LR, lr))     # main comparison first
            for seed in range(args.seeds if lr == MAIN_LR else args.sweep_seeds)
            for name in AGENTS]
    results = run_all(run_one, jobs, args.episodes, args.workers, lambda r: f"{AGENTS[r['agent']]} lr={r['lr']:g}")

    report(results, args.results_dir, args.figures_dir, args.sweep_seeds)
