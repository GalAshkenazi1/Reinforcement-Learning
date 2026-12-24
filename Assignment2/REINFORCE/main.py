"""Train, evaluate and compare REINFORCE with and without a value-function baseline on CartPole-v1.

Every (agent, learning rate, seed) is trained in its own process. Output:

    results/runs/<agent>_lr<lr>_seed<seed>.json   everything measured in one run
    results/summary.csv                           one row per agent and learning rate (mean/std over seeds)
    figures/                                      all the plots

Finished runs are skipped, so an interrupted experiment can simply be started again.
Delete results/runs (or pass --results-dir) to train from scratch after changing the agents.
"""
import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import gymnasium as gym
import numpy as np
import torch
from torch.distributions import Categorical

import plots
from reinforce_agents import REINFORCE_Agent, REINFORCE_Baseline_Agent

HERE = os.path.dirname(os.path.abspath(__file__))
ENV_NAME = "CartPole-v1"
GAMMA = 0.99
AGENTS = {"reinforce": "REINFORCE", "reinforce_baseline": "REINFORCE with baseline"}

MAIN_LR = 1e-2                  # learning rate of the main comparison
SOLVED_REWARD = 475.0           # solved = average reward >= 475 ...
SOLVED_WINDOW = 100             # ... over 100 consecutive episodes (same as Assignment 1)
N_TEST_EPISODES = 100           # test episodes with the frozen final policy
CHECKPOINT_EVERY = 100          # episodes between gradient-variance measurements
CHECKPOINT_EPISODES = 30        # episodes sampled per gradient-variance measurement


def make_agent(name, lr, state_dim, action_dim):
    if name == "reinforce":
        return REINFORCE_Agent(state_dim, action_dim, lr=lr, gamma=GAMMA)
    return REINFORCE_Baseline_Agent(state_dim, action_dim, lr_policy=lr, lr_value=lr, gamma=GAMMA)


def rollout(policy, n_episodes, seed, greedy):
    """Play n_episodes with a frozen policy (all at once, for speed). Uses its own random generator,
    so it does not affect training. Returns [(states, actions)] per episode; reward = its length."""
    generator = torch.Generator().manual_seed(seed)
    envs = [gym.make(ENV_NAME) for _ in range(n_episodes)]
    obs = [env.reset(seed=seed + i)[0] for i, env in enumerate(envs)]
    episodes = [([], []) for _ in envs]
    active = list(range(n_episodes))
    while active:
        states = torch.as_tensor(np.stack([obs[i] for i in active]), dtype=torch.float32)
        with torch.no_grad():
            probs = policy(states)
        actions = probs.argmax(1) if greedy else torch.multinomial(probs, 1, generator=generator)[:, 0]
        still_active = []
        for i, state, action in zip(active, states, actions.tolist()):
            episodes[i][0].append(state)
            episodes[i][1].append(action)
            obs[i], _, terminated, truncated, _ = envs[i].step(action)
            if not (terminated or truncated):
                still_active.append(i)
        active = still_active
    for env in envs:
        env.close()
    return [(torch.stack(s), torch.tensor(a)) for s, a in episodes]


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


def episodes_to_solve(rewards):
    """First episode at which the average of the last SOLVED_WINDOW rewards reaches SOLVED_REWARD, or None."""
    if len(rewards) < SOLVED_WINDOW:
        return None
    averages = np.convolve(rewards, np.ones(SOLVED_WINDOW) / SOLVED_WINDOW, mode="valid")
    hits = np.flatnonzero(averages >= SOLVED_REWARD - 1e-9)
    return int(hits[0]) + SOLVED_WINDOW if len(hits) else None


def run_one(name, lr, seed, num_episodes, path):
    """Train and test one agent with one seed, and save everything measured to `path`."""
    torch.set_num_threads(1)    # runs are parallel already
    torch.distributions.Distribution.set_default_validate_args(False)  # only skips input checks (speed)
    torch.manual_seed(seed)     # both agents start from the same policy weights for the same seed
    env = gym.make(ENV_NAME)
    agent = make_agent(name, lr, env.observation_space.shape[0], env.action_space.n)
    env.close()

    history, variances = train(agent, num_episodes, seed)
    rewards = history["rewards"]
    solved = episodes_to_solve(rewards)
    test = {mode: [len(a) for _, a in rollout(agent.policy, N_TEST_EPISODES, 1_000_000, greedy=mode == "greedy")]
            for mode in ("greedy", "sampled")}
    result = {
        "agent": name, "lr": lr, "seed": seed, "num_episodes": num_episodes,
        "solved_episode": solved,
        "solved_steps": int(sum(rewards[:solved])) if solved else None,     # reward is 1 per step
        "solved_seconds": history["time"][solved - 1] if solved else None,
        # stability after solving: share of the later episodes that fall below the solved level
        "drop_rate": float(np.mean(np.array(rewards[solved:]) < SOLVED_REWARD))
                     if solved and solved < num_episodes else None,
        "last100_mean": float(np.mean(rewards[-100:])), "last100_std": float(np.std(rewards[-100:])),
        "train_seconds": history["time"][-1], "train_steps": int(sum(rewards)),
        "test_greedy": test["greedy"], "test_sampled": test["sampled"],
        "gradient_variance": variances, **history,
    }
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(result, f)
    os.replace(path + ".tmp", path)     # a run file only exists once it is complete
    return result


def summarize(runs):
    """Mean and std over seeds of every metric, for the runs of one agent and learning rate."""
    def stats(key, values):
        values = [v for v in values if v is not None]
        return {f"{key}_mean": np.mean(values) if values else None, f"{key}_std": np.std(values) if values else None}

    row = {"agent": runs[0]["agent"], "lr": runs[0]["lr"], "seeds": len(runs),
           "solved_seeds": sum(r["solved_episode"] is not None for r in runs)}
    # median over ALL seeds, an unsolved seed counting as "later than everything" (None = not reached)
    median = np.median([r["solved_episode"] or np.inf for r in runs])
    row["solved_episode_median_all_seeds"] = median if np.isfinite(median) else None
    for key in ("solved_episode", "solved_steps", "solved_seconds", "drop_rate"):  # solved seeds only
        row.update(stats(key, [r[key] for r in runs]))
    for key in ("last100_mean", "last100_std", "train_seconds"):
        row.update(stats(key, [r[key] for r in runs]))
    row.update(stats("ms_per_step", [1000 * r["train_seconds"] / r["train_steps"] for r in runs]))
    for mode in ("greedy", "sampled"):
        row.update(stats(f"test_{mode}", [np.mean(r[f"test_{mode}"]) for r in runs]))
        row[f"test_{mode}_min"] = min(min(r[f"test_{mode}"]) for r in runs)
        row[f"test_{mode}_max"] = max(max(r[f"test_{mode}"]) for r in runs)
    return row


def print_comparison(rows):
    """The main comparison table (both agents, at the main learning rate)."""
    def show(row, key, digits=0, scale=1):
        if row[f"{key}_mean"] is None:
            return "not solved"
        return f"{scale * row[f'{key}_mean']:.{digits}f} ± {scale * row[f'{key}_std']:.{digits}f}"

    median = lambda r: r["solved_episode_median_all_seeds"]
    lines = [
        ("Seeds solved", lambda r: f"{r['solved_seeds']}/{r['seeds']}"),
        ("Episodes to solve, median of all seeds", lambda r: "not reached" if median(r) is None else f"{median(r):.0f}"),
        ("Episodes to solve *", lambda r: show(r, "solved_episode")),
        ("Environment steps to solve *", lambda r: show(r, "solved_steps")),
        ("Training seconds to solve *", lambda r: show(r, "solved_seconds", 1)),
        ("Episodes below 475 after solving (%) *", lambda r: show(r, "drop_rate", 1, 100)),
        ("Total training time (s)", lambda r: show(r, "train_seconds", 1)),
        ("Training time per env step (ms)", lambda r: show(r, "ms_per_step", 3)),
        ("Reward, last 100 training episodes", lambda r: show(r, "last100_mean", 1)),
        ("Reward std within last 100 episodes", lambda r: show(r, "last100_std", 1)),
        ("Test reward, greedy policy", lambda r: show(r, "test_greedy", 1)),
        ("Test reward, greedy, min-max", lambda r: f"{r['test_greedy_min']}-{r['test_greedy_max']}"),
        ("Test reward, sampled policy", lambda r: show(r, "test_sampled", 1)),
    ]
    print(f"\n{'Metric (mean ± std over seeds)':<42}" + "".join(f"{AGENTS[r['agent']]:>26}" for r in rows))
    for title, value in lines:
        print(f"{title:<42}" + "".join(f"{value(r):>26}" for r in rows))
    print("* only over the seeds that solved the environment")


def report(results, results_dir, figures_dir, sweep_seeds):
    """Write results/summary.csv and all the figures, and print the comparison table."""
    groups = {}
    for r in sorted(results, key=lambda r: (r["lr"], list(AGENTS).index(r["agent"]), r["seed"])):
        groups.setdefault((r["agent"], r["lr"]), []).append(r)
    rows = [summarize(runs) for runs in groups.values()]
    with open(os.path.join(results_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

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
    print_comparison([r for r in rows if r["lr"] == MAIN_LR])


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

    results, jobs = [], []
    for lr in sorted({MAIN_LR, *args.lrs}, key=lambda lr: (lr != MAIN_LR, lr)):   # main comparison first
        for seed in range(args.seeds if lr == MAIN_LR else args.sweep_seeds):
            for name in AGENTS:
                path = os.path.join(runs_dir, f"{name}_lr{lr:g}_seed{seed}.json")
                if os.path.exists(path):
                    with open(path, encoding="utf-8") as f:
                        result = json.load(f)
                    if result["num_episodes"] == args.episodes:
                        results.append(result)
                        continue
                jobs.append((name, lr, seed, args.episodes, path))

    print(f"{len(results)} runs already finished, {len(jobs)} to run")
    if jobs:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            futures = [pool.submit(run_one, *job) for job in jobs]
            for i, future in enumerate(as_completed(futures), 1):
                r = future.result()
                results.append(r)
                print(f"[{i}/{len(jobs)}] {AGENTS[r['agent']]} lr={r['lr']:g} seed={r['seed']}: "
                      f"solved at {r['solved_episode']}, test {np.mean(r['test_greedy']):.1f}, "
                      f"{r['train_seconds']:.0f}s", flush=True)

    report(results, args.results_dir, args.figures_dir, args.sweep_seeds)
