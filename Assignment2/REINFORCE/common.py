"""Experiment code shared by Section 1 (REINFORCE) and Section 2 (Actor-Critic): the same evaluation, the same
"solved" rule, the same result files and the same parallel runner, so that the agents are directly comparable."""
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import gymnasium as gym
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

ENV_NAME = "CartPole-v1"
GAMMA = 0.99
SOLVED_REWARD = 475.0           # solved = average reward >= 475 ...
SOLVED_WINDOW = 100             # ... over 100 consecutive episodes (same as Assignment 1)
N_TEST_EPISODES = 100           # test episodes with the frozen final policy


def seed_run(seed):
    """Settings at the start of every run (each run has its own process)."""
    torch.set_num_threads(1)    # runs are parallel already
    torch.distributions.Distribution.set_default_validate_args(False)  # only skips input checks (speed)
    torch.manual_seed(seed)     # all agents start from the same policy weights for the same seed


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


def episodes_to_solve(rewards):
    """First episode at which the average of the last SOLVED_WINDOW rewards reaches SOLVED_REWARD, or None."""
    if len(rewards) < SOLVED_WINDOW:
        return None
    averages = np.convolve(rewards, np.ones(SOLVED_WINDOW) / SOLVED_WINDOW, mode="valid")
    hits = np.flatnonzero(averages >= SOLVED_REWARD - 1e-9)
    return int(hits[0]) + SOLVED_WINDOW if len(hits) else None


def save_run(config, history, policy, path):
    """Test the final policy, compute the metrics of one run and save everything to `path`.
    config: the fields that identify the run. history: per-episode lists, with at least "rewards" and "time"."""
    rewards = history["rewards"]
    num_episodes = len(rewards)
    solved = episodes_to_solve(rewards)
    test = {mode: [len(a) for _, a in rollout(policy, N_TEST_EPISODES, 1_000_000, greedy=mode == "greedy")]
            for mode in ("greedy", "sampled")}
    result = {
        **config, "num_episodes": num_episodes,
        "solved_episode": solved,
        "solved_steps": int(sum(rewards[:solved])) if solved else None,     # reward is 1 per step
        "solved_seconds": history["time"][solved - 1] if solved else None,
        # stability after solving: share of the later episodes that fall below the solved level
        "drop_rate": float(np.mean(np.array(rewards[solved:]) < SOLVED_REWARD))
                     if solved and solved < num_episodes else None,
        "last100_mean": float(np.mean(rewards[-100:])), "last100_std": float(np.std(rewards[-100:])),
        "train_seconds": history["time"][-1], "train_steps": int(sum(rewards)),
        "test_greedy": test["greedy"], "test_sampled": test["sampled"],
        **history,
    }
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(result, f)
    os.replace(path + ".tmp", path)     # a run file only exists once it is complete
    return result


def export_tensorboard(run, log_dir):
    """Write the per-episode history of a saved REINFORCE run as TensorBoard logs, replacing older logs of the run.
    The chart names are those of Actor-Critic (which logs while it trains), so all the agents share the charts."""
    os.makedirs(log_dir, exist_ok=True)
    for name in os.listdir(log_dir):
        if name.startswith("events.out.tfevents"):
            os.remove(os.path.join(log_dir, name))
    now = time.time()   # with the training time added, the "relative" axis of TensorBoard shows training seconds
    rewards = run["rewards"]
    with SummaryWriter(log_dir) as writer:
        for i, (reward, update, grad_norm, seconds) in enumerate(
                zip(rewards, run["updates"], run["grad_norms"], run["time"])):
            scalars = {"reward/episode": reward,
                       "reward/average_100_episodes": np.mean(rewards[max(0, i + 1 - SOLVED_WINDOW):i + 1]),
                       "gradient_norm/actor": grad_norm}
            if isinstance(update, (list, tuple)):       # with a baseline: (policy objective, value loss)
                scalars["loss/actor_objective"], scalars["loss/critic"] = update
            else:
                scalars["loss/actor_objective"] = update
            for tag, value in scalars.items():
                writer.add_scalar(tag, value, i + 1, walltime=now + seconds)
        for v in run["gradient_variance"]:
            for key in ("without", "with"):
                writer.add_scalar(f"gradient_variance/{key}_baseline", v[key], v["episode"])


def load_run(path, num_episodes):
    """The saved run, or None if it does not exist or has another number of episodes."""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            result = json.load(f)
        if result["num_episodes"] == num_episodes:
            return result
    return None


def run_all(run_one, jobs, num_episodes, workers, describe):
    """Results of all the jobs, in parallel; finished runs are loaded instead of trained again.
    jobs: argument tuples of run_one, the last argument being the path of the run file."""
    results, missing = [], []
    for job in jobs:
        result = load_run(job[-1], num_episodes)
        if result is None:
            missing.append(job)
        else:
            results.append(result)
    print(f"{len(results)} runs already finished, {len(missing)} to run", flush=True)
    if missing:
        with ProcessPoolExecutor(max_workers=min(workers, len(missing))) as pool:
            futures = [pool.submit(run_one, *job) for job in missing]
            for i, future in enumerate(as_completed(futures), 1):
                r = future.result()
                results.append(r)
                print(f"[{i}/{len(missing)}] {describe(r)} seed={r['seed']}: "
                      f"solved at {r['solved_episode']}, test {np.mean(r['test_greedy']):.1f}, "
                      f"{r['train_seconds']:.0f}s", flush=True)
    return results


def summarize(runs, config=("agent", "lr")):
    """Mean and std over seeds of every metric, for the runs of one configuration
    (the fields named in `config`)."""
    def stats(key, values):
        values = [v for v in values if v is not None]
        return {f"{key}_mean": np.mean(values) if values else None, f"{key}_std": np.std(values) if values else None}

    row = {**{key: runs[0][key] for key in config}, "seeds": len(runs),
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


def write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_comparison(rows, labels, csv_path=None, notes=()):
    """Print the comparison table, one column per row of `rows`, and optionally save it as CSV.
    labels: {agent name: column title}."""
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
    print(f"\n{'Metric (mean ± std over seeds)':<42}" + "".join(f"{labels[r['agent']]:>26}" for r in rows))
    for title, value in lines:
        print(f"{title:<42}" + "".join(f"{value(r):>26}" for r in rows))
    notes = ["* only over the seeds that solved the environment", *notes]
    print("\n".join(notes))
    if csv_path:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:    # -sig: so that Excel shows "±"
            writer = csv.writer(f)
            writer.writerow(["Metric (mean ± std over seeds)"] + [labels[r["agent"]] for r in rows])
            writer.writerows([title] + [value(r) for r in rows] for title, value in lines)
            writer.writerows([note] for note in notes)
