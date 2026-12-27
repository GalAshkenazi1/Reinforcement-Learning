"""Train and evaluate one-step Actor-Critic on CartPole-v1, and compare it with the two Section 1 agents.

1. Tune the learning rates: every (actor, critic) pair of the grid, a few seeds each.
2. Train the best pair (most seeds solved, then fewest episodes to solve) on the seeds of Section 1.
3. Train EXTRA_PAIR on the same seeds too. It was added AFTER seeing the results of step 2: the rule above only
   looks at how fast a pair solves the environment, and the pair it picks often collapses later.
4. Compare with the REINFORCE runs of Section 1, which are only read. Run ../REINFORCE/main.py first.

The seeds, the "solved" rule, the test episodes and the result files are those of Section 1. Output:

    results/runs/actor_critic_lra<lr>_lrc<lr>_seed<seed>.json   everything measured in one run
    results/summary.csv                                         one row per learning rate pair
    results/comparison.csv                                      the comparison table
    results/reinforce_timing/runs/                              input: REINFORCE trained again on the computer of
                                                                these runs, only used for the training times
    results/tensorboard/                                        view with: tensorboard --logdir <this folder>
    figures/                                                    all the plots

Finished runs are skipped, so an interrupted experiment can simply be started again.
Delete results/runs (or pass --results-dir) to train from scratch after changing the agent.
"""
import argparse
import os
import time

import gymnasium as gym
import numpy as np
from torch.utils.tensorboard import SummaryWriter

from actor_critic_agent import ActorCriticAgent     # also makes the modules of ../REINFORCE importable
import plots
from common import (ENV_NAME, GAMMA, SOLVED_REWARD, SOLVED_WINDOW, load_run, print_comparison, run_all, save_run,
                    seed_run, summarize, write_csv)

HERE = os.path.dirname(os.path.abspath(__file__))
REINFORCE_AGENTS = {"reinforce": "REINFORCE", "reinforce_baseline": "REINFORCE with baseline"}
REINFORCE_LR = 1e-2             # learning rate of the main comparison in Section 1
LR_PAIR = ("lr_actor", "lr_critic")
EXTRA_PAIR = (1e-4, 5e-3)      # see step 3 above


def train(agent, num_episodes, seed, writer):
    """Train an agent, with an update at every step. Returns the per-episode history (means over the steps)"""
    env = gym.make(ENV_NAME)
    # updates: (policy objective, value loss), as in REINFORCE with baseline
    history = {"rewards": [], "updates": [], "squared_td_errors": [], "grad_norms": [], "time": []}
    train_time = 0.0

    for episode in range(num_episodes):
        start = time.perf_counter()
        state, _ = env.reset(seed=seed if episode == 0 else None)
        agent.reset_episode()
        done = False
        total_reward = 0.0
        steps = []
        while not done:
            action, log_prob = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            steps.append(agent.update_step(state, log_prob, reward, next_state, terminated))
            state = next_state
            total_reward += reward
        train_time += time.perf_counter() - start  # logging below is not counted as training time

        objectives, value_losses, td_errors, grad_norms = np.array(steps).T
        history["rewards"].append(total_reward)
        history["updates"].append((objectives.mean(), value_losses.mean()))
        history["squared_td_errors"].append((td_errors ** 2).mean())
        history["grad_norms"].append(grad_norms.mean())
        history["time"].append(train_time)

        for tag, value in (("reward/episode", total_reward),
                           ("reward/average_100_episodes", np.mean(history["rewards"][-SOLVED_WINDOW:])),
                           ("loss/actor_objective", objectives.mean()), ("loss/critic", value_losses.mean()),
                           ("td_error/mean", td_errors.mean()), ("td_error/mean_squared", (td_errors ** 2).mean()),
                           ("gradient_norm/actor", grad_norms.mean())):
            writer.add_scalar(tag, value, episode + 1)

    env.close()
    return history


def run_one(lr_actor, lr_critic, seed, num_episodes, log_dir, path):
    """Train and test one learning rate pair with one seed, and save everything measured to `path`."""
    seed_run(seed)
    env = gym.make(ENV_NAME)
    agent = ActorCriticAgent(env.observation_space.shape[0], env.action_space.n,
                             lr_policy=lr_actor, lr_value=lr_critic, gamma=GAMMA)
    env.close()

    if os.path.isdir(log_dir):      # logs of an interrupted run would be drawn on top of the new ones
        for name in os.listdir(log_dir):
            if name.startswith("events.out.tfevents"):
                os.remove(os.path.join(log_dir, name))
    with SummaryWriter(log_dir) as writer:
        history = train(agent, num_episodes, seed, writer)
    return save_run({"agent": "actor_critic", "lr_actor": lr_actor, "lr_critic": lr_critic, "seed": seed},
                    history, agent.policy, path)


def group_by_pair(results):
    groups = {}
    for r in sorted(results, key=lambda r: (r["lr_actor"], r["lr_critic"], r["seed"])):
        groups.setdefault((r["lr_actor"], r["lr_critic"]), []).append(r)
    return groups


def best_pair(rows):
    """Most seeds solved, then lowest median of episodes to solve, then highest final training reward."""
    def rank(row):
        median = row["solved_episode_median_all_seeds"]
        return -row["solved_seeds"], np.inf if median is None else median, -row["last100_mean_mean"]
    best = min(rows, key=rank)
    return best["lr_actor"], best["lr_critic"]


def load_reinforce(results_dir, seeds, num_episodes):
    """The Section 1 runs of the main comparison: {agent: one run per seed}."""
    runs = {}
    for name in REINFORCE_AGENTS:
        paths = [os.path.join(results_dir, "runs", f"{name}_lr{REINFORCE_LR:g}_seed{s}.json") for s in range(seeds)]
        runs[name] = [load_run(path, num_episodes) for path in paths]
        missing = [path for path, run in zip(paths, runs[name]) if run is None]
        if missing:
            raise SystemExit(f"No {num_episodes}-episode run in {missing[0]}: run ../REINFORCE/main.py first")
    return runs


def report(sweep, pair_runs, reinforce_runs, results_dir, figures_dir):
    """Write the summaries and all the figures, and print the comparison table.
    pair_runs: {learning rate pair: one run per seed}; the single-run figures show the last pair."""
    out = {"out_dir": figures_dir}

    # Learning rates
    if len(sweep) > 1:
        rows = [summarize(runs, ("agent", *LR_PAIR)) for runs in sweep.values()]
        write_csv(rows, os.path.join(results_dir, "summary.csv"))
        bars = {f"Critic lr {lr:g}": [r for r in rows if r["lr_critic"] == lr]
                for lr in sorted({r["lr_critic"] for r in rows})}
        plots.plot_lr_sweep(bars, "actor_critic_learning_rates.png", key="lr_actor", xlabel="Actor learning rate", **out)

    # Training curves of the first seed, in the style of Section 1
    run = list(pair_runs.values())[-1][0]
    label = f"Actor-Critic {run['lr_actor']:g}/{run['lr_critic']:g} (seed {run['seed']})"
    plots.plot_reward_per_episode(run["rewards"], filename="actor_critic_reward_per_episode.png", label=label, **out)
    for values, quantity, filename, log in (
            ([u[0] for u in run["updates"]], "Policy objective", "actor_critic_policy_objective_per_episode.png", False),
            ([u[1] for u in run["updates"]], "Value loss", "actor_critic_value_loss_per_episode.png", False),
            (run["squared_td_errors"], "Squared TD error", "actor_critic_squared_td_error_per_episode.png", True)):
        plots.plot_loss_per_step(values, filename=filename, label=label, quantity=quantity,
                                 per="episode (mean over its steps)", log=log, **out)

    # Comparison of all the agents over all seeds; Actor-Critic is labeled with its actor/critic learning rates
    by_label = {REINFORCE_AGENTS[name]: runs for name, runs in reinforce_runs.items()}
    by_label.update({f"Actor-Critic {a:g}/{c:g}": runs for (a, c), runs in pair_runs.items()})
    plots.plot_mean_curves({k: [r["rewards"] for r in v] for k, v in by_label.items()}, SOLVED_WINDOW,
                           "Total reward per training episode", "Total reward", "comparison_reward.png",
                           hline=(SOLVED_REWARD, "Solved (475)"), ylim=(0, 510), **out)
    plots.plot_mean_curves({k: [r["grad_norms"] for r in v] for k, v in by_label.items()}, SOLVED_WINDOW,
                           "Policy gradient norm per update (Actor-Critic: one step; REINFORCE: whole episode)",
                           "Gradient norm", "comparison_gradient_norm.png", log=True, **out)
    plots.plot_solved_fraction({k: [r["solved_episode"] for r in v] for k, v in by_label.items()},
                               run["num_episodes"], "comparison_convergence.png", **out)
    plots.plot_test_rewards({k: [np.mean(r["test_greedy"]) for r in v] for k, v in by_label.items()},
                            "comparison_test_reward.png", **out)

    rows = [{**summarize(runs, ()), "agent": label} for label, runs in by_label.items()]
    timing_dir = os.path.join(results_dir, "reinforce_timing")
    if os.path.isdir(timing_dir):
        timing_runs = load_reinforce(timing_dir, len(reinforce_runs["reinforce"]), run["num_episodes"])
        for row, runs in zip(rows, timing_runs.values()):
            timing = summarize(runs, ())
            row.update({k: v for k, v in timing.items() if k.startswith(("solved_seconds", "train_seconds", "ms_per"))})
        notes = ["Times of the REINFORCE agents: from separate runs on the same computer as Actor-Critic"]
    else:
        notes = ["Times of the REINFORCE agents: from Section 1, only comparable if it ran on this computer"]
    print_comparison(rows, {label: label for label in by_label}, os.path.join(results_dir, "comparison.csv"), notes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seeds", type=int, default=10, help="seeds of the main comparison")
    parser.add_argument("--sweep-seeds", type=int, default=3, help="seeds per learning rate pair in the sweep")
    parser.add_argument("--lrs-actor", type=float, nargs="+", default=[1e-4, 5e-4, 1e-3])
    parser.add_argument("--lrs-critic", type=float, nargs="+", default=[1e-3, 5e-3, 1e-2])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                        help="more is hardly faster, and distorts the measured training times")
    parser.add_argument("--results-dir", default=os.path.join(HERE, "results"))
    parser.add_argument("--figures-dir", default=os.path.join(HERE, "figures"))
    parser.add_argument("--reinforce-results", default=os.path.join(HERE, "..", "REINFORCE", "results"),
                        help="results folder of Section 1")
    parser.add_argument("--no-comparison", action="store_true", help="only train; do not load Section 1 or plot")
    args = parser.parse_args()

    os.makedirs(os.path.join(args.results_dir, "runs"), exist_ok=True)
    if not args.no_comparison:      # fail before the training, not after it
        reinforce_runs = load_reinforce(args.reinforce_results, args.seeds, args.episodes)

    def run_pairs(pairs, seeds):
        jobs = []
        for seed in range(seeds):
            for lr_actor, lr_critic in pairs:
                name = f"actor_critic_lra{lr_actor:g}_lrc{lr_critic:g}_seed{seed}"
                jobs.append((lr_actor, lr_critic, seed, args.episodes,
                             os.path.join(args.results_dir, "tensorboard", name),
                             os.path.join(args.results_dir, "runs", name + ".json")))
        return group_by_pair(run_all(run_one, jobs, args.episodes, args.workers,
                                     lambda r: f"Actor-Critic lr={r['lr_actor']:g}/{r['lr_critic']:g}"))

    sweep = run_pairs([(a, c) for a in args.lrs_actor for c in args.lrs_critic], args.sweep_seeds)
    best = best_pair([summarize(runs, ("agent", *LR_PAIR)) for runs in sweep.values()])
    print(f"Best learning rates: actor {best[0]:g}, critic {best[1]:g}")
    pair_runs = {pair: run_pairs([pair], args.seeds)[pair] for pair in dict.fromkeys([best, EXTRA_PAIR])}

    if not args.no_comparison:
        report(sweep, pair_runs, reinforce_runs, args.results_dir, args.figures_dir)
