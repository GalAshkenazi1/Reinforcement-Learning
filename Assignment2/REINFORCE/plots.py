"""Training figures, in the same style as Assignment1/dqn_cartpole/plots.py."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # figures are only saved, never shown
import matplotlib.pyplot as plt

FIGURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")


def _save(fig, filename, out_dir=None):
    out_dir = out_dir or FIGURES_DIR
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def _moving_average(values, window):
    values = np.asarray(values, dtype=float)
    if window <= 1 or len(values) < window:
        return None
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def plot_loss_per_step(losses, window=50, filename="loss_per_step.png", out_dir=None,
                       label="REINFORCE", quantity="Loss", per="training step", log=False):
    """losses: value of `quantity` at every training (gradient) step; REINFORCE does one step per episode.
    Raw values are drawn faintly, with a moving average over `window` steps on top.
    per: what one value belongs to, for agents that are not plotted per training step."""
    fig, ax = plt.subplots(figsize=(10, 4))
    steps = np.arange(1, len(losses) + 1)
    ax.plot(steps, losses, linewidth=0.5, alpha=0.4, label=quantity)

    avg = _moving_average(losses, window)
    if avg is not None:
        ax.plot(steps[window - 1:], avg, linewidth=1.5, label=f"Moving average ({window})")
        ax.legend()

    ax.set_title(f"{label} {quantity[0].lower() + quantity[1:]} per {per}")
    ax.set_xlabel(per.split(" (")[0].capitalize())
    if log:
        ax.set_yscale("log")
    ax.set_ylabel(quantity)
    ax.grid(alpha=0.3)
    _save(fig, filename, out_dir)


def plot_reward_per_episode(rewards, window=50, filename="reward_per_episode.png", out_dir=None,
                            label="REINFORCE"):
    """rewards: total reward of every training episode.
    Raw reward is drawn faintly, with a moving average over `window` episodes on top."""
    fig, ax = plt.subplots(figsize=(10, 4))
    episodes = np.arange(1, len(rewards) + 1)
    ax.plot(episodes, rewards, linewidth=0.8, alpha=0.5, label="Total reward")

    avg = _moving_average(rewards, window)
    if avg is not None:
        ax.plot(episodes[window - 1:], avg, linewidth=1.8, label=f"Moving average ({window})")
        ax.legend()

    ax.set_title(f"{label} total reward per training episode")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total reward")
    ax.grid(alpha=0.3)
    _save(fig, filename, out_dir)


# ---- Comparisons of several agents over several seeds ----

def _finish(fig, ax, title, xlabel, ylabel, filename, out_dir):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    _save(fig, filename, out_dir)


def plot_mean_curves(curves, window, title, ylabel, filename, hline=None, ylim=None, out_dir=None, log=False):
    """curves: {agent: one list per seed}. Every seed is smoothed with a moving average over `window`
    episodes; the line is the mean over seeds and the band is +- one std over seeds.
    log: logarithmic y axis, with the median and the 25-75% range instead (mean - std can be negative)."""
    fig, ax = plt.subplots(figsize=(10, 4))
    for label, seeds in curves.items():
        w = window if len(seeds[0]) >= window else 1
        smooth = np.array([np.convolve(s, np.ones(w) / w, mode="valid") for s in seeds])
        x = np.arange(w, len(seeds[0]) + 1)
        if log:
            low, mid, high = np.percentile(smooth, [25, 50, 75], axis=0)
        else:
            mid, std = smooth.mean(axis=0), smooth.std(axis=0)
            low, high = mid - std, mid + std
        line, = ax.plot(x, mid, linewidth=1.8, label=label)
        ax.fill_between(x, low, high, color=line.get_color(), alpha=0.2, linewidth=0)
    if hline:
        ax.axhline(hline[0], color="gray", linestyle="--", linewidth=1, label=hline[1])
    if ylim:
        ax.set_ylim(*ylim)
    if log:
        ax.set_yscale("log")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)  # below, so it hides no data
    spread = "median and 25-75% range" if log else "mean ± std"
    title = f"{title}\n(moving average over {w} episodes, {spread} over {len(seeds)} seeds)"
    _finish(fig, ax, title, "Episode", ylabel, filename, out_dir)


def plot_solved_fraction(solved, num_episodes, filename, out_dir=None):
    """solved: {agent: episode at which each seed solved the environment, None if it never did}."""
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(num_episodes + 1)
    for label, episodes in solved.items():
        percent = [100 * np.mean([e is not None and e <= i for e in episodes]) for i in x]
        ax.step(x, percent, where="post", linewidth=1.8, label=label)
    ax.set_ylim(-3, 103)
    ax.legend()
    _finish(fig, ax, "Convergence: seeds that reached an average reward of 475 over 100 episodes",
            "Episode", "Seeds solved (%)", filename, out_dir)


def plot_test_rewards(rewards, filename, out_dir=None):
    """rewards: {agent: mean test reward of each seed}. One dot per seed, black line = mean over seeds."""
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, (label, values) in enumerate(rewards.items()):
        ax.scatter(i + np.linspace(-0.15, 0.15, len(values)), values, s=45, alpha=0.7)
        ax.hlines(np.mean(values), i - 0.25, i + 0.25, color="black", linewidth=1.8)
    ax.set_xticks(range(len(rewards)), list(rewards))
    ax.set_xlim(-0.5, len(rewards) - 0.5)
    ax.set_ylim(0, 510)
    _finish(fig, ax, "Test reward of the final greedy policy (dot = one seed, line = mean)",
            "", "Mean test reward", filename, out_dir)


def plot_gradient_variance(variances, filename, out_dir=None):
    """variances: per seed, a list of {"episode", "without", "with"}. Both estimators are measured on the same
    policies and episodes. Lines are medians over seeds, bands the 25-75% range."""
    fig, ax = plt.subplots(figsize=(10, 4))
    episodes = [v["episode"] for v in variances[0]]
    for key, label in (("without", "Without baseline"), ("with", "With baseline")):
        values = np.array([[v[key] for v in seed] for seed in variances])
        low, mid, high = np.percentile(values, [25, 50, 75], axis=0)
        line, = ax.plot(episodes, mid, marker="o", linewidth=1.8, label=label)
        ax.fill_between(episodes, low, high, color=line.get_color(), alpha=0.2, linewidth=0)
    ax.set_yscale("log")
    ax.legend()
    _finish(fig, ax, "Variance of the policy gradient estimate, same policies and episodes\n"
            f"(median and 25-75% range over {len(variances)} seeds)",
            "Training episode", "Total variance (log scale)", filename, out_dir)


def plot_lr_sweep(rows, filename, out_dir=None):
    """rows: {bar label: one summary row per learning rate}"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    spacing = 0.7 / len(rows)
    for i, (label, agent_rows) in enumerate(rows.items()):
        x = np.arange(len(agent_rows)) + (i - (len(rows) - 1) / 2) * spacing
        axes[0].bar(x, [100 * r["solved_seeds"] / r["seeds"] for r in agent_rows], spacing - 0.02, label=label)
        axes[1].bar(x, [r["last100_mean_mean"] for r in agent_rows], spacing - 0.02, label=label,
                    yerr=[r["last100_mean_std"] for r in agent_rows], capsize=3)
    for ax, title, ylabel, top in ((axes[0], "Seeds solved", "Seeds solved (%)", 105),
                                   (axes[1], "Final training reward (mean ± std)", "Reward, last 100 episodes", None)):
        ax.set_xticks(range(len(agent_rows)), [f"{r['lr']:g}" for r in agent_rows])
        ax.set_title(title)
        ax.set_xlabel("Learning rate")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, top)
        ax.grid(alpha=0.3, axis="y")
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(rows), bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    _save(fig, filename, out_dir)


def plot_lr_heatmap(rows, filename, out_dir=None):
    """rows: one summary row per pair of actor and critic learning rates. Every cell shows its value, so 0 is
    visible too; a pair that was not run is an empty cell."""
    actors = sorted({r["lr_actor"] for r in rows})
    critics = sorted({r["lr_critic"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, title, top, value, text in (
            (axes[0], "Seeds solved (%)", 100, lambda r: 100 * r["solved_seeds"] / r["seeds"],
             lambda r: f"{100 * r['solved_seeds'] / r['seeds']:.0f}%\n({r['solved_seeds']} of {r['seeds']})"),
            (axes[1], "Reward, last 100 training episodes (mean ± std)", 500, lambda r: r["last100_mean_mean"],
             lambda r: f"{r['last100_mean_mean']:.0f}\n± {r['last100_mean_std']:.0f}")):
        grid = np.full((len(actors), len(critics)), np.nan)
        for r in rows:
            i, j = actors.index(r["lr_actor"]), critics.index(r["lr_critic"])
            grid[i, j] = value(r)
            ax.text(j, i, text(r), ha="center", va="center", fontsize=11,
                    color="white" if grid[i, j] > 0.55 * top else "black")
        image = ax.imshow(grid, cmap="Blues", vmin=0, vmax=top, aspect="auto")
        ax.set_xticks(range(len(critics)), [f"{lr:g}" for lr in critics])
        ax.set_yticks(range(len(actors)), [f"{lr:g}" for lr in actors])
        # white gaps between the cells
        ax.set_xticks(np.arange(len(critics) - 1) + 0.5, minor=True)
        ax.set_yticks(np.arange(len(actors) - 1) + 0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Critic learning rate")
        ax.set_ylabel("Actor learning rate")
        fig.colorbar(image, ax=ax)
    fig.tight_layout()
    _save(fig, filename, out_dir)
