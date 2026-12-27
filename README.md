# Deep Reinforcement Learning: Assignment 2, Policy Gradient Methods

Gal Ashkenazi and Tom (Miryam) Eshdat

REINFORCE, REINFORCE with a value-function baseline, and one-step Actor-Critic on CartPole-v1.

## 1. Setup

Python 3.12 is required (tested on Windows 11, CPU only; no GPU is needed). Run all the commands from the
folder that contains this README.

With Conda:

```
conda create -n drl_ass2 python=3.12
conda activate drl_ass2
pip install -r requirements.txt
```

Or with venv:

```
python -m venv venv
venv\Scripts\activate            (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```

## 2. Quick run: rebuild our results

The trained runs are included in the `results/runs` folders. The scripts skip every run that is already finished,
so these commands do not train: they rebuild the tables and figures of the report in about a minute.

Run them in this order, because Section 2 reads the results of Section 1.

**Section 1, REINFORCE with and without baseline**

```
python ./Assignment2/REINFORCE/main.py
```

**Section 2, Actor-Critic, and its comparison with the two agents of Section 1**

```
python ./Assignment2/Actor_Critic/main.py
```

Each command prints its comparison table and saves its figures in the `figures` folder next to the script.

**TensorBoard, the training graphs of both sections**

```
tensorboard --logdir ./Assignment2
```

Then open http://localhost:6006 in a browser. Stop it with Ctrl+C.

## 3. Full run: train everything from scratch

These commands train all the agents again and save to new folders, so our results are not overwritten.
Run them in this order.

**Section 1** (40 runs, about 10 minutes)

```
python ./Assignment2/REINFORCE/main.py --results-dir ./new_results/REINFORCE --figures-dir ./new_figures/REINFORCE
```

**Section 2** (up to 41 runs, about 35 minutes)

```
python ./Assignment2/Actor_Critic/main.py --results-dir ./new_results/Actor_Critic --figures-dir ./new_figures/Actor_Critic --reinforce-results ./new_results/REINFORCE
```

The times are for a computer with 20 logical cores, training 10 runs in parallel. By default half of the logical
cores are used; change this with `--workers N`.

The seeds are fixed, but floating-point differences between computers can change individual runs, so the numbers may
differ slightly from the report. An interrupted run can be continued by running the same command again.

**Short check that training works** (a few seconds; the results are meaningless after so few episodes)

```
python ./Assignment2/REINFORCE/main.py --episodes 20 --seeds 2 --sweep-seeds 1 --results-dir ./check/REINFORCE --figures-dir ./check/figures1
python ./Assignment2/Actor_Critic/main.py --episodes 20 --seeds 2 --sweep-seeds 1 --results-dir ./check/Actor_Critic --figures-dir ./check/figures2 --reinforce-results ./check/REINFORCE
```

`--help` lists all the options of each script.

## 4. What each command covers

The open questions of both sections are answered in the report. The code covers the programming questions:

| Assignment question | Code | Command |
|---|---|---|
| Section 1: basic REINFORCE | `REINFORCE_Agent` in `Assignment2/REINFORCE/reinforce_agents.py` | `python ./Assignment2/REINFORCE/main.py` |
| Section 1: REINFORCE with a value-function baseline | `REINFORCE_Baseline_Agent` in the same file | same command |
| Section 1: comparison of the two | `Assignment2/REINFORCE/main.py` | same command |
| Section 2: Actor-Critic | `ActorCriticAgent` in `Assignment2/Actor_Critic/actor_critic_agent.py` | `python ./Assignment2/Actor_Critic/main.py` |
| Section 2: comparison with the previous two models | `Assignment2/Actor_Critic/main.py` | same command |

**Section 1 command:** trains both agents with learning rate 0.01 on 10 seeds, and with 0.001 and 0.005 on 5 seeds.

**Section 2 command:** scans 9 pairs of actor and critic learning rates on 3 seeds, trains the best pair and the pair
0.0001/0.005 on 10 seeds, and compares them with the Section 1 agents.

Every run has 1000 episodes, and its final policy is tested on 100 episodes.

## 5. Files

```
requirements.txt                     libraries and versions
Assignment2/
    REINFORCE/
        main.py                      runs Section 1
        reinforce_agents.py          the two REINFORCE agents and their networks
        common.py                    experiment code shared by both sections
        plots.py                     plots shared by both sections
    Actor_Critic/
        main.py                      runs Section 2
        actor_critic_agent.py        the Actor-Critic agent
```

Next to each `main.py`:

- `figures/`: the plots.
- `results/runs/`: the measurements of every run.
- `results/summary.csv`: a summary for every learning rate.
- `results/tensorboard/`: the TensorBoard logs.

`Actor_Critic/results/` also has `comparison.csv` (the table comparing all the agents) and `reinforce_timing/`
(REINFORCE runs repeated on the computer that trained Actor-Critic, used only to compare training times).
