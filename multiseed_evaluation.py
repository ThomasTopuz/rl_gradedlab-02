"""Reproduce the historical manual experiment's seed robustness evaluation.

The new Optuna robustness comparison is run by the updated notebook instead.

Run: .venv/bin/python multiseed_evaluation.py
Completed training runs are reused; evaluation is always executed afresh.
Four independent CPU training processes write robustness_seed*_run.log.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRAINING_SEEDS = [42, 7, 123, 2026, 31415]
EVALUATION_SEEDS = list(range(50_000, 50_200))


def load_implementation():
    notebook = json.loads((ROOT / "DQN_lands_on_the_moon updated.ipynb").read_text())
    scope = {}
    for index in (1, 3):
        exec(compile("".join(notebook["cells"][index]["source"]),
                     f"notebook cell {index}", "exec"), scope)
    scope["ARTIFACTS"] = ROOT / "artifacts"
    return scope


def summarize(frame):
    return dict(episodes=len(frame), mean_reward=float(frame.reward.mean()),
                sample_std=float(frame.reward.std(ddof=1)),
                median_reward=float(frame.reward.median()),
                min_reward=float(frame.reward.min()),
                p10_reward=float(frame.reward.quantile(.1)),
                max_reward=float(frame.reward.max()),
                fraction_ge_200=float((frame.reward >= 200).mean()),
                negative_return_episodes=int((frame.reward < 0).sum()),
                truncated_episodes=int(frame.truncated.sum()),
                mean_episode_length=float(frame.length.mean()))


def evaluate_fresh(agent, seeds, scope):
    # A new Box2D world per seed prevents environment reuse/order from affecting
    # exact replay of individual episodes. Training/validation stay unchanged.
    return scope["pd"].concat([scope["evaluate"](agent, [seed]) for seed in seeds],
                              ignore_index=True)


def train_seed(seed):
    scope = load_implementation()
    artifacts = scope["ARTIFACTS"]
    config = json.loads((artifacts / "main_config.json").read_text())
    name = f"robustness_seed{seed}"
    expected_config = {**config, "seed": seed}
    completion = artifacts / f"{name}_completed.json"
    if completion.exists():
        assert json.loads((artifacts / f"{name}_config.json").read_text()) == expected_config
    else:
        result = scope["train"](scope["Config"].from_dict(expected_config), name,
                                validation_seeds=list(range(10_000, 10_005)))
        completion.write_text(json.dumps(result, indent=2) + "\n")


def main():
    scope = load_implementation()
    scope["VALIDATION_SEEDS"] = list(range(10_000, 10_005))
    np, pd = scope["np"], scope["pd"]
    artifacts = scope["ARTIFACTS"]
    assert set(EVALUATION_SEEDS).isdisjoint(
        scope["VALIDATION_SEEDS"] + scope["TEST_SEEDS"] + [scope["VIDEO_SEED"]])
    config = json.loads((artifacts / "main_config.json").read_text())
    protocol = dict(training_seeds=TRAINING_SEEDS, evaluation_seeds=EVALUATION_SEEDS,
                    validation_seeds=scope["VALIDATION_SEEDS"], epsilon=0.0,
                    selection="Best mean on five validation seeds, every 50,000 transitions",
                    main_checkpoint_unchanged=True, config=config,
                    development_training_seed=42,
                    fresh_replication_seeds=TRAINING_SEEDS[1:],
                    evaluation_environment="New Gymnasium/Box2D environment for every seed",
                    note="All seeds and budgets fixed before observing fresh test outcomes.")
    (artifacts / "multiseed_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    # Independent Python processes, one Torch CPU thread each. Separate logs and
    # artifact prefixes keep training runs isolated while using four CPU cores.
    processes = []
    try:
        for seed in TRAINING_SEEDS[1:]:
            with (artifacts / f"robustness_seed{seed}_run.log").open("a") as log:
                processes.append(subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), "--train-only", str(seed)],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT))
        for process in processes:
            if process.wait() != 0:
                raise RuntimeError("Training process failed; inspect robustness_seed*_run.log")
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                process.wait()
    rows, episodes = [], []
    for seed in TRAINING_SEEDS:
        name = "main" if seed == 42 else f"robustness_seed{seed}"
        policy_path = artifacts / f"{name}_best.pt"
        policy = scope["DQNAgent"].load(policy_path)
        frame = evaluate_fresh(policy, EVALUATION_SEEDS, scope)
        frame.insert(0, "training_seed", seed)
        frame.to_csv(artifacts / f"{name}_evaluation_200.csv", index=False)
        validation = pd.read_csv(artifacts / f"{name}_validation.csv")
        selected = validation.loc[validation["mean"].idxmax()]
        row = dict(training_seed=seed, checkpoint=policy_path.name,
                   checkpoint_sha256=hashlib.sha256(policy_path.read_bytes()).hexdigest(),
                   selected_step=int(selected.step), validation_mean=float(selected["mean"]),
                   **summarize(frame))
        rows.append(row)
        episodes.append(frame)
        print(f"TEST seed {seed}: {row}", flush=True)
    per_seed = pd.DataFrame(rows)
    all_episodes = pd.concat(episodes, ignore_index=True)
    per_seed.to_csv(artifacts / "multiseed_summary.csv", index=False)
    all_episodes.to_csv(artifacts / "multiseed_episodes.csv", index=False)
    # Resample training runs as clusters; do not treat all 1,000 episodes as
    # independent training replicates. Five runs still give an uncertain interval.
    rng = np.random.default_rng(8675309)
    means = per_seed.mean_reward.to_numpy()
    bootstrap = rng.choice(means, size=(20_000, len(means)), replace=True).mean(axis=1)
    main_rewards = episodes[0].reward.to_numpy()
    main_bootstrap = rng.choice(main_rewards, size=(20_000, len(main_rewards)), replace=True).mean(axis=1)
    result = dict(protocol=protocol, per_training_seed=rows,
                  aggregate=summarize(all_episodes),
                  training_seed_mean_sd=float(means.std(ddof=1)),
                  training_seed_mean_min=float(means.min()),
                  training_seed_mean_max=float(means.max()),
                  fresh_replications_mean=float(means[1:].mean()),
                  cluster_bootstrap_mean_ci95=np.quantile(bootstrap, [.025, .975]).tolist(),
                  main_episode_bootstrap_mean_ci95=np.quantile(main_bootstrap, [.025, .975]).tolist(),
                  uncertainty="Cluster interval resamples five training runs on the fixed test panel; "
                              "main interval resamples episodes for the submitted policy. "
                              "Neither tests shifted spawn positions or changed physics.")
    (artifacts / "multiseed_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    fig, axes = scope["plt"].subplots(1, 2, figsize=(10, 3.4), constrained_layout=True)
    for seed in TRAINING_SEEDS:
        name = "main" if seed == 42 else f"robustness_seed{seed}"
        history = pd.read_csv(artifacts / f"{name}_episodes.csv")
        axes[0].plot(history.episode, history.reward.rolling(100).mean(), label=str(seed), lw=1)
    axes[0].axhline(200, color="black", ls="--", lw=.8)
    axes[0].set(xlabel="Training episode", ylabel="Trailing 100-episode mean return")
    axes[0].legend(title="Training seed", fontsize=7)
    axes[1].boxplot([f.reward.to_numpy() for f in episodes], tick_labels=[str(s) for s in TRAINING_SEEDS],
                    showmeans=True)
    axes[1].axhline(200, color="black", ls="--", lw=.8)
    axes[1].set(xlabel="Training seed", ylabel="Return on 200 shared fresh reset seeds")
    fig.savefig(artifacts / "multiseed_performance.png", dpi=180)
    scope["plt"].close(fig)
    print(json.dumps({k: v for k, v in result.items() if k not in ("protocol", "per_training_seed")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-only", type=int, choices=TRAINING_SEEDS[1:],
                        help="Train one replication, without running evaluation")
    args = parser.parse_args()
    if args.train_only is not None:
        train_seed(args.train_only)
    else:
        main()
