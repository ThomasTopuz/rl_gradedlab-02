"""Audit the notebook and saved experiment without retraining.

Run: .venv/bin/python verify_results.py
Add --training-smoke to reproduce the first 50,000 main-run transitions.
"""

import argparse
import json
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "DQN_lands_on_the_moon updated.ipynb"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-smoke", action="store_true")
    args = parser.parse_args()
    notebook = json.loads(NOTEBOOK.read_text())
    scope = {}
    for cell_index in (1, 3):
        exec(compile("".join(notebook["cells"][cell_index]["source"]),
                     f"notebook cell {cell_index}", "exec"), scope)
    np, pd = scope["np"], scope["pd"]
    # This audit reproduces the historical manual experiment, whose saved
    # validation panel had five seeds. The new Optuna experiment uses twenty.
    scope["VALIDATION_SEEDS"] = list(range(10_000, 10_005))

    def normalized_config(values):
        return scope["asdict"](scope["Config"].from_dict(values))
    artifacts = ROOT / "artifacts"
    scope["ARTIFACTS"] = artifacts
    checks = []

    def close(actual, expected):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)

    with tempfile.TemporaryDirectory(prefix="lander-checks-") as directory:
        scope["ARTIFACTS"] = Path(directory)
        exec(compile("".join(notebook["cells"][5]["source"]),
                     "notebook implementation checks", "exec"), scope)
    scope["ARTIFACTS"] = artifacts
    checks.append("Interface, replay, optimizer, target isolation, numerical DQN/Double DQN targets and time limits")

    summary = json.loads((artifacts / "experiment_summary.json").read_text())
    metrics = json.loads((artifacts / "metrics.json").read_text())
    runs = {row["name"]: row for row in
            summary["pilots"] + summary["tuning"] + [summary["training"]]}
    for name, row in runs.items():
        config = json.loads((artifacts / f"{name}_config.json").read_text())
        history = pd.read_csv(artifacts / f"{name}_episodes.csv")
        validation = pd.read_csv(artifacts / f"{name}_validation.csv")
        losses = pd.read_csv(artifacts / f"{name}_losses.csv")
        assert len(history) == row["episodes"]
        assert config["total_steps"] == row["steps"]
        assert history.episode.tolist() == list(range(1, len(history) + 1))
        assert history.step.is_monotonic_increasing
        assert ((history.length > 0) & (history.length <= 1000)).all()
        assert history.length.sum() <= config["total_steps"]
        assert (history.step % config["n_envs"] == 0).all()
        expected_epsilon = config["epsilon_start"] + (
            np.minimum(1, (history.step - config["n_envs"]) / config["exploration_steps"])
            * (config["epsilon_end"] - config["epsilon_start"]))
        close(history.epsilon, expected_epsilon)
        assert np.isfinite(history.reward).all()
        assert np.isfinite(losses.loss).all() and (losses.loss >= 0).all()
        assert validation.step.tolist() == list(range(
            config["eval_interval"], config["total_steps"] + 1, config["eval_interval"]))
        assert validation.episodes.tolist() == [int((history.step <= step).sum())
                                               for step in validation.step]
        close(row["best_validation"], validation["mean"].max())
        for suffix in ("best", "final"):
            policy = scope["DQNAgent"].load(artifacts / f"{name}_{suffix}.pt")
            assert scope["asdict"](policy.config) == normalized_config(config)
            result = scope["evaluate"](policy, scope["VALIDATION_SEEDS"])
            expected = (validation.loc[validation["mean"].idxmax()]
                        if suffix == "best" else validation.iloc[-1])
            close(result.reward.mean(), expected["mean"])
            close(result.reward.std(ddof=1), expected["std"])
        print(f"Verified {name}: saved best and final validation scores reproduce.", flush=True)
    checks.append("All six runs: configs, episode logs, exploration schedules, losses, best/final checkpoint validation")

    for table in ("episodes", "validation", "losses"):
        main_table = pd.read_csv(artifacts / f"main_{table}.csv")
        trial = pd.read_csv(artifacts / f"tune_target1000_{table}.csv")
        pd.testing.assert_frame_equal(main_table.loc[main_table.step <= 400_000].reset_index(drop=True), trial)
    checks.append("Main run repeats the selected target trial through 400,000 transitions")

    assert summary["selected_lr"] == (
        5e-4 if max(summary["pilots"], key=lambda r: r["best_validation"])["name"]
        == "pilot_lr0005" else 1e-3)
    for parameter, key in (("exploration_steps", "selected_exploration_steps"),
                           ("target_interval", "selected_target_interval")):
        trials = [r for r in summary["tuning"] if r["parameter"] == parameter]
        assert summary[key] == max(trials, key=lambda r: r["best_validation"])["value"]

    policy = scope["DQNAgent"].load(artifacts / "main_best.pt")
    result = scope["evaluate"](policy, scope["TEST_SEEDS"])
    saved = pd.read_csv(artifacts / "evaluation_10_episodes.csv")
    pd.testing.assert_frame_equal(result, saved, check_exact=False, atol=1e-6, rtol=0)
    close(metrics["mean_reward"], saved.reward.mean())
    close(metrics["sample_std"], saved.reward.std(ddof=1))
    half = 2.2621571627409915 * saved.reward.std(ddof=1) / np.sqrt(10)
    close([metrics["ci95_low"], metrics["ci95_high"]],
          [saved.reward.mean() - half, saved.reward.mean() + half])
    for key, value in {
        "min_reward": saved.reward.min(), "max_reward": saved.reward.max(),
        "median_reward": saved.reward.median(),
        "fraction_ge_200": (saved.reward >= 200).mean(),
        "mean_episode_length": saved.length.mean(),
        "truncated_episodes": saved.truncated.sum(),
    }.items():
        close(metrics[key], value)
    history = pd.read_csv(artifacts / "main_episodes.csv")
    validation = pd.read_csv(artifacts / "main_validation.csv")
    rolling = history.reward.rolling(100, min_periods=100).mean()
    first = history.loc[rolling >= 200].iloc[0]
    assert metrics["first_training_100_mean_ge200_episode"] == int(first.episode)
    assert metrics["first_training_100_mean_ge200_step"] == int(first.step)
    close(metrics["final_training_100_mean"], rolling.iloc[-1])
    assert metrics["selected_checkpoint_step"] == int(validation.loc[validation["mean"].idxmax(), "step"])
    close(metrics["selected_checkpoint_validation_mean"], validation["mean"].max())
    checks.append("Ten held-out episodes reproduce; statistics, interval, threshold crossing and checkpoint selection agree")

    robustness_path = artifacts / "multiseed_metrics.json"
    if robustness_path.exists():
        import hashlib
        from multiseed_evaluation import summarize, evaluate_fresh, TRAINING_SEEDS, EVALUATION_SEEDS
        robust = json.loads(robustness_path.read_text())
        panel = pd.read_csv(artifacts / "multiseed_episodes.csv")
        assert robust["protocol"]["training_seeds"] == TRAINING_SEEDS
        assert robust["protocol"]["evaluation_seeds"] == EVALUATION_SEEDS
        assert len(panel) == len(TRAINING_SEEDS) * len(EVALUATION_SEEDS)
        assert not panel.duplicated(["training_seed", "seed"]).any()
        assert len({r["checkpoint_sha256"] for r in robust["per_training_seed"]}) == len(TRAINING_SEEDS)
        assert set(EVALUATION_SEEDS).isdisjoint(scope["VALIDATION_SEEDS"] + scope["TEST_SEEDS"])
        for row in robust["per_training_seed"]:
            seed = row["training_seed"]
            actual = panel.loc[panel.training_seed == seed].reset_index(drop=True)
            assert actual.seed.tolist() == EVALUATION_SEEDS
            for key, value in summarize(actual).items():
                close(row[key], value)
            path = artifacts / row["checkpoint"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row["checkpoint_sha256"]
            policy = scope["DQNAgent"].load(path)
            assert policy.config.seed == seed
            assert scope["asdict"](policy.config) == normalized_config({
                **robust["protocol"]["config"], "seed": seed})
            name = path.stem.removesuffix("_best")
            validation = pd.read_csv(artifacts / f"{name}_validation.csv")
            assert validation.step.tolist() == list(range(50_000, 1_000_001, 50_000))
            history = pd.read_csv(artifacts / f"{name}_episodes.csv")
            assert history.episode.tolist() == list(range(1, len(history) + 1))
            assert history.step.is_monotonic_increasing and history.step.max() <= 1_000_000
            assert ((history.length > 0) & (history.length <= 1000)).all()
            losses = pd.read_csv(artifacts / f"{name}_losses.csv")
            assert np.isfinite(losses.loss).all() and (losses.loss >= 0).all()
            if seed != 42:
                completion = json.loads((artifacts / f"{name}_completed.json").read_text())
                assert completion["steps"] == 1_000_000 and completion["episodes"] == len(history)
            best = validation.loc[validation["mean"].idxmax()]
            close(row["selected_step"], best.step)
            close(row["validation_mean"], best["mean"])
            close(scope["evaluate"](policy, scope["VALIDATION_SEEDS"]).reward.mean(), best["mean"])
            # Check early, middle and final reset seeds against the saved raw panel.
            seeds = [EVALUATION_SEEDS[i] for i in (0, 99, 199)]
            replayed = evaluate_fresh(policy, seeds, scope)
            expected = actual.loc[actual.seed.isin(seeds)].drop(columns="training_seed").reset_index(drop=True)
            pd.testing.assert_frame_equal(replayed, expected, check_exact=False, atol=1e-6, rtol=0)
        for key, value in summarize(panel).items():
            close(robust["aggregate"][key], value)
        means = np.array([row["mean_reward"] for row in robust["per_training_seed"]])
        close(robust["training_seed_mean_sd"], means.std(ddof=1))
        close(robust["fresh_replications_mean"], means[1:].mean())
        rng = np.random.default_rng(8675309)
        draws = rng.choice(means, size=(20_000, len(means)), replace=True).mean(axis=1)
        close(robust["cluster_bootstrap_mean_ci95"], np.quantile(draws, [.025, .975]))
        main_rewards = panel.loc[panel.training_seed == 42, "reward"].to_numpy()
        draws = rng.choice(main_rewards, size=(20_000, len(main_rewards)), replace=True).mean(axis=1)
        close(robust["main_episode_bootstrap_mean_ci95"], np.quantile(draws, [.025, .975]))
        checks.append("Five training seeds / 1,000 fresh episodes: raw statistics, checkpoint hashes, "
                      "validation selection, bootstrap intervals and 15 replayed test episodes agree")

    import imageio.v2 as imageio
    comparison = json.loads((artifacts / "video_comparison_metrics.json").read_text())
    for stage in ("beginning", "middle", "final"):
        row = comparison[stage]
        result = scope["evaluate"](
            scope["DQNAgent"].load(artifacts / row["checkpoint"]), [row["seed"]]).iloc[0]
        close(result.reward, row["reward"])
        assert int(result.length) == row["length"]
        assert bool(result.terminated) == row["terminated"]
        assert bool(result.truncated) == row["truncated"]
        with imageio.get_reader(artifacts / row["video"]) as reader:
            assert reader.count_frames() == row["length"] + 1
    checks.append("All three video returns, lengths, terminal flags and frame counts agree with saved policies")

    if args.training_smoke:
        with tempfile.TemporaryDirectory(prefix="lander-training-") as directory:
            scope["ARTIFACTS"] = Path(directory)
            config = scope["copy"].deepcopy(policy.config)
            historical_exploration_steps = config.exploration_steps
            config.total_steps = 50_000
            # Audit a prefix of the old absolute schedule, not a new 50k run.
            config.exploration_fraction = historical_exploration_steps / config.total_steps
            scope["train"](config, "audit")
            for table in ("episodes", "validation", "losses"):
                actual = pd.read_csv(Path(directory) / f"audit_{table}.csv")
                expected = pd.read_csv(artifacts / f"main_{table}.csv")
                pd.testing.assert_frame_equal(actual, expected.loc[expected.step <= 50_000].reset_index(drop=True),
                                              check_exact=False, atol=1e-6, rtol=0)
        checks.append("Fresh 50,000-transition training reproduces the saved main-run logs")

    result = {"passed": True, "checks": checks,
              "command": "python verify_results.py" + (" --training-smoke" if args.training_smoke else "")}
    (artifacts / "review_checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
