"""Evaluate frozen policies on a new panel, without training or model selection.

Run with .venv/bin/python fresh_seed_evaluation.py. Inference uses CPU so the
experiment also verifies that the submitted checkpoint is portable from MPS.
Every episode creates its own Box2D world. Raw rows and the pre-test protocol
are retained under artifacts/optuna/evaluation/fresh_*.
"""
import hashlib
import json
from pathlib import Path
import time

import optuna_search as hpo
from complete_optuna_results import load_scope


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    root = Path("artifacts/optuna")
    out = root / "evaluation"
    selection = json.loads((root / "selection.json").read_text())
    training_seeds = [42, 7, 123, 2026, 31415]
    paired_seeds = list(range(60_000, 60_100))
    selected_seeds = list(range(60_000, 60_500))
    paths = {f"{variant}_{seed}": root / "confirmation" / candidate / f"seed_{seed}" / "run_best.pt"
             for variant, candidate in [("original", "original"), ("optimized", selection["optimized_candidate"])]
             for seed in training_seeds}
    protocol = dict(date="2026-12-06", training_seeds=training_seeds,
                    paired_reset_seeds=paired_seeds, selected_reset_seeds=selected_seeds,
                    selection_sha256=digest(root / "selection.json"),
                    study_sha256=digest(root / "study.sqlite3"),
                    checkpoint_sha256={k: digest(p) for k, p in paths.items()},
                    selected_checkpoint_sha256=digest(root / "selected/main_best.pt"),
                    epsilon=0.0, device="cpu", fresh_environment_per_episode=True,
                    purpose="Frozen-model generalization audit; no tuning, training or selection.",
                    unique_policy_seed_episodes=1400,
                    uncertainty="Episode bootstrap for one policy; paired training-run bootstrap for configurations.")
    protocol_path = out / "fresh_protocol.json"
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text()) == protocol, "Protocol changed"
    else:
        hpo.write_json(protocol_path, protocol)  # Written before observing outcomes.
    scope = load_scope()
    scope["DEVICE"] = scope["torch"].device("cpu")
    np, pd = scope["np"], scope["pd"]
    assert set(selected_seeds).isdisjoint(scope["TEST_SEEDS"] + scope["VALIDATION_SEEDS"] + [scope["VIDEO_SEED"]])
    assert set(selected_seeds).isdisjoint({s + i for s in training_seeds for i in range(16)})
    frames, summaries = [], []
    started = time.monotonic()
    for key, path in paths.items():
        variant, train_seed = key.split("_")
        train_seed = int(train_seed)
        submitted = variant == "optimized" and train_seed == selection["selected_training_seed"]
        seeds = selected_seeds if submitted else paired_seeds
        agent = scope["DQNAgent"].load(path)
        if submitted:
            assert digest(path) == protocol["selected_checkpoint_sha256"]
        rows = []
        for i, seed in enumerate(seeds, 1):
            rows.append(scope["evaluate"](agent, [seed]))
            if i % 50 == 0:
                print(f"{key}: {i}/{len(seeds)} episodes ({time.monotonic()-started:.1f}s)", flush=True)
        frame = pd.concat(rows, ignore_index=True)
        frame.insert(0, "training_seed", train_seed)
        frame.insert(0, "variant", variant)
        frame.to_csv(out / f"fresh_{key}_episodes.csv", index=False)
        if submitted:
            selected_frame = frame
        paired_frame = frame.loc[frame.seed.isin(paired_seeds)].copy()
        frames.append(paired_frame)
        summaries.append(dict(variant=variant, training_seed=train_seed, **hpo.summarize(paired_frame)))
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(out / "fresh_paired_episodes.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / "fresh_paired_summary.csv", index=False)
    paired = combined.pivot(index=["training_seed", "seed"], columns="variant", values="reward")
    differences = (paired.optimized - paired.original).groupby(level="training_seed").mean()
    rng = np.random.default_rng(8675309)
    draws = rng.choice(differences.to_numpy(), size=(20_000, 5), replace=True).mean(axis=1)
    rewards = selected_frame.reward.to_numpy()
    single_draws = rng.choice(rewards, size=(20_000, len(rewards)), replace=True).mean(axis=1)
    result = dict(protocol=protocol, selected=hpo.summarize(selected_frame),
                  selected_episode_bootstrap_ci95=np.quantile(single_draws, [.025, .975]).tolist(),
                  per_training_seed=summaries,
                  aggregate={v: hpo.summarize(g) for v, g in combined.groupby("variant")},
                  paired_mean_difference=float(differences.mean()),
                  paired_training_run_bootstrap_ci95=np.quantile(draws, [.025, .975]).tolist(),
                  per_training_seed_paired_difference=differences.to_dict(),
                  training_seed_mean_sd={v: float(pd.DataFrame(summaries).query("variant == @v").mean_reward.std(ddof=1))
                                         for v in ["original", "optimized"]},
                  elapsed_seconds=time.monotonic()-started)
    assert digest(root / "selection.json") == protocol["selection_sha256"]
    assert digest(root / "study.sqlite3") == protocol["study_sha256"]
    assert {k: digest(p) for k, p in paths.items()} == protocol["checkpoint_sha256"]
    assert len(combined) == 1000 and len(selected_frame) == 500
    hpo.write_json(out / "fresh_metrics.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
