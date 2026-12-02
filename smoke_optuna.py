"""Small, real LunarLander integration test; never starts the 100-trial study.

Run: .venv/bin/python smoke_optuna.py
Only the smoke-check summary is retained; temporary SQLite/training files are
isolated from both historical results and the full optimization experiment.
"""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import optuna
import pandas as pd

import optuna_search as hpo


def run_smoke(scope=None):
    if scope is None:
        from multiseed_evaluation import load_implementation
        scope = load_implementation()
    torch = scope["torch"]
    checks = []
    old_artifacts = scope["ARTIFACTS"]
    with tempfile.TemporaryDirectory(prefix="lander-optuna-smoke-") as directory:
        root = Path(directory)
        scope["ARTIFACTS"] = root
        try:
            notebook = json.loads(Path("DQN_lands_on_the_moon updated.ipynb").read_text())
            exec(compile("".join(notebook["cells"][5]["source"]), "notebook checks", "exec"), scope)
            checks.append("Existing replay, optimizer, Bellman target and timeout checks")
            for layers, width in [(1, 64), (2, 128), (3, 256)]:
                config = scope["Config"](n_hidden_layers=layers, hidden_size=width,
                                         beta1=.85, beta2=.98, total_steps=16_000,
                                         exploration_fraction=.125)
                policy = scope["DQNAgent"](config)
                assert sum(isinstance(m, torch.nn.Linear) for m in policy.online) == layers + 1
                assert policy.optimizer.param_groups[0]["betas"] == (.85, .98)
                assert config.exploration_steps == 2_000
                path = root / f"architecture_{layers}.pt"
                policy.save(path)
                restored = scope["DQNAgent"].load(path)
                assert scope["asdict"](restored.config) == scope["asdict"](config)
                with torch.no_grad():
                    device = next(policy.online.parameters()).device
                    states = torch.ones(3, 8, device=device)
                    np.testing.assert_array_equal(policy.online(states).cpu().numpy(),
                                                  restored.online(states).cpu().numpy())
            # Old checkpoints do not have architecture, betas or fractional exploration.
            historical = scope["DQNAgent"].load(Path("artifacts/main_best.pt"))
            assert historical.config.n_hidden_layers == 2
            assert historical.config.exploration_steps == 100_000
            checks.append("1/2/3-layer checkpoint round trips, Adam betas, fractional schedule, legacy loading")

            settings = hpo.SearchSettings(n_trials=2, trial_steps=16_000, eval_interval=4_000,
                                         validation_seeds=(10_000, 10_001),
                                         study_name="smoke_only", root=str(root / "study"))
            baseline = hpo.original_parameters()
            fixed = optuna.trial.FixedTrial(baseline)
            assert hpo.suggest_parameters(fixed) == baseline
            assert len(fixed.distributions) == 12
            for name in ("learning_rate", "one_minus_beta2", "one_minus_gamma", "epsilon_end"):
                assert fixed.distributions[name].log
            assert not fixed.distributions["beta1"].log
            assert not fixed.distributions["exploration_fraction"].log
            study = hpo.run_search(scope, settings)
            assert len(study.trials) == 2 and all(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
            assert study.trials[0].params == baseline and study.trials[0].user_attrs["baseline"]
            for trial in study.trials:
                run_dir = Path(trial.user_attrs["run_dir"])
                validation = pd.read_csv(run_dir / "trial_validation.csv")
                np.testing.assert_allclose(trial.value, validation["mean"].tail(3).mean(), atol=1e-8)
                config = hpo.make_config(scope, trial.params, settings)
                result = json.loads((run_dir / "trial_result.json").read_text())
                eligible_steps = settings.trial_steps // config.n_envs - int(np.ceil(config.learning_starts / config.n_envs)) + 1
                assert result["gradient_updates"] == eligible_steps * config.n_envs // config.train_every
                assert result["target_syncs"] == settings.trial_steps // config.target_interval
                trained = scope["DQNAgent"].load(run_dir / "trial_final.pt")
                initial = scope["DQNAgent"](config)
                assert any(not torch.equal(a, b) for a, b in zip(trained.online.parameters(), initial.online.parameters()))
                for suffix, expected in (("best", validation["mean"].max()), ("final", validation.iloc[-1]["mean"])):
                    agent = scope["DQNAgent"].load(run_dir / f"trial_{suffix}.pt")
                    scores = scope["evaluate"](agent, settings.validation_seeds)
                    np.testing.assert_allclose(scores.reward.mean(), expected, atol=1e-6)
            before = [(t.number, t.value) for t in study.trials]
            resumed = hpo.run_search(scope, settings)
            assert before == [(t.number, t.value) for t in resumed.trials]
            try:
                hpo.run_search(scope, replace(settings, trial_steps=32_000))
            except ValueError as exc:
                assert "protocol changed" in str(exc)
            else:
                raise AssertionError("Incompatible study resume was accepted")
            checks.append("Two real Optuna trials: original first, 12 distributions, actual learning, transition schedules, last-three objective and SQLite resume")
            for name in ("optimization_history", "parallel_coordinates", "parameter_slices",
                         "parameter_importance", "duration_performance"):
                assert (Path(settings.root) / f"{name}.html").stat().st_size > 1_000
            checks.append("All five requested visualizations export as standalone HTML")

            config = hpo.make_config(scope, baseline, hpo.SearchSettings())
            config.exploration_fraction = .5
            history = [dict(mean=0)] * 3
            assert not hpo.pruning_ready(config, 300_000, history)
            assert hpo.pruning_ready(config, 350_000, history)
            assert not hpo.pruning_ready(config, 400_000, history)

            def stop(step, history):
                if len(history) == 3:
                    raise optuna.TrialPruned("Smoke test of pruning cleanup")

            try:
                scope["train"](hpo.make_config(scope, baseline, settings), "pruned",
                               output_dir=root, validation_seeds=settings.validation_seeds,
                               on_validation=stop)
            except optuna.TrialPruned:
                pass
            else:
                raise AssertionError("Pruning callback did not stop training")
            pruned = json.loads((root / "pruned_result.json").read_text())
            assert pruned["status"] == "pruned" and pruned["steps"] == 12_000
            assert (root / "pruned_best.pt").exists() and (root / "pruned_final.pt").exists()
            checks.append("Exploration-aware pruning guard and persistence of pruned trial logs/checkpoints")

            confirmation_seeds = (42, 7, 123, 2026, 31415)
            selection = hpo.confirm_configurations(scope, study, settings, top_k=1,
                                                   total_steps=16_000, training_seeds=confirmation_seeds)
            selected_before = (Path(settings.root) / "selection.json").read_bytes()
            comparison = hpo.compare_policies(scope, settings, selection, [70_000, 70_001], "smoke_test")
            assert len(comparison["per_training_seed"]) == 10
            assert selected_before == (Path(settings.root) / "selection.json").read_bytes()
            hpo.confirm_configurations(scope, study, settings, top_k=1,
                                       total_steps=16_000, training_seeds=confirmation_seeds)
            assert selected_before == (Path(settings.root) / "selection.json").read_bytes()
            checks.append("Multi-seed full-stage wiring, validation-only selection, paired fresh-environment test and cached confirmation")
            # Execute the actual downstream notebook cells against the tiny run.
            # Only seed lists and output paths change; no full experiment runs.
            integration = dict(scope)
            integration.update(hpo=hpo, SEARCH=settings, HPO_ROOT=Path(settings.root),
                               ARTIFACTS=Path(settings.root) / "selected", study=study,
                               selection=selection, N_TRIALS=2, TRIAL_STEPS=16_000,
                               FINAL_STEPS=16_000, CONFIRM_TOP_K=1,
                               FINAL_TRAINING_SEEDS=confirmation_seeds,
                               TEST_SEEDS=list(range(70_010, 70_020)),
                               ROBUSTNESS_SEEDS=[70_000, 70_001])
            for index in (9, 10, 12, 14, 16, 18, 20):
                source = "".join(notebook["cells"][index]["source"])
                if index == 18:
                    source = source.replace('Path("artifacts/optuna/selected/main_best.pt")',
                                            'ARTIFACTS / "main_best.pt"')
                exec(compile(source, f"notebook downstream cell {index}", "exec"), integration)
            assert (Path(settings.root) / "report.pdf").exists()
            for video in ("trained_agent.mp4", "training_beginning.mp4", "training_middle.mp4"):
                assert (Path(settings.root) / "selected" / video).stat().st_size > 1_000
            checks.append("Actual notebook evaluation, plots, robustness, three-page report, inference and all three videos")
            result = dict(passed=True, experiment="SMOKE ONLY, not the full optimization",
                          device=str(scope["DEVICE"]),
                          trials=2, trial_steps=16_000, validation_seeds=list(settings.validation_seeds),
                          confirmation_steps=16_000, confirmation_training_seeds=list(confirmation_seeds), checks=checks,
                          trial_objectives=[t.value for t in study.trials],
                          source_sha256=hashlib.sha256(Path(hpo.__file__).read_bytes()).hexdigest())
        finally:
            scope["ARTIFACTS"] = old_artifacts
    hpo.write_json(Path("artifacts") / "optuna_smoke_checks.json", result)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    run_smoke()
