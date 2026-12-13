"""Verify the existing Optuna study and finish its interrupted notebook workflow.

The study database is opened read-only. Existing complete confirmation runs are
reused. Only missing/interrupted full-budget runs are trained again.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import optuna

import optuna_search as hpo

ROOT = Path(__file__).resolve().parent
HPO_ROOT = ROOT / "artifacts/optuna"
NOTEBOOK = ROOT / "DQN_lands_on_the_moon updated.ipynb"


def load_scope():
    notebook = json.loads(NOTEBOOK.read_text())
    scope = {}
    for i in (1, 3):
        exec(compile("".join(notebook["cells"][i]["source"]), f"notebook cell {i}", "exec"), scope)
    return scope


def readonly_study():
    path = HPO_ROOT / "study.sqlite3"
    storage = optuna.storages.RDBStorage(
        url=f"sqlite:///file:{path}?mode=ro&uri=true", skip_table_creation=True)
    return optuna.load_study(study_name="double_dqn_tpe_v1", storage=storage)


def verify_search():
    import numpy as np
    import pandas as pd
    import torch
    scope = load_scope()
    study = readonly_study()
    settings = hpo.SearchSettings()
    protocol = json.loads((HPO_ROOT / "protocol.json").read_text())
    notebook = json.loads(NOTEBOOK.read_text())
    implementation = "\n".join("".join(notebook["cells"][i]["source"]) for i in (1, 3))
    assert protocol["implementation_sha256"] == hashlib.sha256(implementation.encode()).hexdigest()
    assert protocol["search_sha256"] == hashlib.sha256(Path(hpo.__file__).read_bytes()).hexdigest()
    rows = []
    counts = {}
    for trial in study.trials:
        counts[trial.state.name] = counts.get(trial.state.name, 0) + 1
        directory = HPO_ROOT / "trials" / f"trial_{trial.number:04d}"
        config = hpo.make_config(scope, trial.params, settings)
        assert json.loads((directory / "trial_config.json").read_text()) == scope["asdict"](config)
        assert json.loads((directory / "parameters.json").read_text()) == trial.params
        result = json.loads((directory / "trial_result.json").read_text())
        validation = pd.read_csv(directory / "trial_validation.csv")
        history = pd.read_csv(directory / "trial_episodes.csv")
        losses = pd.read_csv(directory / "trial_losses.csv")
        assert result["validation_seeds"] == list(settings.validation_seeds)
        assert history.episode.tolist() == list(range(1, len(history) + 1))
        assert history.step.is_monotonic_increasing
        assert ((history.length > 0) & (history.length <= 1000)).all()
        assert history.length.sum() <= result["steps"]
        assert np.isfinite(losses.loss).all() and (losses.loss >= 0).all()
        assert validation.step.tolist() == list(range(50_000, result["steps"] + 1, 50_000))
        np.testing.assert_allclose(result["best_validation"], validation["mean"].max(), atol=1e-6)
        if trial.state == optuna.trial.TrialState.COMPLETE:
            assert result["status"] == "complete" and result["steps"] == 400_000
            np.testing.assert_allclose(trial.value, validation["mean"].tail(3).mean(), atol=1e-6)
            np.testing.assert_allclose(trial.value, result["objective"], atol=1e-6)
        elif trial.state == optuna.trial.TrialState.PRUNED:
            assert result["status"] == "pruned"
            assert hpo.pruning_ready(config, result["steps"], validation.to_dict("records"))
            np.testing.assert_allclose(trial.value, validation["mean"].tail(3).mean(), atol=1e-6)
        else:
            assert trial.state == optuna.trial.TrialState.FAIL and result["status"] == "interrupted"
        checkpoint_hashes = {}
        for suffix in ("best", "final"):
            path = directory / f"trial_{suffix}.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            assert checkpoint["config"] == scope["asdict"](config)
            assert all(torch.isfinite(value).all() for value in checkpoint["online"].values())
            weight_shapes = [tuple(v.shape) for k, v in checkpoint["online"].items() if k.endswith("weight")]
            assert weight_shapes == ([(config.hidden_size, 8)]
                                     + [(config.hidden_size, config.hidden_size)] * (config.n_hidden_layers - 1)
                                     + [(4, config.hidden_size)])
            checkpoint_hashes[suffix] = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(dict(trial=trial.number, state=trial.state.name, steps=result["steps"],
                         objective=trial.value, baseline=trial.user_attrs.get("baseline", False),
                         **{f"{k}_checkpoint_sha256": v for k, v in checkpoint_hashes.items()}))
    summary = json.loads((HPO_ROOT / "search_summary.json").read_text())
    assert len(study.trials) == summary["attempted_trials"] == 100
    assert counts["COMPLETE"] == summary["completed_trials"] == 66
    assert summary["best_trial"] == study.best_trial.number == 92
    np.testing.assert_allclose(summary["best_objective"], study.best_value, atol=1e-6)
    baseline = next(t for t in study.trials if t.user_attrs.get("baseline") and t.state == optuna.trial.TrialState.COMPLETE)
    assert baseline.params == hpo.original_parameters()
    np.testing.assert_allclose(summary["baseline_objective"], baseline.value, atol=1e-6)
    saved_importance = json.loads((HPO_ROOT / "importance.json").read_text())["values"]
    importance = optuna.importance.get_param_importances(
        study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=42))
    for key, value in importance.items():
        np.testing.assert_allclose(saved_importance[key], value, atol=1e-8)
    finished = [t for t in study.trials if t.datetime_complete is not None]
    audit = dict(passed=True, database_mode="read-only",
                 database_sha256=hashlib.sha256((HPO_ROOT / "study.sqlite3").read_bytes()).hexdigest(),
                 counts=counts, trials_verified=len(rows), best_trial=study.best_trial.number,
                 best_objective=study.best_value, baseline_trial=baseline.number,
                 baseline_objective=baseline.value,
                 search_wall_seconds=(max(t.datetime_complete for t in finished)
                                      - min(t.datetime_start for t in finished)).total_seconds(),
                 checks=["All 100 trial parameter/config mappings and 12-dimensional search",
                         "All episode/loss/validation logs and complete/pruned/failed statuses",
                         "Last-three objective reproduced from saved validation for all scored trials",
                         "Conservative pruning thresholds and original baseline comparison",
                         "All 200 best/final checkpoint architectures, finite weights and hashes",
                         "Seeded fANOVA importance reproduced"], trials=rows)
    hpo.write_json(HPO_ROOT / "verification_search.json", audit)
    print(json.dumps({k: v for k, v in audit.items() if k != "trials"}, indent=2), flush=True)
    return audit


def train_worker(seed):
    scope = load_scope()
    if not scope["torch"].backends.mps.is_available():
        raise RuntimeError("Finish the MPS training runs in an environment with Metal access")
    protocol = json.loads((HPO_ROOT / "confirmation_protocol.json").read_text())
    directory = HPO_ROOT / "confirmation/trial_0089" / f"seed_{seed}"
    config = hpo.make_config(scope, protocol["candidates"]["trial_0089"],
                             hpo.SearchSettings(), seed=seed, total_steps=protocol["total_steps"])
    result_path = directory / "run_result.json"
    if result_path.exists():
        previous = json.loads(result_path.read_text())
        if previous["status"] == "complete":
            assert previous["steps"] == protocol["total_steps"]
            print(f"Reusing complete run: {directory}", flush=True)
            return
        archive = HPO_ROOT / "interrupted" / f"trial_0089_seed{seed}_{previous['steps']}"
        if not archive.exists():
            archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(directory, archive)
    result = scope["train"](config, "run", output_dir=directory, save_stages=True,
                            validation_seeds=protocol["validation_seeds"])
    print(json.dumps(result, indent=2), flush=True)


def finish_training():
    database = HPO_ROOT / "study.sqlite3"
    digest = hashlib.sha256(database.read_bytes()).hexdigest()
    processes = []
    try:
        for seed in (123, 2026, 31415):
            log_path = HPO_ROOT / f"completion_seed{seed}.log"
            with log_path.open("a") as log:
                processes.append(subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), "--train-worker", str(seed)],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}))
        for process in processes:
            if process.wait() != 0:
                raise RuntimeError("A confirmation worker failed; inspect completion_seed*.log")
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                process.wait()
    assert hashlib.sha256(database.read_bytes()).hexdigest() == digest, "Database changed unexpectedly"
    print("All missing confirmation runs complete; database SHA-256 unchanged.", flush=True)


def add_interpretation(notebook, selection):
    summary = json.loads((HPO_ROOT / "search_summary.json").read_text())
    importance = json.loads((HPO_ROOT / "importance.json").read_text())["values"]
    cfg = summary["best_config"]
    rows = selection["ranking"]
    text = f"""## Completed results: evidence and hypotheses

The read-only database audit found **100 attempts: 66 complete, 32 pruned and 2 interrupted/failed**. Trial **{summary['best_trial']}** has the highest 400,000-transition objective, **{summary['best_objective']:.2f}**, versus **{summary['baseline_objective']:.2f}** for the completed original-default comparison (trial {summary['baseline_trial']}). These objectives were recomputed from each CSV's final three validation checkpoints. All 200 best/final checkpoint files and the seeded fANOVA importance estimates were checked. No search trials were rerun, added or deleted.

The apparent failure after search was a **KeyboardInterrupt during full-budget confirmation**, not an unfinished Optuna search. Seventeen runs were complete. We retained them, archived the interrupted seed-123 files, and completed the three missing million-transition runs on MPS. The interrupted run restarted from scratch because the checkpoints do not include replay/optimizer state. Full-budget selection remains based only on validation:

| Configuration | Mean last-three validation score | Between-run SD | Training seeds |
|---|---:|---:|---:|
"""
    for row in rows:
        text += f"| {row['candidate']} | {row['mean']:.2f} | {row['std']:.2f} | {int(row['count'])} |\n"
    text += f"""
The final configuration is **{selection['winner']}**, with representative training seed **{selection['selected_training_seed']}**, selected by validation. The best confirmed non-baseline candidate is **{selection['optimized_candidate']}**. Every test comparison uses this frozen choice; test scores never decide which candidate wins.

### Why might TPE have found trial {summary['best_trial']}'s parameters?
These are **plausible mechanisms, not experimentally isolated causes**. TPE samples configurations associated with higher validation objectives. It does not prove that each individual value is optimal.

| Parameter found by search | Plausible interpretation |
|---|---|
| Two hidden layers, width {cfg['hidden_size']} | A wider network may represent more state/action interactions; retaining two layers suggests extra depth was not required in the best observed short run. |
| Learning rate {cfg['learning_rate']:.6f} | Roughly {cfg['learning_rate']/.0005:.2f} times the original rate may learn faster within 400k transitions, with a risk of instability. |
| Adam beta1 {cfg['beta1']:.6f} | Greater first-moment smoothing may temper noisy updates from the higher rate and smaller batch. |
| Adam beta2 {cfg['beta2']:.6f} | The nominal second-moment averaging scale, 1/(1-beta2), is about {1/(1-cfg['beta2']):.0f} updates versus 1,000 by default, which may adapt faster to changing targets. |
| Gamma {cfg['gamma']:.6f} | The nominal discount horizon grows from 100 to about {1/(1-cfg['gamma']):.0f} steps, potentially valuing delayed landing rewards more. This is not an actual fixed planning horizon. |
| Target interval {cfg['target_interval']:,} transitions | The original 2k interval was retained; it may balance fixed targets against target staleness. A high importance does not imply that its selected value changed. |
| Replay capacity {cfg['buffer_size']:,} | The smaller buffer retains more recent experience, which may help when the behavior policy changes; it may also reduce diversity. |
| Batch size {cfg['batch_size']} | Smaller batches may allow useful update noise but less precise gradients. This tradeoff was not separately tested. |
| Train every {cfg['train_every']} transitions | The original data-reuse rate was retained. Four updates per 16-transition vector step still apply after warmup. |
| Exploration fraction {cfg['exploration_fraction']:.4f} | About 169,040 exploration-decay transitions at 400k, or 422,602 at one million, may improve initial coverage. The same fraction changes the absolute schedule when the budget changes. |
| Final epsilon {cfg['epsilon_end']:.5f} | About 1.34% random actions during late training may disturb a learned landing policy less than the original 5%, after the longer exploration phase. Validation/test remain greedy. |

The strongest descriptive fANOVA importances are **target interval {importance['target_interval']:.1%}**, **beta1 {importance['beta1']:.1%}**, and **width {importance['hidden_size']:.1%}**. Learning rate contributes **{importance['learning_rate']:.1%}**, so the observed gain should not simply be attributed to the larger rate. Adaptive TPE sampling, interactions and the exclusion of pruned trials limit causal interpretation of these importances.

### What the longer runs teach us
The original's final three short-budget validation means were -14.76, 61.59 and 173.13; trial 92's were 258.94, 265.66 and 284.14. Thus the search strongly rewarded reaching good performance by 400k. But the original's full-budget five-seed objective is 267.90, compared with 265.12 for trial 92. This shows why short-budget rankings must be confirmed rather than treated as proof of the best eventual policy. Candidate 55 also has a weak full-budget seed (2026), which the five-seed mean retains rather than discarding.

The report and saved 10/200-seed comparisons quantify policy generalization and lower-tail failures. Five training seeds still limit uncertainty estimates; seed 42 was also used during development. The 200-seed panel was used in the historical manual experiment, so it is a common comparison panel rather than a newly untouched benchmark. Claims are restricted to default terrain/initial-force variation, without shifted spawns, wind or changed physics. Further tuning based on these test scores would need a new held-out panel.
"""
    cell = dict(cell_type="markdown", id="completed-optuna-interpretation", metadata={},
                source=text.splitlines(keepends=True))
    notebook["cells"] = [c for c in notebook["cells"] if c.get("id") != cell["id"]] + [cell]


def verify_completed(scope, selection, database_sha, selection_sha=None):
    import numpy as np
    import pandas as pd
    import imageio.v2 as imageio
    protocol = json.loads((HPO_ROOT / "confirmation_protocol.json").read_text())
    checks = []
    for row in selection["runs"]:
        directory = Path(row["run_dir"])
        result = json.loads((directory / "run_result.json").read_text())
        config = json.loads((directory / "run_config.json").read_text())
        expected = hpo.make_config(scope, protocol["candidates"][row["candidate"]],
                                    hpo.SearchSettings(), seed=row["training_seed"], total_steps=1_000_000)
        assert config == scope["asdict"](expected)
        assert result["status"] == "complete" and result["steps"] == 1_000_000
        assert result["validation_seeds"] == protocol["validation_seeds"]
        validation = pd.read_csv(directory / "run_validation.csv")
        assert validation.step.tolist() == list(range(50_000, 1_000_001, 50_000))
        np.testing.assert_allclose(row["objective"], validation["mean"].tail(3).mean(), atol=1e-6)
        np.testing.assert_allclose(row["best_validation"], validation["mean"].max(), atol=1e-6)
        assert all((directory / f"run_{stage}.pt").exists() for stage in ("initial", "midpoint", "best", "final"))
    assert len(selection["runs"]) == 20
    ranking = pd.DataFrame(selection["runs"]).groupby("candidate").objective.mean()
    assert selection["winner"] == ranking.idxmax()
    for row in selection["ranking"]:
        np.testing.assert_allclose(row["mean"], ranking.loc[row["candidate"]], atol=1e-6)
    checks.append("All 20 million-transition confirmation runs and validation-only ranking")

    representatives = {}
    for candidate in {selection["winner"], "original", selection["optimized_candidate"]}:
        rows = [r for r in selection["runs"] if r["candidate"] == candidate]
        row = sorted(rows, key=lambda r: (-r["best_validation"], r["training_seed"]))[0]
        path = Path(row["run_dir"]) / "run_best.pt"
        policy = scope["DQNAgent"].load(path)
        actual = scope["evaluate"](policy, protocol["validation_seeds"])
        np.testing.assert_allclose(actual.reward.mean(), row["best_validation"], atol=1e-6)
        representatives[candidate] = row["training_seed"]
    assert representatives[selection["winner"]] == selection["selected_training_seed"]
    checks.append("MPS replay of representative best-checkpoint validation and training-seed choice")

    for label, seeds in (("required_10", list(range(20_000, 20_010))),
                         ("robustness_200", list(range(50_000, 50_200)))):
        directory = HPO_ROOT / "evaluation"
        frame = pd.read_csv(directory / f"{label}_episodes.csv")
        metrics = json.loads((directory / f"{label}_metrics.json").read_text())
        assert len(frame) == 10 * len(seeds)
        assert not frame.duplicated(["variant", "training_seed", "seed"]).any()
        for (variant, seed), group in frame.groupby(["variant", "training_seed"]):
            assert group.seed.tolist() == seeds
            expected = next(r for r in metrics["per_training_seed"]
                            if r["variant"] == variant and r["training_seed"] == seed)
            for key, value in hpo.summarize(group).items():
                np.testing.assert_allclose(value, expected[key], atol=1e-6)
        for variant, group in frame.groupby("variant"):
            for key, value in hpo.summarize(group).items():
                np.testing.assert_allclose(value, metrics["aggregate"][variant][key], atol=1e-6)
        paired = frame.pivot(index=["training_seed", "seed"], columns="variant", values="reward")
        np.testing.assert_allclose((paired.optimized-paired.original).mean(), metrics["paired_mean_difference"], atol=1e-6)
    checks.append("All 2,100 paired held-out episode rows and summary statistics")

    robust = pd.read_csv(HPO_ROOT / "evaluation/robustness_200_episodes.csv")
    selected_variant = "original" if selection["winner"] == "original" else "optimized"
    selected = robust.loc[(robust.variant == selected_variant)
                          & (robust.training_seed == selection["selected_training_seed"])].copy()
    selected.to_csv(HPO_ROOT / "selected/main_evaluation_200.csv", index=False)
    summary = hpo.summarize(selected)
    rng = np.random.default_rng(8675309)
    draws = rng.choice(selected.reward.to_numpy(), size=(20_000, len(selected)), replace=True).mean(axis=1)
    summary["episode_bootstrap_mean_ci95"] = np.quantile(draws, [.025, .975]).tolist()
    hpo.write_json(HPO_ROOT / "selected/metrics_200.json", summary)

    comparison = json.loads((HPO_ROOT / "selected/video_comparison_metrics.json").read_text())
    for stage in ("beginning", "middle", "final"):
        row = comparison[stage]
        policy = scope["DQNAgent"].load(HPO_ROOT / "selected" / row["checkpoint"])
        actual = scope["evaluate"](policy, [row["seed"]]).iloc[0]
        np.testing.assert_allclose(actual.reward, row["reward"], atol=1e-6)
        assert actual.length == row["length"]
        with imageio.get_reader(HPO_ROOT / "selected" / row["video"]) as reader:
            assert reader.count_frames() == row["length"] + 1
    checks.append("Three video rewards, episode lengths and frame counts replay on MPS")
    assert hashlib.sha256((HPO_ROOT / "study.sqlite3").read_bytes()).hexdigest() == database_sha
    if selection_sha is None:
        frozen_path = HPO_ROOT / "selection_frozen_before_tests.json"
        if frozen_path.exists():
            selection_sha = json.loads(frozen_path.read_text())["sha256"]
    if selection_sha is not None:
        assert hashlib.sha256((HPO_ROOT / "selection.json").read_bytes()).hexdigest() == selection_sha
    result = dict(passed=True, device=str(scope["DEVICE"]), database_preserved=True,
                  database_sha256=database_sha, checks=checks,
                  selection_sha256_before_tests=selection_sha,
                  selected_configuration=selection["winner"], selected_training_seed=selection["selected_training_seed"],
                  selected_policy_200=summary)
    hpo.write_json(HPO_ROOT / "verification_completed.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def finish_notebook(resume_after_evaluation=False):
    os.environ.setdefault("IPYTHONDIR", "/tmp/lander-finish-ipython")
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    InteractiveShell.instance()
    notebook = json.loads(NOTEBOOK.read_text())
    scope = {}
    digest = json.loads((HPO_ROOT / "verification_search.json").read_text())["database_sha256"]
    selection_sha = None
    def save():
        NOTEBOOK.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
    indices = (1, 3, 16, 18, 20) if resume_after_evaluation else (1, 3, 7, 9, 10, 12, 14, 16, 18, 20)
    for index in indices:
        if resume_after_evaluation and index == 16:
            scope.update(hpo=hpo, HPO_ROOT=Path("artifacts/optuna"),
                         ARTIFACTS=Path("artifacts/optuna/selected"), SEARCH=hpo.SearchSettings(),
                         TRIAL_STEPS=400_000, FINAL_STEPS=1_000_000, CONFIRM_TOP_K=3,
                         FINAL_TRAINING_SEEDS=(42, 7, 123, 2026, 31415))
            scope["selection"] = json.loads((HPO_ROOT / "selection.json").read_text())
            scope["metrics"] = json.loads((HPO_ROOT / "selected/metrics.json").read_text())
            scope["agent"] = scope["DQNAgent"].load(HPO_ROOT / "selected/main_best.pt")
        print(f"Executing notebook cell {index}", flush=True)
        source = "".join(notebook["cells"][index]["source"])
        try:
            with capture_output() as captured:
                exec(compile(source, f"notebook cell {index}", "exec"), scope)
        except BaseException:
            save()
            raise
        outputs = []
        for name, text in (("stdout", captured.stdout), ("stderr", captured.stderr)):
            if text:
                outputs.append(dict(output_type="stream", name=name, text=text.splitlines(keepends=True)))
        for output in captured.outputs:
            outputs.append(dict(output_type="display_data", data=output.data, metadata=output.metadata))
        notebook["cells"][index]["outputs"] = outputs
        notebook["cells"][index]["execution_count"] = 100 + index
        save()
        print(f"Cell {index} complete. {captured.stdout[-700:]}", flush=True)
        if index == 7:
            selection_sha = hashlib.sha256((HPO_ROOT / "selection.json").read_bytes()).hexdigest()
        if index == 3:
            evaluate = scope["evaluate"]
            count = [0]
            def progress_evaluate(agent, seeds):
                result = evaluate(agent, seeds)
                count[0] += len(seeds)
                if count[0] % 100 == 0:
                    with (HPO_ROOT / "completion_progress.log").open("a") as handle:
                        handle.write(f"{count[0]} evaluation episodes completed\n")
                    print(f"Evaluation progress: {count[0]} episodes", flush=True)
                return result
            scope["evaluate"] = progress_evaluate
    result = verify_completed(scope, scope["selection"], digest, selection_sha)
    add_interpretation(notebook, scope["selection"])
    intro = "".join(notebook["cells"][0]["source"])
    paragraph_start = intro.find("**Execution status:**")
    if paragraph_start >= 0:
        intro = intro[:paragraph_start] + (
            "**Execution status (2 December 2026):** all 100 Optuna attempts and all 20 full-budget confirmation runs "
            "are complete. The required evaluation, 200-seed paired robustness study, videos and three-page reports "
            "have been executed. The database is loaded read-only by default and its SHA-256 was verified unchanged. "
            "See `artifacts/optuna/verification_search.json` and `verification_completed.json`. "
            "The previous manual report is archived in `artifacts/historical_manual_report.pdf`.\n")
    intro = intro.replace(
        "Run the cells in order from this project directory. The optimization cell first runs an isolated smoke test, then starts/resumes 100 trials of 400,000 transitions. It confirms promising configurations at one million transitions across five training seeds before any held-out testing. These settings are editable at the top of that cell; a full run is substantially more expensive than the old manual search.",
        "The study and full-budget confirmation are complete. Running this notebook now loads the SQLite study read-only, reuses completed training, and regenerates evaluation, figures, videos and reports. The controls RUN_NEW_TRIALS and SMOKE_BEFORE_SEARCH are disabled by default. Keep optuna_search.py, smoke_optuna.py and optuna_logging.py beside the notebook.")
    notebook["cells"][0]["source"] = intro.splitlines(keepends=True)
    save()
    print("Completed notebook, reports and verification saved.", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-worker", type=int, choices=(123, 2026, 31415))
    parser.add_argument("--verify-search", action="store_true")
    parser.add_argument("--finish-notebook", action="store_true")
    parser.add_argument("--wait-and-finish", action="store_true")
    parser.add_argument("--resume-after-evaluation", action="store_true")
    args = parser.parse_args()
    if args.wait_and_finish:
        while True:
            statuses = []
            for seed in (123, 2026, 31415):
                path = HPO_ROOT / "confirmation/trial_0089" / f"seed_{seed}/run_result.json"
                try:
                    statuses.append(json.loads(path.read_text()).get("status") == "complete")
                except (FileNotFoundError, json.JSONDecodeError):
                    statuses.append(False)
            if all(statuses):
                break
            time.sleep(10)
        finish_notebook()
    elif args.resume_after_evaluation:
        finish_notebook(resume_after_evaluation=True)
    elif args.finish_notebook:
        finish_notebook()
    elif args.verify_search:
        verify_search()
    elif args.train_worker is not None:
        train_worker(args.train_worker)
    else:
        finish_training()
