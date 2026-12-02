"""Optuna search and validation-only confirmation for the Lunar Lander notebook.

The notebook supplies its existing Config, agent, train and evaluate functions.
Run `python smoke_optuna.py` for the isolated integration smoke test.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import pickle
import shutil

import numpy as np
import optuna
from optuna.trial import TrialState
import pandas as pd


@dataclass(frozen=True)
class SearchSettings:
    n_trials: int = 100                 # total attempts, including resumed trials
    trial_steps: int = 400_000
    n_envs: int = 16
    training_seed: int = 42
    validation_seeds: tuple = tuple(range(10_000, 10_020))
    eval_interval: int = 50_000
    sampler_seed: int = 42
    study_name: str = "double_dqn_tpe_v1"
    root: str = "artifacts/optuna"

    def __post_init__(self):
        if min(self.n_trials, self.trial_steps, self.n_envs, self.eval_interval) < 1:
            raise ValueError("Trial count, budgets and environment count must be positive")
        if self.trial_steps % self.n_envs:
            raise ValueError("Positive trial count and budget divisible by n_envs required")
        if self.eval_interval % self.n_envs or self.trial_steps % self.eval_interval:
            raise ValueError("Evaluation thresholds must align with vector steps and divide the budget")
        if self.trial_steps < 3 * self.eval_interval or not self.validation_seeds:
            raise ValueError("At least three validation checkpoints and one validation seed required")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def original_parameters():
    # Complement parameters implement logarithmic sampling of 1-beta2 / 1-gamma.
    return dict(n_hidden_layers=2, hidden_size=128, learning_rate=5e-4,
                beta1=0.9, one_minus_beta2=0.001, one_minus_gamma=0.01,
                target_interval=2_000, buffer_size=100_000, batch_size=128,
                train_every=4, exploration_fraction=0.25, epsilon_end=0.05)


def suggest_parameters(trial):
    return dict(
        n_hidden_layers=trial.suggest_int("n_hidden_layers", 1, 3),
        hidden_size=trial.suggest_categorical("hidden_size", [64, 128, 256]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 2e-3, log=True),
        beta1=trial.suggest_float("beta1", 0.8, 0.98),
        one_minus_beta2=trial.suggest_float("one_minus_beta2", 1e-4, 0.05, log=True),
        one_minus_gamma=trial.suggest_float("one_minus_gamma", 0.001, 0.05, log=True),
        target_interval=trial.suggest_categorical("target_interval", [1_000, 2_000, 5_000, 10_000]),
        buffer_size=trial.suggest_categorical("buffer_size", [50_000, 100_000, 250_000]),
        batch_size=trial.suggest_categorical("batch_size", [64, 128, 256]),
        train_every=trial.suggest_categorical("train_every", [2, 4, 8, 16]),
        exploration_fraction=trial.suggest_float("exploration_fraction", 0.05, 0.5),
        epsilon_end=trial.suggest_float("epsilon_end", 0.01, 0.15, log=True))


def make_config(scope, params, settings, *, seed=None, total_steps=None):
    values = dict(params)
    values["beta2"] = 1 - values.pop("one_minus_beta2")
    values["gamma"] = 1 - values.pop("one_minus_gamma")
    return scope["Config"](**values, total_steps=settings.trial_steps if total_steps is None else total_steps,
                           seed=settings.training_seed if seed is None else seed,
                           n_envs=settings.n_envs, eval_interval=settings.eval_interval)


def pruning_ready(config, step, history):
    # All three rolling-window evaluations must follow exploration decay.
    return (len(history) >= 3 and step < config.total_steps
            and step >= max(config.total_steps // 2,
                            config.exploration_steps + config.n_envs + 2 * config.eval_interval))


def make_objective(scope, settings):
    def objective(trial):
        params = suggest_parameters(trial)
        config = make_config(scope, params, settings)
        directory = Path(settings.root) / "trials" / f"trial_{trial.number:04d}"
        trial.set_user_attr("config", asdict(config))
        trial.set_user_attr("run_dir", str(directory))
        write_json(directory / "parameters.json", params)

        def report(step, history):
            if len(history) < 3:
                return
            score = float(np.mean([row["mean"] for row in history[-3:]]))
            trial.report(score, step=step)
            if (not trial.user_attrs.get("baseline", False)
                    and pruning_ready(config, step, history) and trial.should_prune()):
                raise optuna.TrialPruned(f"Conservative median pruning at {step:,} transitions")

        result = scope["train"](config, "trial", output_dir=directory,
                                validation_seeds=settings.validation_seeds, on_validation=report)
        trial.set_user_attr("elapsed_seconds", result["elapsed_seconds"])
        trial.set_user_attr("best_validation", result["best_validation"])
        if result["objective"] is None or not np.isfinite(result["objective"]):
            raise ValueError("A completed trial needs three finite validation checkpoints")
        return result["objective"]
    return objective


def search_protocol(scope, settings):
    # Refuse to mix incompatible budgets, implementation versions or seed panels.
    notebook = Path("DQN_lands_on_the_moon updated.ipynb")
    cells = json.loads(notebook.read_text())["cells"]
    source = "\n".join("".join(cells[i]["source"]) for i in (1, 3))
    protocol = asdict(settings)
    protocol.pop("n_trials")  # raising the target trial count is a supported resume
    protocol.update(default_config=asdict(scope["Config"]()), original_parameters=original_parameters(),
                    implementation_sha256=hashlib.sha256(source.encode()).hexdigest(),
                    search_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    optuna_version=optuna.__version__, torch_version=scope["torch"].__version__,
                    gymnasium_version=scope["gym"].__version__, numpy_version=np.__version__,
                    objective="Mean of the final three greedy validation checkpoint means",
                    pruning="Median: 10 startup trials, 5 observations/step; after exploration + two intervals",
                    sequential=True)
    return json.loads(json.dumps(protocol))  # normalize tuples for SQLite JSON


def run_search(scope, settings):
    reserved = set(scope["TEST_SEEDS"]) | set(range(50_000, 50_200)) | {scope["VIDEO_SEED"]}
    training = set(range(settings.training_seed, settings.training_seed + settings.n_envs))
    if (set(settings.validation_seeds) & reserved
            or training & (reserved | set(settings.validation_seeds))):
        raise ValueError("Training, validation, test and video seeds must be separate")
    root = Path(settings.root)
    root.mkdir(parents=True, exist_ok=True)
    protocol = search_protocol(scope, settings)
    sampler_path = root / "sampler.pkl"
    sampler = optuna.samplers.TPESampler(seed=settings.sampler_seed)
    if sampler_path.exists():
        # Only this workflow's local sampler state is loaded, after each trial.
        with sampler_path.open("rb") as handle:
            sampler = pickle.load(handle)
    storage = optuna.storages.RDBStorage(
        url=f"sqlite:///{(root / 'study.sqlite3').resolve()}",
        engine_kwargs={"connect_args": {"timeout": 60}},
        heartbeat_interval=60, grace_period=180)
    study = optuna.create_study(study_name=settings.study_name, storage=storage,
                                direction="maximize", load_if_exists=True, sampler=sampler,
                                pruner=optuna.pruners.MedianPruner(
                                    n_startup_trials=10, n_warmup_steps=settings.trial_steps // 2,
                                    interval_steps=settings.eval_interval, n_min_trials=5))
    saved = study.user_attrs.get("protocol")
    if saved is None and study.trials:
        raise ValueError("Existing trials have no matching protocol; use a new study root/name")
    if saved is not None and saved != protocol:
        raise ValueError("Study protocol changed; use a new study root/name instead of mixing experiments")
    study.set_user_attr("protocol", protocol)
    write_json(root / "protocol.json", protocol)
    optuna.storages.fail_stale_trials(study)
    if any(t.state == TrialState.RUNNING for t in study.trials):
        raise RuntimeError("A trial is still running. Use one search process; after a hard interruption, "
                           "allow the 180-second heartbeat grace period before resuming.")
    baseline_pending_or_complete = any(
        t.user_attrs.get("baseline") and t.state in (TrialState.COMPLETE, TrialState.WAITING)
        for t in study.trials)
    if not baseline_pending_or_complete:
        study.enqueue_trial(original_parameters(), user_attrs={"baseline": True})
    finished = sum(t.state.is_finished() for t in study.trials)

    def save_sampler(study, trial):
        temporary = sampler_path.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            pickle.dump(study.sampler, handle)
        temporary.replace(sampler_path)

    try:
        study.optimize(make_objective(scope, settings), n_trials=max(0, settings.n_trials - finished),
                       n_jobs=1, callbacks=[save_sampler], gc_after_trial=True)
    finally:
        export_search(scope, study, settings)
    return study


def export_search(scope, study, settings):
    import plotly.graph_objects as go
    from optuna import visualization as vis
    root = Path(settings.root)
    study.trials_dataframe().to_csv(root / "trials.csv", index=False)
    completed = [t for t in study.trials if t.state == TrialState.COMPLETE]
    if not completed:
        write_json(root / "search_summary.json", {"completed_trials": 0, "status": "No completed trials"})
        return
    best = study.best_trial
    baseline = next((t for t in completed if t.user_attrs.get("baseline")), None)
    summary = dict(completed_trials=len(completed), attempted_trials=sum(t.state.is_finished() for t in study.trials),
                   best_trial=best.number, best_objective=best.value,
                   best_parameters=best.params, best_config=asdict(make_config(scope, best.params, settings)),
                   baseline_trial=None if baseline is None else baseline.number,
                   baseline_objective=None if baseline is None else baseline.value,
                   improvement_over_original=None if baseline is None else best.value - baseline.value)
    write_json(root / "search_summary.json", summary)
    write_json(root / "best_config.json", summary["best_config"])
    plots = {"optimization_history": vis.plot_optimization_history(study),
             "parallel_coordinates": vis.plot_parallel_coordinate(study),
             "parameter_slices": vis.plot_slice(study)}
    importance = dict(status="Requires at least two completed trials with different objective values")
    if len(completed) >= 2 and len({t.value for t in completed}) > 1:
        evaluator = optuna.importance.FanovaImportanceEvaluator(seed=settings.sampler_seed)
        values = optuna.importance.get_param_importances(study, evaluator=evaluator)
        importance = dict(status="Estimated from completed trial objectives", values=values,
                          note="one_minus_beta2 and one_minus_gamma are logarithmic complement coordinates")
        plots["parameter_importance"] = vis.plot_param_importances(study, evaluator=evaluator)
    write_json(root / "importance.json", importance)
    duration_rows = [dict(trial=t.number, seconds=(t.datetime_complete-t.datetime_start).total_seconds(),
                          objective=t.value, state=t.state.name)
                     for t in study.trials if t.datetime_complete and t.datetime_start]
    pd.DataFrame(duration_rows).to_csv(root / "duration_performance.csv", index=False)
    plots["duration_performance"] = go.Figure()
    for state in ("COMPLETE", "PRUNED"):
        points = [r for r in duration_rows if r["state"] == state and r["objective"] is not None]
        plots["duration_performance"].add_trace(go.Scatter(
            x=[r["seconds"] for r in points], y=[r["objective"] for r in points],
            mode="markers", text=[str(r["trial"]) for r in points],
            name=state if state == "COMPLETE" else "PRUNED (intermediate score)"))
    plots["duration_performance"].update_layout(xaxis_title="Trial duration (seconds)",
                                               yaxis_title="Last-three validation mean (pruned: intermediate)")
    for name, figure in plots.items():
        # Standalone HTML includes Plotly, so figures work offline.
        figure.write_html(root / f"{name}.html", include_plotlyjs=True)
    print(json.dumps(summary, indent=2))


def confirm_configurations(scope, study, settings, *, top_k=3,
                           total_steps=1_000_000, training_seeds=(42, 7, 123, 2026, 31415)):
    """Retrain top unique candidates plus original; select without any test returns."""
    if top_k < 1 or len(training_seeds) < 2 or len(set(training_seeds)) != len(training_seeds):
        raise ValueError("Use at least one candidate and at least two unique training seeds")
    if total_steps % settings.eval_interval or total_steps % (2 * settings.n_envs):
        raise ValueError("Confirmation budget must align with validation and midpoint vector steps")
    training_env_seeds = {s + offset for s in training_seeds for offset in range(settings.n_envs)}
    reserved = set(settings.validation_seeds) | set(scope["TEST_SEEDS"]) | set(range(50_000, 50_200)) | {scope["VIDEO_SEED"]}
    if training_env_seeds & reserved:
        raise ValueError("Training environment seeds overlap a validation/test/video panel")
    completed = sorted((t for t in study.trials if t.state == TrialState.COMPLETE),
                       key=lambda t: (-t.value, t.number))
    if not any(t.user_attrs.get("baseline") for t in completed):
        raise ValueError("The original comparison trial must finish before confirmation")
    candidates = {"original": original_parameters()}
    seen = {json.dumps(original_parameters(), sort_keys=True)}
    for trial in completed:
        signature = json.dumps(trial.params, sort_keys=True)
        if signature not in seen:
            candidates[f"trial_{trial.number:04d}"] = trial.params
            seen.add(signature)
            if len(candidates) - 1 >= top_k:
                break
    if len(candidates) == 1:
        raise ValueError("Need a completed non-baseline candidate before final comparison")
    root = Path(settings.root)
    protocol = dict(candidates=candidates, total_steps=total_steps,
                    training_seeds=list(training_seeds), validation_seeds=list(settings.validation_seeds),
                    eval_interval=settings.eval_interval,
                    selection="Mean of last-three checkpoint objectives across training seeds")
    protocol_path = root / "confirmation_protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Confirmation protocol changed; use a new study root for a new comparison")
    write_json(protocol_path, protocol)
    rows = []
    for candidate, params in candidates.items():
        for seed in training_seeds:
            config = make_config(scope, params, settings, seed=seed, total_steps=total_steps)
            directory = root / "confirmation" / candidate / f"seed_{seed}"
            result_path = directory / "run_result.json"
            cached = json.loads(result_path.read_text()) if result_path.exists() else None
            if cached and cached["status"] == "complete":
                if (json.loads((directory / "run_config.json").read_text()) != asdict(config)
                        or cached["validation_seeds"] != list(settings.validation_seeds)):
                    raise ValueError("Cached confirmation run has a different configuration")
                result = cached
            else:
                result = scope["train"](config, "run", output_dir=directory, save_stages=True,
                                        validation_seeds=settings.validation_seeds)
            rows.append(dict(candidate=candidate, training_seed=seed, run_dir=str(directory), **result))
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "confirmation_runs.csv", index=False)
    ranking = (frame.groupby("candidate").objective.agg(["mean", "std", "count"])
               .sort_values("mean", ascending=False, kind="stable"))
    ranking.to_csv(root / "confirmation_ranking.csv")
    winner = ranking.index[0]  # original is allowed to win; never promise improvement
    optimized = next(name for name in ranking.index if name != "original")

    def representative(candidate, destination):
        subset = frame.loc[frame.candidate == candidate]
        row = subset.sort_values(["best_validation", "training_seed"], ascending=[False, True]).iloc[0]
        directory = Path(row.run_dir)
        destination.mkdir(parents=True, exist_ok=True)
        for suffix in ("best.pt", "final.pt", "initial.pt", "midpoint.pt", "episodes.csv",
                       "validation.csv", "losses.csv", "config.json", "result.json"):
            shutil.copy2(directory / f"run_{suffix}", destination / f"main_{suffix}")
        return int(row.training_seed)

    selected_seed = representative(winner, root / "selected")
    original_seed = representative("original", root / "original")
    selection = dict(winner=winner, optimized_candidate=optimized,
                     selected_training_seed=selected_seed, original_training_seed=original_seed,
                     selected_config=asdict(make_config(scope, candidates[winner], settings,
                                                       seed=selected_seed, total_steps=total_steps)),
                     ranking=ranking.reset_index().to_dict("records"), runs=rows,
                     note="Configuration, training seed and checkpoint selection use validation only. "
                          "original is the table's default configuration, not historical manual tuning.")
    write_json(root / "selection.json", selection)  # frozen before any held-out evaluation
    return selection


def evaluate_fresh(agent, seeds, scope):
    return pd.concat([scope["evaluate"](agent, [seed]) for seed in seeds], ignore_index=True)


def summarize(frame):
    return dict(episodes=len(frame), mean_reward=float(frame.reward.mean()),
                sample_std=float(frame.reward.std(ddof=1)), min_reward=float(frame.reward.min()),
                median_reward=float(frame.reward.median()), p10_reward=float(frame.reward.quantile(.1)),
                max_reward=float(frame.reward.max()),
                fraction_ge_200=float((frame.reward >= 200).mean()),
                negative_return_episodes=int((frame.reward < 0).sum()),
                truncated_episodes=int(frame.truncated.sum()), mean_episode_length=float(frame.length.mean()))


def compare_policies(scope, settings, selection, seeds, label):
    """Paired test panels, strictly after the configuration selection is frozen."""
    seeds = list(seeds)
    if set(seeds) & set(settings.validation_seeds) or len(seeds) != len(set(seeds)) or not seeds:
        raise ValueError("Unique held-out test seeds, disjoint from validation, required")
    train_seeds = {row["training_seed"] + offset for row in selection["runs"]
                   for offset in range(settings.n_envs)}
    if set(seeds) & (train_seeds | {scope["VIDEO_SEED"]}):
        raise ValueError("Test seeds overlap training environments or the video seed")
    frozen = json.loads((Path(settings.root) / "selection.json").read_text())
    if frozen != json.loads(json.dumps(selection)):
        raise ValueError("Selection must match the saved validation-only selection")
    directories = {"original": "original", "optimized": selection["optimized_candidate"]}
    frames, summaries = [], []
    for variant, candidate in directories.items():
        for row in selection["runs"]:
            if row["candidate"] != candidate:
                continue
            path = Path(row["run_dir"]) / "run_best.pt"
            policy = scope["DQNAgent"].load(path)
            test = evaluate_fresh(policy, seeds, scope)
            test.insert(0, "training_seed", row["training_seed"])
            test.insert(0, "variant", variant)
            frames.append(test)
            summaries.append(dict(variant=variant, training_seed=row["training_seed"],
                                  candidate=candidate, checkpoint=str(path),
                                  checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **summarize(test)))
    frame = pd.concat(frames, ignore_index=True)
    root = Path(settings.root) / "evaluation"
    root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(root / f"{label}_episodes.csv", index=False)
    pd.DataFrame(summaries).to_csv(root / f"{label}_summary.csv", index=False)
    paired = frame.pivot(index=["training_seed", "seed"], columns="variant", values="reward")
    difference = paired.optimized - paired.original
    rng = np.random.default_rng(8675309)
    uncertainty = {}
    for variant in directories:
        means = np.array([r["mean_reward"] for r in summaries if r["variant"] == variant])
        draws = rng.choice(means, size=(20_000, len(means)), replace=True).mean(axis=1)
        uncertainty[variant] = dict(training_seed_mean_sd=float(means.std(ddof=1)),
                                    cluster_bootstrap_mean_ci95=np.quantile(draws, [.025, .975]).tolist())
    result = dict(seeds=seeds, per_training_seed=summaries,
                  aggregate={name: summarize(group) for name, group in frame.groupby("variant")},
                  uncertainty=uncertainty,
                  paired_mean_difference=float(difference.mean()),
                  per_training_seed_paired_difference=difference.groupby(level="training_seed").mean().to_dict(),
                  note="Test scores describe frozen configurations; they never update selection. "
                       "Cluster intervals resample training runs on a fixed test panel; few runs limit precision.")
    write_json(root / f"{label}_metrics.json", result)
    if label == "robustness_200":
        fig, axes = scope["plt"].subplots(1, 2, figsize=(10, 3.4), constrained_layout=True)
        for row in selection["runs"]:
            if row["candidate"] == selection["winner"]:
                history = pd.read_csv(Path(row["run_dir"]) / "run_episodes.csv")
                axes[0].plot(history.episode, history.reward.rolling(100).mean(),
                             label=str(row["training_seed"]), lw=1)
        axes[0].axhline(200, color="black", ls="--", lw=.8)
        axes[0].set(xlabel="Training episode", ylabel="Trailing 100-episode mean return")
        axes[0].legend(title="Selected configuration: seed", fontsize=7)
        axes[1].boxplot([g.reward.to_numpy() for _, g in frame.groupby(["variant", "training_seed"])],
                        tick_labels=[f"{v}\n{s}" for (v, s), _ in frame.groupby(["variant", "training_seed"])],
                        showmeans=True)
        axes[1].axhline(200, color="black", ls="--", lw=.8)
        axes[1].tick_params(axis="x", labelsize=6)
        axes[1].set(ylabel=f"Return on {len(seeds)} shared fresh reset seeds")
        fig.savefig(root / f"{label}_performance.png", dpi=180)
        scope["plt"].close(fig)
    return result
