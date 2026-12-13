"""Regenerate the submission figures and PDFs from saved results, without training.

Run from any directory: python /path/to/render_report.py
"""
import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MPLCONFIGDIR", "/tmp/lander-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    root = Path(__file__).resolve().parent
    previous = Path.cwd()
    try:
        os.chdir(root)
        notebook = json.loads((root / "DQN_lands_on_the_moon updated.ipynb").read_text())
        hpo_root = Path("artifacts/optuna")
        artifacts = hpo_root / "selected"
        selection = json.loads((hpo_root / "selection.json").read_text())
        metrics = json.loads((artifacts / "metrics.json").read_text())
        history = pd.read_csv(artifacts / "main_episodes.csv")
        evaluation = pd.read_csv(artifacts / "evaluation_10_episodes.csv")
        rolling = history.reward.rolling(100, min_periods=100).mean()
        scope = dict(
            Path=Path, json=json, os=os, np=np, pd=pd, plt=plt,
            HPO_ROOT=hpo_root, ARTIFACTS=artifacts,
            SEARCH=SimpleNamespace(validation_seeds=metrics["validation_seeds"]),
            selection=selection, metrics=metrics, history=history,
            rolling=rolling, solved=history.loc[rolling >= 200],
            convergence=metrics["first_training_100_mean_ge200_episode"],
            evaluation=evaluation, mean_reward=metrics["mean_reward"],
            std_reward=metrics["sample_std"],
            display=lambda *args, **kwargs: None, Markdown=str,
        )
        for index in (10, 16):
            exec(compile("".join(notebook["cells"][index]["source"]),
                         f"notebook cell {index}", "exec"), scope)
        print("Generated report.pdf and artifacts/optuna/report.pdf from saved results.")
    finally:
        os.chdir(previous)


if __name__ == "__main__":
    main()
