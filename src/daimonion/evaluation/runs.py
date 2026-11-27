"""Run records: every experiment writes a self-describing directory.

A run directory contains the resolved configuration, the git commit (and whether the working tree
had uncommitted changes), the software/hardware environment, a log, and every output table. It is
the single source of truth for any number reported in the dissertation.
"""

from __future__ import annotations

import json
import logging
import platform
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from daimonion.config import get_paths
from daimonion.logsetup import configure_logging


def git_state(root: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def environment() -> dict[str, Any]:
    import torch
    import transformers

    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


class Run:
    def __init__(self, name: str, config: dict[str, Any], root: Path | None = None) -> None:
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        self.path = (root or get_paths().runs) / f"{stamp}-{name}"
        self.path.mkdir(parents=True, exist_ok=False)
        self.save_json("config", config)
        self.save_json("git", git_state(get_paths().root))
        self.save_json("environment", environment())
        configure_logging(logging.INFO, log_file=self.path / "run.log")

    def save_json(self, name: str, payload: Any) -> Path:
        path = self.path / f"{name}.json"
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return path

    def save_frame(self, name: str, frame: pd.DataFrame) -> Path:
        path = self.path / f"{name}.parquet"
        frame.to_parquet(path, index=False)
        frame.to_csv(self.path / f"{name}.csv", index=False)
        return path

    def copy_record(self, dest: Path) -> None:
        """Copy the run record into ``dest``, with a SOURCE file naming the run directory.

        Used by analysis scripts kept under results/, so that their folder carries the same
        configuration, git state, environment and log as every other reported result.
        """
        for name in ("config.json", "git.json", "environment.json", "run.log"):
            shutil.copy2(self.path / name, dest / name)
        (dest / "SOURCE").write_text(f"runs/{self.path.name}\n", encoding="utf-8")
