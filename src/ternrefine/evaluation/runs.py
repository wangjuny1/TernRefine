"""Keep resume files specific to a single experiment configuration."""

from pathlib import Path
import json


def prepare_run(directory: Path, config: dict) -> None:
    """Reject accidental mixing of cached splits from different protocols."""
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / "run_config.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != config:
            raise ValueError("Configuration differs from the existing run. Choose a new RUN_ID.")
        return
    if any(directory.iterdir()):
        raise ValueError("Cannot verify a prior run without run_config.json. Choose a new RUN_ID.")
    with path.open("x", encoding="utf-8") as handle:
        json.dump(config, handle, sort_keys=True, indent=2, allow_nan=False)
