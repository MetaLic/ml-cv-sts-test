from dataclasses import dataclass


@dataclass
class ExperimentRunnerConfig:
    config: str
    data: str
    dry_run: bool