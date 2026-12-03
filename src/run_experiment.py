import argparse
import os
import sys
from datetime import datetime, timezone
import json
from importlib.metadata import version
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

### костыль от ошибки загрузки шрифта Arial пакетом ultralytics
PROJECT_ROOT = Path(__file__).resolve().parents[1]

os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(PROJECT_ROOT / ".ultralytics")
)
####

import yaml
from ultralytics import YOLO, settings

from src.models.run_experiment_models import ExperimentRunnerConfig
from src.utils import normalize_path, get_sha256, get_git_commit


class ExperimentRunner:
    def __init__(self, config: ExperimentRunnerConfig):
        self.config = config
        self.yolo_config_file = normalize_path(config.config)
        self.yolo_config = {}
        self.dataset_yaml_file = normalize_path(config.data)
        self.dataset_yaml = {}
        self.run_dir = normalize_path("runs")
        self.current_experiment_dir = None
        self.manifest_file = None

    def run(self):
        print("Running experiment...")

        self.load_data()
        self.handle_dirs()
        self.save_metadata()

        if not self.config.dry_run:
            self.train()

    def load_data(self):
        print("Loading data...")
        if not self.yolo_config_file.exists():
            raise FileNotFoundError(f"YOLO config file not found: {self.yolo_config_file}")

        with open(self.yolo_config_file, "r") as f:
            self.yolo_config = yaml.safe_load(f)

        if not self.dataset_yaml_file.exists():
            raise FileNotFoundError(f"YOLO config file not found: {self.yolo_config_file}")

        with open(self.dataset_yaml_file, "r") as f:
            self.dataset_yaml = yaml.safe_load(f)

        self.manifest_file = self.dataset_yaml_file.parent / "manifest.sha256"

    def handle_dirs(self):
        print("Handle dirs...")
        self.current_experiment_dir = self.run_dir / f"experiment-{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}"

        self.current_experiment_dir.mkdir(parents=True, exist_ok=True)

    def save_metadata(self):
        print("Saving metadata...")
        metadata = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "python_version": sys.version,
            "ultralytics_version": version("ultralytics"),
            "torch_version": version("torch"),
            "tensorboard_version": version("tensorboard"),
            "git_commit": get_git_commit(),
            "params": str(self.config),
            "dataset_yaml": str(self.dataset_yaml_file),
            "dataset_yaml_sha256": get_sha256(self.dataset_yaml_file),
            "dataset_manifest": str(self.manifest_file) if self.manifest_file else None,
            "dataset_manifest_sha256": (
                get_sha256(self.manifest_file)
                if self.manifest_file
                else None
            ),
        }

        metadata_path = self.current_experiment_dir / "metadata.json"

        with open(metadata_path, "w", encoding="utf-8") as file:
            json.dump(
                metadata,
                file,
                indent=4,
                ensure_ascii=False,
            )

    def train(self):
        print("Training...")
        model_config = self.yolo_config["model"]
        training_config = self.yolo_config["training"]
        experiment_config = self.yolo_config["experiment"]

        tensorboard_logs_folder = self.current_experiment_dir / "tensorboard"
        writer = SummaryWriter(tensorboard_logs_folder)

        writer.add_text(
            "experiment/config",
            yaml.safe_dump(
                self.yolo_config,
                allow_unicode=True,
                sort_keys=False
            )
        )

        with open(self.current_experiment_dir / "metadata.json", "r") as f:
            metadata = yaml.safe_load(f)

        writer.add_text(
            "experiment/metadata",
            yaml.safe_dump(
                metadata,
                allow_unicode=True,
                sort_keys=False
            )
        )

        model = YOLO(model_config)

        model.add_callback(
            "on_train_epoch_end",
            lambda trainer: self.log_loss(trainer, writer),
        )

        model.add_callback(
            "on_fit_epoch_end",
            lambda trainer: self.log_validation(trainer, writer),
        )

        model.train(
            data=str(self.dataset_yaml_file),
            epochs=int(training_config.get("epochs")),
            batch=int(training_config.get("batch")),
            device=training_config.get("device"),
            seed=int(training_config.get("seed")),
            project=str(self.current_experiment_dir),
            name="train",
            exist_ok=False,
            save=True,
            plots=bool(experiment_config.get("plots", True)),
            val=True,
            verbose=True
        )

    def log_loss(self, trainer, writer):
        epoch = trainer.epoch + 1

        losses = trainer.label_loss_items(
            trainer.tloss,
            prefix="train"
        )

        total_loss = 0.0

        for name, value in losses.items():
            scalar = float(value)
            writer.add_scalar(name, scalar, epoch)
            total_loss += scalar

        writer.add_scalar(
            "loss/train_total",
            total_loss,
            epoch,
        )

        writer.flush()

    def log_validation(self, trainer, writer):
        epoch = trainer.epoch + 1

        metric_names = {
            "metrics/precision(B)": "metrics/precision",
            "metrics/recall(B)": "metrics/recall",
            "metrics/mAP50(B)": "metrics/mAP50",
            "metrics/mAP50-95(B)": "metrics/mAP50-95",
        }

        for source_name, tensorboard_name in metric_names.items():
            if source_name in trainer.metrics:
                writer.add_scalar(
                    tensorboard_name,
                    float(trainer.metrics[source_name]),
                    epoch,
                )

        writer.flush()


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", type=str, required=True, help="input folder")
    parser.add_argument("--data", type=str, required=True, help="output folder")
    parser.add_argument("--dry-run", action="store_true", help="dry run")

    args = parser.parse_args()

    return ExperimentRunnerConfig(
        config = args.config,
        data = args.data,
        dry_run = args.dry_run
    )

def run_experiment():
    experiment_runner = ExperimentRunner(parse_args())

    experiment_runner.run()

if __name__ == '__main__':
    run_experiment()