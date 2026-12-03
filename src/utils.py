import hashlib
import math
import subprocess
from pathlib import Path
from string import Template

from PIL import Image

from src.models.prepare_dataset_models import YoloObject


def normalize_path(path: str | Path) -> Path:
    return Path(path).expanduser().absolute()


def verify_image(path: str | Path):
    with Image.open(path) as image_file:
        image_file.load()


def parse_classes(path: str | Path) -> dict[int, str]:
    try:
        with open(path) as classes_file:
            return {idx: line.strip() for idx, line in enumerate(classes_file)}
    except(FileNotFoundError, PermissionError) as err:
        raise ValueError("Cannot read classes file") from err

def parse_yolo_object(line: str) -> YoloObject:
    values = line.split()

    if len(values) != 5:
        raise ValueError("Invalid YOLO annotation format")

    return YoloObject(
        class_id=int(values[0]),
        x_center=float(values[1]),
        y_center=float(values[2]),
        width=float(values[3]),
        height=float(values[4]),
    )

def calculate_min_max_coordinates(coordinates: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x, y, w, h = coordinates
    return x - w / 2, x + w / 2, y - h / 2, y + h / 2

def is_valid_yolo_object(classes_length, line: str) -> bool:
    line = line.split()

    if len(line) != 5:
        return False

    try:
        class_id = int(line[0])
        x, y, w, h = map(float, line[1:5])
    except ValueError as err:
        return False

    coordinates = (x, y, w, h)

    x_min, x_max, y_min, y_max = calculate_min_max_coordinates(coordinates)

    return (
            class_id in range(classes_length) and
            all(math.isfinite(value) for value in coordinates)
            and 0.0 <= x_min < x_max <= 1.0
            and 0.0 <= y_min < y_max <= 1.0
    )

def get_sha256(file: Path):
    if not file.exists():
        raise ValueError(f"Getting sha256 failed: {file}")

    return hashlib.sha256(file.read_bytes()).hexdigest()

def get_git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )

    return result.stdout.strip()

def generate_report(template, params, dest):
    template_text = template.read_text(encoding="utf-8")
    template = Template(template_text)
    report = template.substitute(params)

    dest.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    dest.write_text(
        report,
        encoding="utf-8"
    )


