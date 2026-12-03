from dataclasses import dataclass, field
from pathlib import Path

@dataclass
class DatasetPreparatorConfig:
    input: str
    output: str
    seed: int

@dataclass
class YoloObject:
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

@dataclass
class DatasetPreparatorCheckResult:
    classes_dict: dict[int, str] = field(default_factory=dict) # done
    unknown_classes_set: set[int] = field(default_factory=set) # done
    valid_images_dict: dict[str, Path] = field(default_factory=dict) # done
    corrupted_images_dict: dict[str, Path] = field(default_factory=dict) # done
    valid_annotations_list: list[str] = field(default_factory=list) # done
    invalid_annotations_list: list[str] = field(default_factory=list) # done
    missing_annotations_list: list[str] = field(default_factory=list) # done