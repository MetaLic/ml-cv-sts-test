
import math
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from src.utils import (
    normalize_path,
    verify_image,
    parse_classes,
    parse_yolo_object,
    is_valid_yolo_object,
)
from src.models.prepare_dataset_models import YoloObject


# normalize_path

def test_normalize_path_returns_absolute_path(tmp_path):
    path = normalize_path(tmp_path / "image.jpg")

    assert isinstance(path, Path)
    assert path.is_absolute()


def test_normalize_path_accepts_string(tmp_path):
    path = normalize_path(str(tmp_path / "image.jpg"))

    assert isinstance(path, Path)
    assert path.is_absolute()


# verify_image

def test_verify_image_valid_file(tmp_path):
    path = tmp_path / "image.png"
    Image.new("RGB", (10, 10)).save(path)

    verify_image(path)


def test_verify_image_invalid_file(tmp_path):
    path = tmp_path / "invalid.png"
    path.write_text("not an image")

    with pytest.raises(Exception):
        verify_image(path)


def test_verify_image_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        verify_image(tmp_path / "missing.png")


# parse_classes

def test_parse_classes_returns_indexed_classes(tmp_path):
    path = tmp_path / "classes.txt"
    path.write_text("cat\ndog\nbird\n")

    assert parse_classes(path) == {
        0: "cat",
        1: "dog",
        2: "bird",
    }


def test_parse_classes_strips_whitespace(tmp_path):
    path = tmp_path / "classes.txt"
    path.write_text(" cat \n dog \n")

    assert parse_classes(path) == {0: "cat", 1: "dog"}


def test_parse_classes_empty_file(tmp_path):
    path = tmp_path / "classes.txt"
    path.write_text("")

    assert parse_classes(path) == {}


@pytest.mark.parametrize(
    "error",
    [FileNotFoundError, PermissionError],
)
def test_parse_classes_raises_value_error(error):
    with patch("builtins.open", side_effect=error):
        with pytest.raises(ValueError, match="Cannot read classes file"):
            parse_classes("classes.txt")


# parse_yolo_object

def test_parse_yolo_object_valid_line():
    result = parse_yolo_object("0 0.5 0.5 0.2 0.4")

    assert result == YoloObject(
        class_id=0,
        x_center=0.5,
        y_center=0.5,
        width=0.2,
        height=0.4,
    )


@pytest.mark.parametrize(
    "line",
    [
        "",
        "0 0.5 0.5 0.2",
        "0 0.5 0.5 0.2 0.4 1",
    ],
)
def test_parse_yolo_object_invalid_format(line):
    with pytest.raises(ValueError, match="Invalid YOLO annotation format"):
        parse_yolo_object(line)


@pytest.mark.parametrize(
    "line",
    [
        "abc 0.5 0.5 0.2 0.4",
        "0 abc 0.5 0.2 0.4",
        "0 0.5 0.5 abc 0.4",
    ],
)
def test_parse_yolo_object_invalid_values(line):
    with pytest.raises(ValueError):
        parse_yolo_object(line)


# is_valid_yolo_object

@pytest.mark.parametrize(
    "line",
    [
        "0 0.5 0.5 0.2 0.2",
        "1 0.5 0.5 1.0 1.0",
        "0 0.25 0.25 0.5 0.5",
    ],
)
def test_is_valid_yolo_object_valid(line):
    assert is_valid_yolo_object(2, line) is True


@pytest.mark.parametrize(
    "line",
    [
        "",
        "0 0.5 0.5 0.2",
        "0 0.5 0.5 0.2 0.2 1",
        "abc 0.5 0.5 0.2 0.2",
        "0 abc 0.5 0.2 0.2",
        "0 0.5 0.5 abc 0.2",
    ],
)
def test_is_valid_yolo_object_invalid_format_or_values(line):
    assert is_valid_yolo_object(2, line) is False


@pytest.mark.parametrize(
    "line",
    [
        "-1 0.5 0.5 0.2 0.2",
        "2 0.5 0.5 0.2 0.2",
    ],
)
def test_is_valid_yolo_object_invalid_class_id(line):
    assert is_valid_yolo_object(2, line) is False


@pytest.mark.parametrize(
    "line",
    [
        "0 0.0 0.5 0.2 0.2",
        "0 1.0 0.5 0.2 0.2",
        "0 0.5 0.0 0.2 0.2",
        "0 0.5 1.0 0.2 0.2",
        "0 0.5 0.5 -0.2 0.2",
        "0 0.5 0.5 0.2 -0.2",
        "0 0.05 0.5 0.2 0.2",
    ],
)
def test_is_valid_yolo_object_out_of_bounds(line):
    assert is_valid_yolo_object(2, line) is False


@pytest.mark.parametrize(
    "value",
    ["nan", "inf", "-inf"],
)
def test_is_valid_yolo_object_non_finite_coordinates(value):
    line = f"0 {value} 0.5 0.2 0.2"

    assert is_valid_yolo_object(2, line) is False


def test_is_valid_yolo_object_zero_classes():
    assert is_valid_yolo_object(0, "0 0.5 0.5 0.2 0.2") is False
