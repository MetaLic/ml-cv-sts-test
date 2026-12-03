import argparse
import hashlib
import shutil
import sys
import zipfile
from datetime import datetime

from pathlib import Path
from random import Random

import yaml
from natsort import natsorted

from PIL import UnidentifiedImageError, Image, ImageDraw

from src.models.prepare_dataset_models import DatasetPreparatorConfig, DatasetPreparatorCheckResult
from src.utils import normalize_path, verify_image, parse_classes, is_valid_yolo_object, calculate_min_max_coordinates, generate_report

IMAGES_TYPES = [".jpg", ".jpeg", ".png"]
YOLO_ANNOTATION_PARTS_COUNT = 5

class DatasetPreparator:
    def __init__(self, config: DatasetPreparatorConfig, check_result: DatasetPreparatorCheckResult):
        self.check_result = check_result
        self.input = normalize_path(config.input)
        self.input_images_folder = self.input / "images"
        self.input_annotations_folder = self.input / "labels"
        self.input_classes_file = self.input / "classes.txt"
        self.output = normalize_path(config.output)
        self.output_raw_folder = normalize_path('data/raw')
        self.output_raw_images_folder = self.output_raw_folder / "images"
        self.output_raw_labels_folder = self.output_raw_folder / "labels"
        self.output_processed_folder = normalize_path('data/processed')
        self.output_processed_images_folder = self.output_processed_folder / "images"
        self.output_processed_labels_folder = self.output_processed_folder / "labels"
        self.manifest_file = self.output_processed_folder / "manifest.sha256"
        self.output_temp_folder = normalize_path('data/temp')
        self.output_temp_images_folder = self.output_temp_folder / "images"
        self.output_temp_labels_folder = self.output_temp_folder / "labels"
        self.reports_folder = normalize_path("reports")
        self.report_file = self.reports_folder / "dataset_report.md"
        self.samples_folder = self.reports_folder / "samples"
        self.images: dict[str, Path] = {}
        self.annotations: dict[str, Path] = {}
        self.seed = config.seed
        self.report_template = normalize_path("templates/prepare_report_template.md")


    def run(self):
        print(f"Preparing dataset... input: {self.input}, output: {self.output}, seed: {self.seed}")
        self.check_input()
        self.prepare_folders()
        self.parse_files()
        self.handle_images()
        self.handle_annotations()
        self.handle_preparing_errors()
        self.create_train_val_test()

    def prepare_folders(self):
        if not self.output.exists():
            self.output.mkdir()

        folders_to_clean = [
            self.output_processed_folder,
            self.samples_folder
        ]

        for folder in folders_to_clean:
            for file in folder.iterdir():
                if file.is_dir():
                    shutil.rmtree(file)
                elif file.name != ".gitkeep":
                    file.unlink()

        self.output_temp_images_folder.mkdir(parents=True, exist_ok=True)
        self.output_temp_labels_folder.mkdir(parents=True, exist_ok=True)

    def check_input(self):
        print(f"Checking folders... input: {self.input}, output: {self.output}")

        if self.input == self.output:
            raise FileExistsError("Folders are same")

        if not self.input_images_folder.exists():
            raise FileNotFoundError("Input image folder does not exist")

        if not self.input_annotations_folder.exists():
            raise FileNotFoundError("Input annotations folder does not exist")

        if not self.input_classes_file.exists():
            raise FileNotFoundError("Classes file does not exist")

    def parse_files(self):
        print("Parsing files...")
        self.images = {file.stem: file for file in natsorted(self.input_images_folder.iterdir()) if file.is_file() and file.suffix.lower() in IMAGES_TYPES}
        self.annotations = {file.stem: file for file in natsorted(self.input_annotations_folder.iterdir()) if file.is_file() and file.suffix.lower() == ".txt"}
        self.check_result.classes_dict = parse_classes(self.input_classes_file)

    def handle_images(self):
        print("Handling images...")

        for stem, image in self.images.items():
            try:
                verify_image(image)
                self.check_result.valid_images_dict[stem] = image
                shutil.copy2(image, self.output_temp_images_folder)
            except UnidentifiedImageError:
                self.check_result.corrupted_images_dict[stem] = image

    def handle_annotations(self):
        print("Handling annotations...")

        images_stems = self.images.keys()
        annotations_stems = self.annotations.keys()
        classes_length = len(self.check_result.classes_dict.keys())

        try:
            for stem in images_stems:
                if stem in annotations_stems:
                    with open(self.annotations[stem], "r") as f:
                        lines = f.readlines()
                        is_valid_annotation = True
                        annotation_path_string = str(self.annotations[stem])
                        result = []

                        for line in lines:
                            if is_valid_yolo_object(classes_length, line):
                                result.append(line)
                            else:
                                is_valid_annotation = False

                        if is_valid_annotation:
                            self.check_result.valid_annotations_list.append(annotation_path_string)
                            shutil.copy2(self.annotations[stem], self.output_temp_labels_folder)
                        else:
                            self.check_result.invalid_annotations_list.append(annotation_path_string)
                            (self.output_temp_labels_folder / f"{stem}.txt").write_text("\n".join(line.strip() for line in result))

                        if len(result) > 0:
                            self.save_image_sample(self.images[stem], result)

                else:
                    (self.output_temp_labels_folder / f"{stem}.txt").touch()
                    self.check_result.missing_annotations_list.append(f"{stem}.txt")
        except (OSError, FileNotFoundError) as e:
            raise ValueError("Error while checking annotations", e)

    def save_image_sample(self, source, lines_list):
        image = Image.open(source)
        draw = ImageDraw.Draw(image)
        image_width, image_height = image.size
        colors = [  # костыль, чтобы разноцветило bbox, иначе нужна функция получения списка цветов по длине списка классов
            "red",
            "blue",
            "green",
            "yellow",
            "orange",
            "purple",
            "cyan",
            "magenta",
            "lime",
            "pink",
            "brown"
        ]

        for line in lines_list:
            split_line = line.split()

            class_id = int(split_line[0])
            class_name = self.check_result.classes_dict[class_id]
            x, y, w, h = map(float, split_line[1:5])
            x_min, x_max, y_min, y_max = calculate_min_max_coordinates((x * image_width, y * image_height, w * image_width, h * image_height))


            draw.rectangle(
                (x_min, y_min, x_max, y_max),
                outline=colors[class_id],
                width=2,
            )

            draw.text(
                (x_min, y_min - 12),
                str(class_name),
                fill="white",
            )

        image.save(self.samples_folder / source.name)

    def handle_preparing_errors(self):
        print("Handling preparing errors...")


        report_url = self.create_preparation_report_file()

        print(f"Report path: {report_url}\n")

        if len(self.check_result.invalid_annotations_list) > 0:
            archive_url = self.create_cvat_import_archive()
            print("—" * 50)
            print("Errors were found in the annotations. The files have been cleaned and supplemented.\n"
                  f"An archive has been created for import into CVAT: {archive_url} Please perform additional labeling,\n"
                  "copy result images, labels folders and classes.txt to data/raw folder, then run the script again, pointing it to the folder containing the results like a:\n"
                  "```bash\n"
                    "python -m src.prepare_dataset \\ \n"
                      "--input data/raw \\ \n"
                      "--output data/processed \\ \n"
                      "--seed 42\n"
                    "```")
            print("—" * 50)

            sys.exit(0)

    def create_cvat_import_archive(self) -> Path:
        print("Creating CVAT import...")
        data = {
            "path": "./",
            "train": "train.txt",
            "names": self.check_result.classes_dict
        }

        data_yaml_path = normalize_path(self.output_temp_folder / "data.yaml")

        data_yaml_path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")

        data_train_path = normalize_path(self.output_temp_folder / "train.txt")

        data_train_content = "\n".join(
            f"images/train/{file.name}"
            for file in self.check_result.valid_images_dict.values()
        )

        data_train_path.write_text(data_train_content, encoding="utf-8")

        folders_to_archive = [
            self.output_temp_images_folder,
            self.output_temp_labels_folder
        ]

        files_to_archive = [
            data_yaml_path,
            data_train_path
        ]

        archive_path = self.output_processed_folder / "dataset.zip"

        with zipfile.ZipFile(archive_path, "w") as zip_ref:
            for folder in folders_to_archive:
                for file in folder.rglob("*"):
                    if file.is_file():
                        zip_ref.write(file, arcname=Path(folder.name) / "train" / file.relative_to(folder))

            for file in files_to_archive:
                zip_ref.write(file, arcname=file.name)

        for file in files_to_archive:
            file.unlink()

        return archive_path

    def create_preparation_report_file(self) -> Path:
        print("Creating report...")
        params = {
            "dataset_name": "CV-эксперимент для STS",
            "dataset_source": str(self.input),
            "preparation_date": datetime.now().strftime("%Y.%m.%d %H:%M:%S"),
            "num_classes": len(self.check_result.classes_dict.keys()),
            "dataset_dir": str(self.output),
            "dataset_config": str(self.output_processed_folder / "dataset.yaml"),
            "class_distribution": "\n".join(
                f"| {class_id} | {class_name} |"
                for class_id, class_name in self.check_result.classes_dict.items()
            ),
            "unknown_classes_set": str(self.check_result.unknown_classes_set),
            "total_images": len(self.images.keys()),
            "corrupted_images": len(self.check_result.corrupted_images_dict.keys()),
            "valid_annotations": len(self.check_result.valid_annotations_list),
            "invalid_annotations": len(self.check_result.invalid_annotations_list),
            "missing_annotations": len(self.check_result.missing_annotations_list)
        }

        generate_report(self.report_template, params, self.report_file)

        return self.report_file

    def create_train_val_test(self):
        print("Creating train/val/test ...")
        manifest_content = []
        train_ratio, val_ratio, test_ratio = (0.8, 0.1, 0.1)

        images = [
            file for file in natsorted(self.output_temp_images_folder.iterdir())
        ]

        Random(self.seed).shuffle(images)

        train_end = int(len(images) * train_ratio)
        val_end = train_end + int(len(images) * val_ratio)

        datasets = {
            "train": images[:train_end],
            "val": images[train_end:val_end],
            "test": images[val_end:]
        }

        for subset, subset_images in datasets.items():
            (self.output_processed_images_folder / subset).mkdir(parents=True, exist_ok=True)
            (self.output_processed_labels_folder / subset).mkdir(parents=True, exist_ok=True)

            for image in subset_images:
                label = self.output_temp_labels_folder / f"{image.stem}.txt"
                manifest_content.append(f"{hashlib.sha256(image.read_bytes()).hexdigest()} images/{subset}/{image.name}")
                manifest_content.append(f"{hashlib.sha256(label.read_bytes()).hexdigest()} labels/{subset}/{image.stem}.txt")

                shutil.copy2(image, self.output_processed_images_folder / subset)
                shutil.copy2(label, self.output_processed_labels_folder / subset)

        shutil.copy2(self.input_classes_file, self.output_processed_folder)

        dataset_yaml_content = (
            "path: ./\n"
            "train: images/train\n"
            "val: images/val\n"
            "test: images/test\n"
            f"names: {list(self.check_result.classes_dict.values())}\n"
            f"manifest: manifest.sha256"
        )

        dataset_yaml_path = self.output_processed_folder / "dataset.yaml"

        dataset_yaml_path.write_text(dataset_yaml_content, encoding="utf-8")

        manifest_content.append(f"{hashlib.sha256(dataset_yaml_path.read_bytes()).hexdigest()} dataset.yaml")
        manifest_content.append(f"{hashlib.sha256(self.input_classes_file.read_bytes()).hexdigest()} classes.txt")

        with open(self.manifest_file, "w") as manifest_file:
            for line in manifest_content:
                manifest_file.write(line + "\n")


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", type=str, required=True, help="input folder")
    parser.add_argument("--output", type=str, required=True, help="output folder")
    parser.add_argument("--seed", type=int, required=False, default=42, help="seed")

    args = parser.parse_args()

    return DatasetPreparatorConfig(
        input = args.input,
        output = args.output,
        seed = args.seed
    )

def prepare_dataset():
    preparator = DatasetPreparator(parse_args(), check_result=DatasetPreparatorCheckResult())

    preparator.run()

if __name__ == '__main__':
    prepare_dataset()