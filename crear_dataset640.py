from pathlib import Path
import shutil

import cv2


ROOT_DIR = Path(__file__).resolve().parent
INPUT_IMAGES_DIR = ROOT_DIR / "dataset" / "images"
INPUT_LABELS_DIR = ROOT_DIR / "dataset" / "labels"
OUTPUT_DIR = ROOT_DIR / "dataset_640"
TARGET_WIDTH = 360
TARGET_HEIGHT = 640
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _validate_yolo_label(label_path):
    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5:
            raise ValueError(
                f"Etiqueta no compatible con YOLO (se esperan 5 valores): "
                f"{label_path}:{line_number}"
            )
        try:
            int(fields[0])
            coordinates = [float(value) for value in fields[1:]]
        except ValueError as exc:
            raise ValueError(
                f"Valores inválidos en {label_path}:{line_number}"
            ) from exc

        if not all(0 <= value <= 1 for value in coordinates):
            raise ValueError(
                f"Coordenadas fuera del rango [0, 1] en "
                f"{label_path}:{line_number}"
            )
        if coordinates[2] == 0 or coordinates[3] == 0:
            raise ValueError(
                f"Caja con ancho o alto cero en {label_path}:{line_number}"
            )


def _get_image_files():
    if not INPUT_IMAGES_DIR.is_dir() or not INPUT_LABELS_DIR.is_dir():
        raise FileNotFoundError(
            f"Se esperaban las carpetas {INPUT_IMAGES_DIR} y {INPUT_LABELS_DIR}."
        )

    image_files = sorted(
        path
        for path in INPUT_IMAGES_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )
    label_stems = {path.stem for path in INPUT_LABELS_DIR.glob("*.txt")}
    image_stems = {path.stem for path in image_files}
    missing_labels = sorted(image_stems - label_stems)
    orphan_labels = sorted(label_stems - image_stems)
    if missing_labels or orphan_labels:
        details = []
        if missing_labels:
            details.append(f"imágenes sin etiqueta: {missing_labels[:5]}")
        if orphan_labels:
            details.append(f"etiquetas sin imagen: {orphan_labels[:5]}")
        raise ValueError("Los pares imagen/etiqueta no coinciden: " + "; ".join(details))
    if not image_files:
        raise ValueError(f"No se encontraron imágenes en {INPUT_IMAGES_DIR}.")

    return image_files


def prepare_dataset_640():
    image_files = _get_image_files()
    for image_path in image_files:
        _validate_yolo_label(INPUT_LABELS_DIR / f"{image_path.stem}.txt")

    output_images_dir = OUTPUT_DIR / "images"
    output_labels_dir = OUTPUT_DIR / "labels"
    output_images_dir.mkdir(parents=True, exist_ok=True)
    output_labels_dir.mkdir(parents=True, exist_ok=True)

    for index, image_path in enumerate(image_files, start=1):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"No se pudo leer la imagen: {image_path}")

        height, width = image.shape[:2]
        if width * TARGET_HEIGHT != height * TARGET_WIDTH:
            raise ValueError(
                f"{image_path.name} tiene dimensiones {width}x{height}; "
                f"su proporción no coincide con {TARGET_WIDTH}x{TARGET_HEIGHT}."
            )

        resized = cv2.resize(
            image,
            (TARGET_WIDTH, TARGET_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )
        output_image = output_images_dir / image_path.name
        if not cv2.imwrite(str(output_image), resized):
            raise OSError(f"No se pudo guardar la imagen: {output_image}")

        source_label = INPUT_LABELS_DIR / f"{image_path.stem}.txt"
        shutil.copy2(source_label, output_labels_dir / source_label.name)

        if index % 100 == 0 or index == len(image_files):
            print(f"Procesadas {index}/{len(image_files)} imágenes...")

    print(
        f"Dataset guardado en {OUTPUT_DIR}: "
        f"{TARGET_WIDTH}x{TARGET_HEIGHT}, etiquetas YOLO conservadas."
    )


if __name__ == "__main__":
    prepare_dataset_640()