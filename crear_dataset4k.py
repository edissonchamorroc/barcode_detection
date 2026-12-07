from pathlib import Path
import shutil

import cv2


ROOT_DIR = Path(__file__).resolve().parent
SOURCE_DIR = ROOT_DIR / "dataset"
OUTPUT_DIR = ROOT_DIR / "dataset4k"
TARGET_WIDTH = 2160
TARGET_HEIGHT = 3840
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _read_dataset_files():
    images_dir = SOURCE_DIR / "images"
    labels_dir = SOURCE_DIR / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(
            f"Se esperaban las carpetas {images_dir} y {labels_dir}."
        )

    image_files = sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )
    label_files = sorted(labels_dir.glob("*.txt"))

    image_stems = {path.stem for path in image_files}
    label_stems = {path.stem for path in label_files}
    missing_labels = sorted(image_stems - label_stems)
    orphan_labels = sorted(label_stems - image_stems)
    if missing_labels or orphan_labels:
        details = []
        if missing_labels:
            details.append(f"imágenes sin etiqueta: {missing_labels[:5]}")
        if orphan_labels:
            details.append(f"etiquetas sin imagen: {orphan_labels[:5]}")
        raise ValueError("Los pares de imágenes/etiquetas no coinciden: " + "; ".join(details))

    return image_files, labels_dir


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
            x_center, y_center, width, height = map(float, fields[1:])
        except ValueError as exc:
            raise ValueError(
                f"Valores inválidos en la etiqueta {label_path}:{line_number}"
            ) from exc

        if not all(0 <= value <= 1 for value in (x_center, y_center, width, height)):
            raise ValueError(
                f"Coordenadas fuera del rango normalizado [0, 1] en "
                f"{label_path}:{line_number}"
            )
        if width == 0 or height == 0:
            raise ValueError(
                f"Caja con ancho o alto cero en {label_path}:{line_number}"
            )


def main():
    image_files, labels_dir = _read_dataset_files()
    if not image_files:
        raise ValueError(f"No se encontraron imágenes en {SOURCE_DIR / 'images'}.")

    for image_path in image_files:
        _validate_yolo_label(labels_dir / f"{image_path.stem}.txt")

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
                f"La imagen {image_path.name} tiene proporción {width}:{height}, "
                f"distinta a la proporción objetivo {TARGET_WIDTH}:{TARGET_HEIGHT}."
            )
        resized = cv2.resize(
            image,
            (TARGET_WIDTH, TARGET_HEIGHT),
            interpolation=cv2.INTER_LANCZOS4,
        )
        output_image = output_images_dir / image_path.name
        if not cv2.imwrite(
            str(output_image),
            resized,
            [cv2.IMWRITE_JPEG_QUALITY, 95]
            if image_path.suffix.lower() in {".jpg", ".jpeg"}
            else [],
        ):
            raise OSError(f"No se pudo guardar la imagen: {output_image}")

        source_label = labels_dir / f"{image_path.stem}.txt"
        output_label = output_labels_dir / source_label.name
        shutil.copy2(source_label, output_label)

        if index % 100 == 0 or index == len(image_files):
            print(f"Procesadas {index}/{len(image_files)} imágenes...")

    print(f"Dataset 2x guardado en: {OUTPUT_DIR}")
    print("Las etiquetas YOLO se copiaron sin cambios; sus coordenadas normalizadas se conservan.")


if __name__ == "__main__":
    main()
