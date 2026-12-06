# train.py
from pathlib import Path
import yaml
from ultralytics import YOLO

# ============================================================================
# 1. CONFIGURACIÓN DE RUTAS
# ============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
BASE_DATASET_PATH = PROJECT_ROOT / 'dataset_sintentico'
PROJECT_SAVE_PATH = str(PROJECT_ROOT / 'runs/detect/char_detector')

# ============================================================================
# 2. GENERACIÓN DEL ARCHIVO DE CONFIGURACIÓN dataset.yaml
# ============================================================================
def create_dataset_yaml():
    source_yaml = BASE_DATASET_PATH / 'data.yaml'
    if not source_yaml.is_file():
        raise FileNotFoundError(f'No se encontró la configuración Roboflow: {source_yaml}')

    with source_yaml.open(encoding='utf-8') as file:
        source_config = yaml.safe_load(file)
    if not isinstance(source_config, dict):
        raise ValueError(f'Configuración YAML inválida: {source_yaml}')

    source_names = source_config.get('names')
    if isinstance(source_names, dict):
        try:
            ordered_keys = sorted(source_names, key=lambda key: int(key))
        except (TypeError, ValueError) as exc:
            raise ValueError(f'Los IDs de clase en {source_yaml} deben ser numéricos.') from exc
        class_names = [str(source_names[key]) for key in ordered_keys]
    elif isinstance(source_names, list):
        class_names = [str(name) for name in source_names]
    else:
        raise ValueError(f'{source_yaml} debe definir "names" como lista o diccionario.')
    if not class_names:
        raise ValueError(f'{source_yaml} no contiene clases.')

    declared_count = source_config.get('nc')
    if declared_count is not None and declared_count != len(class_names):
        raise ValueError(
            f'{source_yaml} declara nc={declared_count}, pero names contiene '
            f'{len(class_names)} clases.'
        )

    class_counts = [0] * len(class_names)
    for split in ('train', 'valid'):
        images_dir = BASE_DATASET_PATH / split / 'images'
        labels_dir = BASE_DATASET_PATH / split / 'labels'
        if not images_dir.is_dir() or not labels_dir.is_dir():
            raise FileNotFoundError(
                f'Se esperaban las carpetas {images_dir} y {labels_dir}.'
            )
        if not any(path.is_file() for path in images_dir.iterdir()):
            raise ValueError(f'No hay imágenes en {images_dir}.')

        for label_path in labels_dir.glob('*.txt'):
            for line_number, line in enumerate(
                label_path.read_text(encoding='utf-8').splitlines(), start=1
            ):
                fields = line.split()
                if not fields:
                    continue
                try:
                    class_id = int(fields[0])
                except ValueError as exc:
                    raise ValueError(
                        f'ID de clase inválido en {label_path}:{line_number}.'
                    ) from exc
                if not 0 <= class_id < len(class_names):
                    raise ValueError(
                        f'Clase {class_id} fuera de rango en {label_path}:{line_number}; '
                        f'el dataset define {len(class_names)} clases.'
                    )
                class_counts[class_id] += 1

    missing_classes = [
        name for name, count in zip(class_names, class_counts) if count == 0
    ]
    if missing_classes:
        print(
            'Aviso: estas clases están declaradas pero no tienen etiquetas en '
            f'train/valid: {", ".join(missing_classes)}'
        )

    data_config = {
        'path': str(BASE_DATASET_PATH.resolve()),
        'train': 'train/images',
        'val': 'valid/images',
        'nc': len(class_names),
        'names': {i: name for i, name in enumerate(class_names)},
    }

    yaml_path = BASE_DATASET_PATH / 'yolo_ocr_train.yaml'
    with yaml_path.open('w', encoding='utf-8') as file:
        yaml.safe_dump(data_config, file, default_flow_style=False, sort_keys=False)

    return str(yaml_path)

# ============================================================================
# 3. FUNCIÓN PRINCIPAL DE ENTRENAMIENTO
# ============================================================================
def main():
    print("Preparando archivo de configuración...")
    # Usa los splits train/valid y los nombres de clase de la descarga Roboflow.
    yaml_path = create_dataset_yaml()
    
    print("\n🚀 Cargando modelo base YOLOv8n...")
    model = YOLO(str(PROJECT_ROOT / 'yolov8n.pt'))
    
    print("\n🏋️ Iniciando entrenamiento YOLO OCR...")
    results = model.train(
        data=yaml_path,
        epochs=100,
        
        # CRÍTICO: Subimos a 640 para captar las letras pequeñas a 1 metro de distancia
        imgsz=640, 
        
        # Si tienes error de memoria (Out of Memory) en tu GPU, baja esto a 8 o 4
        batch=16,          
        
        name='char_detector_combinado_v1',
        project=PROJECT_SAVE_PATH,
        patience=20,
        
        # --- MAGIA PARA TEXTO ---
        mosaic=0.0,        # Desactivado: no cortar letras
        mixup=0.0,         
        copy_paste=0.0,    
        degrees=2.0,       # Rotaciones muy leves
        translate=0.05,    
        scale=0.2,         
        fliplr=0.0,        # PROHIBIDO voltear
        flipud=0.0         
    )
    
    print("\n✅ Entrenamiento completado.")
    print(f"Mejores pesos guardados en: {results.save_dir}/weights/best.pt")

if __name__ == '__main__':
    main()