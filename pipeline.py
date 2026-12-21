# pipeline.py

import sys
from pathlib import Path
from datetime import datetime
import shutil
import time
import logging
import re
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import cv2
import numpy as np
import torch

# --- Configuración ---
IMAGE_PATH = "test/75cm1.jpg"
YOLO_WEIGHTS = "runs/yolo_barcode/best.pt"
CHAR_YOLO_WEIGHTS = "runs/char_detector/best.pt"
FSRCNN_WEIGHTS_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "super_resolution"
    / "FSRCNN_x2.pb"
)
OUTPUT_DIR = "test_cascade_out"
PROCESSED_FRAMES_DIR = Path(OUTPUT_DIR) / "processed_frames"
DEVICE = "cpu"  # Usamos CPU por ahora
PROCESS_VIDEO = True
SAVE_VIDEO_CROPS = True
VIDEO_PATH = "test/60.mp4"
VIDEO_OUTPUT_PATH = "test/Video_resultado.mp4"
PROCESS_EVERY_N_FRAMES = 20
MIN_DECODED_LENGTH = 7
LOGGER = logging.getLogger(__name__)
_VIDEO_CROP_COUNTER = 0
_DECODER_EXECUTOR = ThreadPoolExecutor(max_workers=1)
_OCR_EXECUTOR = ThreadPoolExecutor(max_workers=1)

sys.path.insert(0, "modules")

# Importamos solo lo que necesitamos ahora
from yolo_barcode import YOLOv8BarcodeDetector 
from barcode_decoder import BarcodeDecoder
from yolo_ocr import SwinCharOCRDecoder

def _sync_device():
    if DEVICE != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()

# ===========================================================================
# UTILIDADES DE VISUALIZACIÓN
# ===========================================================================
def draw_detections(image, detections, title="YOLO: detectados"):
    """
    Dibuja las cajas detectadas por YOLO (verde).
    """
    viz = image.copy()
    for r in detections:
        x1, y1, x2, y2 = [int(v) for v in r["box"]]
        cv2.rectangle(viz, (x1, y1), (x2, y2), (0, 200, 0), 5)
        cv2.putText(
            viz, f"{r['score']:.2f}", (x1, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 0), 1,
        )
    return add_title(viz, f"{title} ({len(detections)})")

def draw_decoded(image, decoded):
    """
    Dibuja las cajas con el texto decodificado. Verde = OK, Rojo = Falló.
    """
    viz = image.copy()
    for r in decoded:
        x1, y1, x2, y2 = [int(v) for v in r["source_box"]]
        ok = r["decoded"] is not None
        color = (0, 255, 0) if ok else (0, 0, 200)
        label = r["decoded"] if ok else "no decode"

        cv2.rectangle(viz, (x1, y1), (x2, y2), color, 5)
        font_scale = 1.6
        font_thickness = 4
        (tw, th), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )
        cv2.rectangle(
            viz,
            (x1, y1 - th - 20),
            (x1 + tw + 16, y1),
            color,
            -1,
        )
        cv2.putText(
            viz, label, (x1 + 4, y1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thickness,
        )
        
    return add_title(
        viz, f"Decodificadas ({sum(1 for r in decoded if r['decoded'])})"
    )

def add_title(img, text):
    bar = np.zeros((30, img.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return np.vstack([bar, img])


def _report_background_failure(future, task_name):
    if future.cancelled():
        return

    error = future.exception()
    if error is not None:
        LOGGER.error(
            "La tarea paralela %s falló después de finalizar el crop.",
            task_name,
            exc_info=(type(error), error, error.__traceback__),
        )


def _normalize_decoded_text(text):
    if not isinstance(text, str):
        return None

    normalized = re.sub(r"[^A-Z0-9]", "", text.upper())
    return normalized if normalized else None


def _is_valid_decoded_text(text):
    normalized_text = _normalize_decoded_text(text)

    return (
        normalized_text is not None
        and len(normalized_text) >= MIN_DECODED_LENGTH
    )


class TextStabilizer:
    """Mantiene el resultado más consistente para cada código entre frames."""

    def __init__(self, max_history=7, max_age=3):
        self.tracks = []
        self.max_history = max_history
        self.max_age = max_age

    @staticmethod
    def _box_iou(box_a, box_b):
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        xx1 = max(ax1, bx1)
        yy1 = max(ay1, by1)
        xx2 = min(ax2, bx2)
        yy2 = min(ay2, by2)
        intersection = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - intersection
        return intersection / union if union > 0 else 0.0

    @staticmethod
    def _levenshtein(a, b):
        if len(a) < len(b):
            a, b = b, a
        previous = list(range(len(b) + 1))
        for i, char_a in enumerate(a, start=1):
            current = [i]
            for j, char_b in enumerate(b, start=1):
                current.append(
                    min(
                        current[-1] + 1,
                        previous[j] + 1,
                        previous[j - 1] + (char_a != char_b),
                    )
                )
            previous = current
        return previous[-1]

    def _consensus(self, candidates):
        unique = list(dict.fromkeys(candidates))
        if len(unique) == 1:
            return unique[0]

        # Si una lectura difiere de otra únicamente por un carácter omitido,
        # conservar la lectura más larga. Esto corrige casos frecuentes como
        # "cdscan641" frente a "cdscan6941" o "cdpac13355" frente a
        # "cdpack13355".
        longest = max(unique, key=len)
        if all(
            abs(len(longest) - len(other)) <= 1
            and self._levenshtein(longest, other) == abs(len(longest) - len(other))
            for other in unique
        ):
            return longest

        best_text = candidates[-1]
        best_score = None
        for text in unique:
            score = sum(self._levenshtein(text, other) for other in candidates)
            if best_score is None or score < best_score:
                best_score = score
                best_text = text
            elif score == best_score and len(text) > len(best_text):
                best_text = text
        return best_text

    def stabilize(self, decoded_items):
        for track in self.tracks:
            track["age"] += 1

        stable_items = []
        for item in decoded_items:
            box = item["source_box"]
            text = item["decoded"]

            matched_track = None
            best_iou = 0.0
            for track in self.tracks:
                iou = self._box_iou(box, track["box"])
                if iou > best_iou:
                    best_iou = iou
                    matched_track = track

            if best_iou < 0.35:
                matched_track = {
                    "box": box,
                    "history": [],
                    "age": 0,
                }
                self.tracks.append(matched_track)
            else:
                matched_track["box"] = box
                matched_track["age"] = 0

            if text:
                normalized_text = _normalize_decoded_text(text)
                if normalized_text and len(normalized_text) >= MIN_DECODED_LENGTH:
                    matched_track["history"].append(normalized_text)
                matched_track["history"] = matched_track["history"][-self.max_history:]

            stable_items.append({
                "source_box": box,
                "decoded": self._consensus(matched_track["history"])
                if matched_track["history"] else None,
            })

        self.tracks = [
            track for track in self.tracks
            if track["age"] <= self.max_age
        ]
        return stable_items


class FsrcnnCropSuperResolver:
    def __init__(self, model_path):
        if not hasattr(cv2, "dnn_superres"):
            raise RuntimeError(
                "OpenCV DNN Super Resolution no está disponible; "
                "se requiere opencv-contrib-python."
            )
        if not model_path.is_file():
            raise FileNotFoundError(
                f"No se encontró el modelo FSRCNN: {model_path}"
            )

        self.model = cv2.dnn_superres.DnnSuperResImpl_create()
        self.model.readModel(str(model_path))
        self.model.setModel("fsrcnn", 2)

    def upscale_x2(self, crop):
        if crop is None or crop.size == 0:
            raise ValueError("No se puede superresolver un crop vacío.")

        return self.model.upsample(np.ascontiguousarray(crop))


def _decode_crop_race(
    crop,
    decoder,
    ocr_fallback,
    super_resolver,
    index,
    color,
    save_video_crops=SAVE_VIDEO_CROPS,
):
    crop_superresolved = super_resolver.upscale_x2(crop)

    if color == "Verde":
        decoder_future = _DECODER_EXECUTOR.submit(
            decoder.decode, crop_superresolved, i=index
        )
        hits, _ = decoder_future.result()
        for hit in hits:
            normalized_text = _normalize_decoded_text(hit["data"])
            if _is_valid_decoded_text(normalized_text):
                return normalized_text, "decoder", True
        return None, None, True

    decoder_future = _DECODER_EXECUTOR.submit(
        decoder.decode, crop_superresolved, i=index
    )
    if save_video_crops:
        _save_video_crop(crop_superresolved)
    ocr_future = _OCR_EXECUTOR.submit(
        ocr_fallback.process_barcode_region,
        image=crop_superresolved,
    )
    futures = {decoder_future: "decoder", ocr_future: "YOLO-OCR"}

    try:
        while futures:
            completed, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in completed:
                task_name = futures.pop(future)
                result = future.result()

                if task_name == "decoder":
                    hits, _ = result
                    for hit in hits:
                        normalized_text = _normalize_decoded_text(hit["data"])
                        if _is_valid_decoded_text(normalized_text):
                            return normalized_text, task_name, False
                elif result:
                    normalized_text = _normalize_decoded_text(result["texto"])
                    if _is_valid_decoded_text(normalized_text):
                        return normalized_text, task_name, False

        return None, None, False
    finally:
        for future, task_name in futures.items():
            if not future.cancel():
                future.add_done_callback(
                    lambda completed, name=task_name: _report_background_failure(
                        completed, name
                    )
                )


def _save_video_crop(crop):
    global _VIDEO_CROP_COUNTER

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    crop_path = output_dir / f"crop_{timestamp}_{_VIDEO_CROP_COUNTER:06d}.jpg"
    while crop_path.exists():
        _VIDEO_CROP_COUNTER += 1
        crop_path = output_dir / f"crop_{timestamp}_{_VIDEO_CROP_COUNTER:06d}.jpg"

    if not cv2.imwrite(str(crop_path), crop):
        raise OSError(f"No se pudo guardar el recorte del video: {crop_path}")
    _VIDEO_CROP_COUNTER += 1


# ===========================================================================
# LÓGICA DE PROCESAMIENTO (Compartida entre imagen y video)
# ===========================================================================
def process_and_decode(
    img,
    detector,
    decoder,
    ocr_fallback,
    super_resolver,
    tile_size=1024,
    save_video_crops=SAVE_VIDEO_CROPS,
):
    """
    Recibe una imagen, corre YOLO, recorta y decodifica/OCR.
    """
    pipeline_start = time.perf_counter()
    #PROCESSED_FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    #frame_path = PROCESSED_FRAMES_DIR / f"frame_{time.time_ns()}.jpg"
    #if not cv2.imwrite(str(frame_path), img):
    #    raise OSError(f"No se pudo guardar el frame procesado: {frame_path}")

    h_orig, w_orig = img.shape[:2]

    # Reducir la imagen 4K para que YOLO para acelerar el proceso
    MAX_DIM = 640
    scale = 1.0
    if max(h_orig, w_orig) > MAX_DIM:
        scale = MAX_DIM / max(h_orig, w_orig)
        new_w, new_h = int(w_orig * scale), int(h_orig * scale)
        img_proc = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        #print(f"📸 Imagen reducida de {w_orig}x{h_orig} a {new_w}x{new_h} para YOLO.")
    else:
        img_proc = img

    # 1. Detección con YOLO
    stage1_start = time.perf_counter()
    detections = detector.detect(img_proc, tile_size=640)
    _sync_device()
    print(f"Tiempo detección YOLO: {time.perf_counter() - stage1_start:.2f} s")

    # Las coordenadas devueltas por YOLO corresponden a img_proc.
    # Convertirlas a la resolución original antes de mostrar o guardar cajas
    # sobre la imagen 4K.
    detections_original = [
        {
            "box": [v / scale for v in r["box"]],
            "score": r["score"],
        }
        for r in detections
    ]
    #print(f"Códigos detectados: {len(detections_original)}")
    #for i, r in enumerate(detections_original):
    #    print(f"  [{i}] box={[round(v) for v in r['box']]} yolo={r['score']:.3f}")

    # 2. Decodificación y OCR
    print("\n--- Iniciando Decodificación/OCR ---")
    decoded = []
    n_ok = 0
    
    stage2_start = time.perf_counter()
    for i, r in enumerate(detections):
        #Dividimos por 'scale' para volver a las coordenadas originales
        x1 = r["box"][0] / scale
        y1 = r["box"][1] / scale
        x2 = r["box"][2] / scale
        y2 = r["box"][3] / scale
        
        # Margen cero
        margin_x = int((x2 - x1) * 0.0)
        margin_y = int((y2 - y1) * 0.0)
        
        exp_x1 = max(0, int(x1))
        exp_y1 = max(0, int(y1))
        exp_x2 = min(w_orig, int(x2))
        exp_y2 = min(h_orig, int(y2))

        crop_hires = img[exp_y1:exp_y2, exp_x1:exp_x2]
        color = decoder.detectar_color_codigo(crop_hires)
        decoded_text, decoder_name, ocr_skipped = _decode_crop_race(
            crop_hires,
            decoder,
            ocr_fallback,
            super_resolver,
            i,
            color,
            SAVE_VIDEO_CROPS,
        )

        if decoded_text:
            n_ok += 1
            # print(f"✓ Código decodificado con {decoder_name}: {decoded_text!r}")

        decoded.append({
            "source_box":  [x1, y1, x2, y2],
            "decoded": decoded_text,
        })

    _sync_device()
    print(f"Tiempo decodificación/OCR: {time.perf_counter() - stage2_start:.2f} s")
    #print(f"Decodificados exitosamente: {n_ok}/{len(decoded)}")
    
    elapsed = time.perf_counter() - pipeline_start
    print(f"Tiempo TOTAL del frame: {elapsed:.2f} s\n")
    
    return detections_original, decoded, n_ok

# ===========================================================================
# MAIN: Imagen
# ===========================================================================
def main_image():
    shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(IMAGE_PATH)
    if img is None:
        raise FileNotFoundError(IMAGE_PATH)

    h, w = img.shape[:2]
    print(f"Imagen: {IMAGE_PATH} ({w}×{h})")

    # 1. Cargar Modelos
    print(f"\n[1/3] Cargando Detector YOLO: {YOLO_WEIGHTS}")
    detector = YOLOv8BarcodeDetector(
        model_path=YOLO_WEIGHTS,
        conf_thresh=0.25,
        iou_thresh=0.30,
        device=DEVICE,
    )

    print("\n[2/3] Cargando decodificador ZXing")
    decoder = BarcodeDecoder(min_crop_size=200, upscale_factor=3.0, quiet_zone_ratio=0.30)

    print("\n[3/3] Cargando OCR (Fallback)")
    ocr_fallback = SwinCharOCRDecoder(char_yolo_path=CHAR_YOLO_WEIGHTS, use_gpu=False)

    print("\n[4/4] Cargando superresolución FSRCNN x2 para los crops OCR")
    super_resolver = FsrcnnCropSuperResolver(FSRCNN_WEIGHTS_PATH)

    # 2. Warmup (Calentamiento)
    print("\nCalentando modelos (ignorar el tiempo de este paso)...")
    dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
    detector.detect(dummy_img, tile_size=640) 
    print("Modelos listos.")

    # 3. Ejecutar Pipeline
    print("\n" + "=" * 60)
    print("EJECUTANDO PIPELINE")
    print("=" * 60)
    
    detections, decoded, n_ok = process_and_decode(
        img, detector, decoder, ocr_fallback, super_resolver, save_video_crops=SAVE_VIDEO_CROPS
    )

    # 4. Guardar imágenes finales
    final_img = draw_decoded(img, decoded)
    cv2.imwrite(str(output_dir / "resultado_final.png"), final_img)
    print(f"Imagen con resultados guardada en: {output_dir / 'resultado_final.png'}")

# ===========================================================================
# MAIN: Video
# ===========================================================================
def main_video():
    capture = cv2.VideoCapture(VIDEO_PATH)
    if not capture.isOpened():
        raise FileNotFoundError(f"No se pudo abrir el video: {VIDEO_PATH}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 30.0

    output_path = Path(VIDEO_OUTPUT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    frame_count = 0

    # Cargar modelos
    print("Cargando modelos para procesar el video...")
    detector = YOLOv8BarcodeDetector(YOLO_WEIGHTS, device=DEVICE)
    decoder = BarcodeDecoder(min_crop_size=200, upscale_factor=3.0, quiet_zone_ratio=0.30)
    ocr_fallback = SwinCharOCRDecoder(char_yolo_path=CHAR_YOLO_WEIGHTS, use_gpu=False)
    super_resolver = FsrcnnCropSuperResolver(FSRCNN_WEIGHTS_PATH)

    window_name = "Pipeline en vivo (q para salir)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 670, 700)
    last_decoded = []
    stabilizer = TextStabilizer()

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            frame_number = frame_count + 1

            if (frame_number - 1) % PROCESS_EVERY_N_FRAMES == 0:
                _, decoded, _ = process_and_decode(
                    frame,
                    detector,
                    decoder,
                    ocr_fallback,
                    super_resolver,
                    save_video_crops=SAVE_VIDEO_CROPS,
                )
                last_decoded = stabilizer.stabilize(decoded)
                frame_texts = [
                    item["decoded"] if item["decoded"] else "no decode"
                    for item in last_decoded
                ]
                print(f"Frame {frame_number}: {frame_texts}")
            composite = draw_decoded(frame, last_decoded)

            # Ajustar tamaño para el visor
            frame_h, frame_w = composite.shape[:2]
            scale = min(570 / frame_w, 600 / frame_h)
            display_frame = cv2.resize(composite, (int(frame_w * scale), int(frame_h * scale)))
            
            # Guardar en video
            if writer is None:
                writer = cv2.VideoWriter(
                    str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, 
                    (frame_w, frame_h)
                )
            writer.write(composite)
            frame_count += 1

            cv2.imshow(window_name, display_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        capture.release()
        if writer: writer.release()
        cv2.destroyAllWindows()

    print(f"\nVideo guardado en: {output_path}")

def main():
    if PROCESS_VIDEO:
        main_video()
    else:
        main_image()

if __name__ == "__main__":
    main()