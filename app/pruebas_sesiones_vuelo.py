"""Registra una sesión y genera su evaluación Markdown al terminar el vuelo."""

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from threading import Event, Thread

import numpy as np

from config import DATA_DIR


APP_DIR = Path(__file__).resolve().parent
SESSIONS_DIR = Path(DATA_DIR) / "sesiones_vuelo"
DEFAULT_REPORT = (
    Path(DATA_DIR) / "estadisticas" / "reporte_pruebas_sesiones_vuelo.md"
)
CLASSIC_VARIANTS = (
    "hog", "lbp", "hsv", "hog+lbp", "hog+hsv", "lbp+hsv", "hog+lbp+hsv"
)
SESSION_VARIANTS = (
    "osnet_x1_0",
    "osnet_x1_0+voto",
    "repvit_m1_0",
    "efficientformerv2_s0",
    "fastvit_t8",
    "swiftformer_xs",
    *CLASSIC_VARIANTS,
    "osnet_x1_0+hog+lbp+hsv@0.5",
    "osnet_x1_0+hog+lbp+hsv@0.7",
)
FUSION_SCORE_NAMES = {
    "osnet_x1_0+hog+lbp+hsv@0.5":
        "osnet_x1_0 + hog+lbp+hsv (α=0.5)",
    "osnet_x1_0+hog+lbp+hsv@0.7":
        "osnet_x1_0 + hog+lbp+hsv (α=0.7)",
}
FLIGHT_TARGETS = [
    ("Detección mAP@0.5 (%)", ">85", ">90", "anotaciones de cajas"),
    ("Re-ID Rank-1 / Top-1 en vivo (%)", ">82", ">88", "etiquetas de identidad"),
    ("Re-ID Rank-5 / Top-5 en vivo (%)", ">90", ">95", "etiquetas de identidad"),
    ("Re-ID mAP (MRR en vivo ×100)", ">72", ">80", "etiquetas de identidad"),
    ("F1-score (umbral óptimo)", ">0.8", ">0.87", "etiquetas known/unknown"),
    ("Mejora vs modelo profundo solo (pp)", ">4", ">7", "etiquetas y otra variante"),
    ("FPS del pipeline", ">15", ">25", "telemetría del pipeline"),
    ("Latencia de procesamiento por frame (ms)", "<100", "<50", "telemetría del pipeline"),
    ("Memoria GPU pico (GB)", "<6", "<4", "telemetría GPU"),
    ("Pérdida de frames (%)", "<10", "<5", "telemetría de lectura"),
    ("Estabilidad del pipeline (%)", ">90", ">95", "telemetría de lectura"),
    ("Cross-domain webcam→dron: Top-1 (%)", ">60", ">70", "dominio de captura etiquetado"),
    ("p-value (McNemar)", "<0.05", "<0.01", "etiquetas pareadas"),
]


def parse_optional_float(value):
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def percentile(values, percent):
    clean = [float(value) for value in values if is_number(value)]
    return float(np.percentile(clean, percent)) if clean else None


def is_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def formatted(value, digits=2):
    return "N/D" if value is None else f"{value:.{digits}f}"


def ratio(numerator, denominator, scale=1.0):
    return numerator / denominator * scale if denominator else None


class FlightSessionRecorder:
    """Captura métricas y eventos del detector para análisis post-vuelo."""

    def __init__(self, source, source_fps, device, model_name="osnet_x1_0"):
        self.session_id = datetime.now().astimezone().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
        self.session_dir = SESSIONS_DIR / self.session_id
        self.crops_dir = self.session_dir / "crops"
        self.crops_dir.mkdir(parents=True, exist_ok=False)
        self.started_at = datetime.now().astimezone()
        self.started_clock = time.perf_counter()
        self.source = str(source)
        self.source_fps = source_fps if is_number(source_fps) and source_fps > 0 else 30.0
        self.device = str(device)
        self.model_name = model_name
        self.frames = []
        self.events = []
        self.tracks = {}
        self.track_identity_history = defaultdict(list)
        self.timings_ms = defaultdict(list)
        self.resource_samples = []
        self.read_attempts = 0
        self.read_failures = 0
        self.late_frames = 0
        self.reconnections = 0
        self._last_resource_sample = 0.0
        self._stop_resource_monitor = Event()
        self.resource_errors = []
        self._process = None
        try:
            import psutil

            self._process = psutil.Process(os.getpid())
        except ImportError:
            self._process = None
        self._nvidia_smi = shutil.which("nvidia-smi")
        self.video_enabled = os.environ.get(
            "DRONE_RECORD_SESSION_VIDEO", "0"
        ) == "1"
        self.video_writer = None
        self.video_path = self.session_dir / "flight.mp4"
        self.video_error = None
        self._resource_thread = None
        if self._nvidia_smi:
            self._resource_thread = Thread(
                target=self._monitor_gpu,
                name=f"gpu-monitor-{self.session_id}",
                daemon=True,
            )
            self._resource_thread.start()

    def add_timing(self, name, elapsed_seconds):
        self.timings_ms[name].append(max(0.0, elapsed_seconds * 1000))

    def record_read(self, succeeded, elapsed_seconds):
        self.read_attempts += 1
        self.add_timing("lectura", elapsed_seconds)
        if not succeeded:
            self.read_failures += 1

    def record_reconnection(self):
        self.reconnections += 1

    def record_video_frame(self, frame):
        if not self.video_enabled:
            return
        import cv2

        if self.video_writer is None:
            height, width = frame.shape[:2]
            codec = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                str(self.video_path),
                codec,
                self.source_fps,
                (width, height),
            )
            if not writer.isOpened():
                writer.release()
                self.video_enabled = False
                self.video_error = (
                    "OpenCV no pudo inicializar MP4V para grabar el video del vuelo."
                )
                raise RuntimeError(self.video_error)
            self.video_writer = writer
        self.video_writer.write(frame)

    def record_event(self, track, crop, identity, confidence, frame_number):
        event_number = len(self.events) + 1
        event_id = f"{self.session_id}-{event_number:06d}"
        crop_name = f"{event_id}.jpg"
        crop_path = self.crops_dir / crop_name
        if not cv2_imwrite(str(crop_path), crop):
            raise OSError(f"No se pudo guardar el recorte de Re-ID: {crop_path}")
        bbox = [int(value) for value in track.get_smoothed_bbox()]
        self.track_identity_history[str(track.track_id)].append(
            str(track.current_identity)
        )
        self.events.append({
            "event_id": event_id,
            "timestamp": datetime.now().astimezone().isoformat(),
            "elapsed_seconds": time.perf_counter() - self.started_clock,
            "frame_number": int(frame_number),
            "track_id": int(track.track_id),
            "bbox": bbox,
            "identity": str(identity),
            "track_identity": str(track.current_identity),
            "confidence": float(confidence),
            "crop": str(Path("crops") / crop_name),
        })

    def record_frame(self, frame_number, detections, tracks, frame_shape):
        elapsed = time.perf_counter() - self.started_clock
        detection_rows = [
            {
                "bbox": [int(value) for value in bbox],
                "confidence": float(confidence),
            }
            for bbox, confidence in detections
        ]
        active_tracks = []
        for track in tracks:
            key = str(track.track_id)
            state = self.tracks.setdefault(key, {
                "track_id": int(track.track_id),
                "first_frame": int(frame_number),
                "last_frame": int(frame_number),
                "first_elapsed_seconds": elapsed,
                "last_elapsed_seconds": elapsed,
                "confirmed": False,
                "identities": [],
            })
            state["last_frame"] = int(frame_number)
            if track.age == 0:
                state["last_elapsed_seconds"] = elapsed
            state["confirmed"] = state["confirmed"] or track.is_confirmed()
            state["identities"] = list(dict.fromkeys(
                str(identity) for identity in track.identities
            ))
            if track.is_confirmed() and track.age < 15:
                active_tracks.append({
                    "track_id": int(track.track_id),
                    "identity": str(track.current_identity),
                    "confidence": float(track.current_confidence),
                    "bbox": [int(value) for value in track.get_smoothed_bbox()],
                })
        self.frames.append({
            "frame_number": int(frame_number),
            "elapsed_seconds": elapsed,
            "width": int(frame_shape[1]),
            "height": int(frame_shape[0]),
            "detections": detection_rows,
            "active_tracks": active_tracks,
        })
        self._sample_resources(elapsed)

    def record_pipeline_frame(self, elapsed_seconds):
        self.add_timing("pipeline", elapsed_seconds)
        if elapsed_seconds * 1000 > 1000.0 / self.source_fps:
            self.late_frames += 1

    def _sample_resources(self, elapsed):
        if elapsed - self._last_resource_sample < 1.0:
            return
        self._last_resource_sample = elapsed
        sample = {"elapsed_seconds": elapsed}
        if self._process is not None:
            sample["ram_gb"] = self._process.memory_info().rss / (1024 ** 3)
        try:
            import torch

            if self.device.startswith("cuda") and torch.cuda.is_available():
                sample["gpu_memory_gb"] = (
                    torch.cuda.max_memory_allocated() / (1024 ** 3)
                )
        except ImportError:
            pass
        self.resource_samples.append(sample)

    def _monitor_gpu(self):
        while not self._stop_resource_monitor.wait(5.0):
            try:
                completed = subprocess.run(
                    [
                        self._nvidia_smi,
                        "--query-gpu=utilization.gpu,temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=2,
                    check=False,
                )
                if completed.returncode != 0 or not completed.stdout.strip():
                    self.resource_errors.append(
                        completed.stderr.strip() or "nvidia-smi sin datos."
                    )
                    continue
                values = completed.stdout.strip().splitlines()[0].split(",")
                if len(values) >= 2:
                    self.resource_samples.append({
                        "elapsed_seconds": time.perf_counter() - self.started_clock,
                        "gpu_util_percent": parse_optional_float(values[0]),
                        "gpu_temp_c": parse_optional_float(values[1]),
                    })
            except (OSError, subprocess.TimeoutExpired) as error:
                self.resource_errors.append(
                    f"{type(error).__name__}: {error}"
                )

    def finalize(self, total_frames, input_shape=None):
        self._stop_resource_monitor.set()
        if self._resource_thread:
            self._resource_thread.join(timeout=2)
        if self.video_writer is not None:
            self.video_writer.release()
        ended_at = datetime.now().astimezone()
        duration = max(time.perf_counter() - self.started_clock, 1e-9)
        for state in self.tracks.values():
            state["duration_seconds"] = max(
                0.0,
                state["last_elapsed_seconds"] - state["first_elapsed_seconds"],
            )
            state["identities"] = self.track_identity_history.get(
                str(state["track_id"]), state["identities"]
            )
        altitude = parse_optional_float(os.environ.get("DRONE_FLIGHT_HEIGHT_M"))
        try:
            import torch

            gpu_name = (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available() and self.device.startswith("cuda")
                else "CPU"
            )
            gpu_memory_gb = (
                torch.cuda.max_memory_allocated() / (1024 ** 3)
                if torch.cuda.is_available() and self.device.startswith("cuda")
                else None
            )
        except ImportError:
            gpu_name = "N/D"
            gpu_memory_gb = None
        ram_values = [
            sample["ram_gb"] for sample in self.resource_samples
            if is_number(sample.get("ram_gb"))
        ]
        gpu_util_values = [
            sample["gpu_util_percent"] for sample in self.resource_samples
            if is_number(sample.get("gpu_util_percent"))
        ]
        gpu_temp_values = [
            sample["gpu_temp_c"] for sample in self.resource_samples
            if is_number(sample.get("gpu_temp_c"))
        ]
        metadata = {
            "schema_version": 1,
            "session": {
                "session_id": self.session_id,
                "start_time": self.started_at.isoformat(),
                "end_time": ended_at.isoformat(),
                "duration_seconds": duration,
                "mode": "completo",
                "model": self.model_name,
                "equipment": gpu_name,
                "device": self.device,
                "source": self.source,
                "source_fps": self.source_fps,
                "altitude_m": altitude,
                "frames": int(total_frames),
                "resolution": list(input_shape) if input_shape else None,
                "video_recorded": bool(self.video_writer is not None),
            },
            "telemetry": {
                "read_attempts": self.read_attempts,
                "read_failures": self.read_failures,
                "late_frames": self.late_frames,
                "reconnections": self.reconnections,
                "timings_ms": dict(self.timings_ms),
                "gpu_memory_peak_gb": gpu_memory_gb,
                "ram_peak_gb": max(ram_values) if ram_values else None,
                "gpu_util_mean_percent": (
                    float(np.mean(gpu_util_values)) if gpu_util_values else None
                ),
                "gpu_temp_max_c": max(gpu_temp_values) if gpu_temp_values else None,
                "resource_sampling": (
                    "psutil + nvidia-smi when available; missing sensors reported N/D"
                ),
                "resource_errors": self.resource_errors,
            },
            "frames": self.frames,
            "tracks": list(self.tracks.values()),
            "events": self.events,
            "artifacts": {
                "labels_csv": "labels.csv",
                "boxes_annotations_csv": "boxes_annotations.csv",
                "video": (
                    str(Path("flight.mp4")) if self.video_writer is not None else None
                ),
                "video_error": self.video_error,
            },
        }
        session_json = self.session_dir / "session.json"
        session_json.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        self._create_annotation_templates()
        return session_json

    def _create_annotation_templates(self):
        labels_path = self.session_dir / "labels.csv"
        if not labels_path.exists():
            with labels_path.open("w", newline="", encoding="utf-8-sig") as file:
                writer = csv.writer(file)
                writer.writerow(["event_id", "identity", "domain"])
                writer.writerows(
                    [event["event_id"], "", "dron"] for event in self.events
                )
        boxes_path = self.session_dir / "boxes_annotations.csv"
        if not boxes_path.exists():
            with boxes_path.open("w", newline="", encoding="utf-8-sig") as file:
                writer = csv.writer(file)
                writer.writerow(["frame_number", "ground_truth_boxes_json"])
                writer.writerows(
                    [frame["frame_number"], ""]
                    for frame in self.frames
                )


def cv2_imwrite(path, image):
    import cv2

    return cv2.imwrite(path, image)


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_identity_labels(session_dir):
    path = session_dir / "labels.csv"
    if not path.is_file():
        return {}, {}
    labels = {}
    domains = {}
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            event_id = (row.get("event_id") or "").strip()
            identity = (row.get("identity") or "").strip()
            if event_id and identity:
                labels[event_id] = identity
                domains[event_id] = (row.get("domain") or "dron").strip().lower()
    return labels, domains


def normalize_identity(value):
    return "".join(character for character in value.casefold() if character.isalnum())


def top_identity(scores):
    if not scores:
        return None
    return max(scores.items(), key=lambda item: item[1])[0]


def session_predictions(session_dir, session):
    cache_path = session_dir / "variant_scores.json"
    if cache_path.is_file():
        return load_json(cache_path), None
    events = session.get("events", [])
    crops = [
        (event["event_id"], session_dir / event["crop"])
        for event in events if event.get("crop")
    ]
    if not crops:
        return {}, "La sesión no contiene recortes de Re-ID."
    try:
        from pruebas_extractores_clasicos import predict_session_crops

        predictions, _ = predict_session_crops(crops)
    except Exception as error:
        return {}, f"{type(error).__name__}: {error}"
    score_rows = {
        entry["event_id"]: entry["scores"] for entry in predictions
    }
    cache_path.write_text(
        json.dumps(score_rows, ensure_ascii=False),
        encoding="utf-8",
    )
    return score_rows, None


def create_variant_labels(events, score_rows):
    labels_by_event = {}
    for event in events:
        event_id = event["event_id"]
        variant_scores = score_rows.get(event_id, {})
        event_labels = {}
        event_labels["osnet_x1_0"] = normalize_identity(
            event.get("identity", "N/D")
        )
        event_labels["osnet_x1_0+voto"] = normalize_identity(
            event.get("track_identity", event.get("identity", "N/D"))
        )
        for name in SESSION_VARIANTS:
            if name in event_labels:
                continue
            score_name = FUSION_SCORE_NAMES.get(name, name)
            event_labels[name] = top_identity(variant_scores.get(score_name, {}))
        labels_by_event[event_id] = event_labels
    return labels_by_event


def reid_metrics(events, score_rows, identity_labels, labels_by_event):
    if not events:
        return {}
    event_by_id = {event["event_id"]: event for event in events}
    known_event_ids = [
        event_id for event_id, truth in identity_labels.items()
        if event_id in event_by_id and normalize_identity(truth) != "desconocido"
    ]
    unknown_event_ids = [
        event_id for event_id, truth in identity_labels.items()
        if event_id in event_by_id and normalize_identity(truth) == "desconocido"
    ]
    metrics = {}
    for variant in SESSION_VARIANTS:
        rank_values = []
        score_values = []
        for event_id in known_event_ids:
            scores = score_rows.get(event_id, {}).get(
                FUSION_SCORE_NAMES.get(variant, variant), {}
            )
            truth = normalize_identity(identity_labels[event_id])
            ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
            matching_rank = next(
                (
                    index for index, (candidate, _) in enumerate(ordered, start=1)
                    if normalize_identity(candidate) == truth
                ),
                None,
            )
            if matching_rank is not None:
                rank_values.append(matching_rank)
            if ordered:
                score_values.append(float(ordered[0][1]))
        unknown_scores = []
        for event_id in unknown_event_ids:
            scores = score_rows.get(event_id, {}).get(
                FUSION_SCORE_NAMES.get(variant, variant), {}
            )
            if scores:
                unknown_scores.append(float(max(scores.values())))
        open_metrics = labeled_open_metrics(score_values, unknown_scores)
        metrics[variant] = {
            "top1": ratio(sum(rank == 1 for rank in rank_values), len(rank_values), 100),
            "top5": ratio(sum(rank <= 5 for rank in rank_values), len(rank_values), 100),
            "mrr": (
                float(np.mean([1 / rank for rank in rank_values]))
                if rank_values else None
            ),
            "known_labeled": len(rank_values),
            **open_metrics,
        }
    return metrics


def labeled_open_metrics(known_scores, unknown_scores):
    if not known_scores or not unknown_scores:
        return {
            "f1": None, "precision": None, "recall": None, "far": None,
            "auc": None, "threshold": None,
        }
    scores = np.asarray(known_scores + unknown_scores, dtype=np.float64)
    truth = np.asarray([1] * len(known_scores) + [0] * len(unknown_scores))
    thresholds = np.unique(scores)
    thresholds = np.concatenate((
        [scores.min() - 1e-9], thresholds, [scores.max() + 1e-9]
    ))
    best_threshold = float(thresholds[0])
    best_f1 = -1.0
    best_values = None
    for threshold in thresholds:
        accepted = scores >= threshold
        tp = int(np.sum((accepted == 1) & (truth == 1)))
        fp = int(np.sum((accepted == 1) & (truth == 0)))
        fn = int(np.sum((accepted == 0) & (truth == 1)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
        if f1 > best_f1 or (f1 == best_f1 and threshold > best_threshold):
            best_f1 = f1
            best_threshold = float(threshold)
            best_values = precision, recall
    auc = (
        float(np.trapezoid(*roc_curve_arrays(truth, scores)))
        if len(np.unique(truth)) == 2 else None
    )
    false_accepts = sum(score >= best_threshold for score in unknown_scores)
    return {
        "f1": best_f1,
        "precision": best_values[0],
        "recall": best_values[1],
        "far": false_accepts / len(unknown_scores),
        "auc": auc,
        "threshold": best_threshold,
    }


def roc_curve_arrays(truth, scores):
    thresholds = np.concatenate((
        [np.inf], np.sort(np.unique(scores))[::-1], [-np.inf]
    ))
    tpr = []
    fpr = []
    positives = np.sum(truth == 1)
    negatives = np.sum(truth == 0)
    for threshold in thresholds:
        predicted = scores >= threshold
        tpr.append(np.sum(predicted & (truth == 1)) / positives)
        fpr.append(np.sum(predicted & (truth == 0)) / negatives)
    order = np.argsort(fpr)
    return np.asarray(fpr)[order], np.asarray(tpr)[order]


def track_stability(events, labels_by_event, identity_labels, duration):
    grouped = defaultdict(list)
    for event in events:
        grouped[event["track_id"]].append(event)
    result = {}
    for variant in SESSION_VARIANTS:
        transitions = switches = runs = event_total = 0
        consistent_percent = []
        correct_to_incorrect = incorrect_to_correct = 0
        for track_events in grouped.values():
            track_events.sort(key=lambda event: event["frame_number"])
            predictions = [
                labels_by_event.get(event["event_id"], {}).get(variant)
                for event in track_events
            ]
            predictions = [prediction for prediction in predictions if prediction]
            event_total += len(predictions)
            transitions += max(0, len(predictions) - 1)
            switches += sum(
                left != right for left, right in zip(predictions, predictions[1:])
            )
            runs += 1 + sum(
                left != right for left, right in zip(predictions, predictions[1:])
            ) if predictions else 0
            if predictions:
                counts = Counter(predictions)
                consistent_percent.append(max(counts.values()) / len(predictions))
            for previous, current in zip(track_events, track_events[1:]):
                previous_truth = identity_labels.get(previous["event_id"])
                current_truth = identity_labels.get(current["event_id"])
                if not previous_truth or not current_truth:
                    continue
                if normalize_identity(previous_truth) == "desconocido" or (
                    normalize_identity(current_truth) == "desconocido"
                ):
                    continue
                previous_prediction = labels_by_event.get(
                    previous["event_id"], {}
                ).get(variant)
                current_prediction = labels_by_event.get(
                    current["event_id"], {}
                ).get(variant)
                if not previous_prediction or not current_prediction:
                    continue
                was_correct = (
                    normalize_identity(previous_prediction)
                    == normalize_identity(previous_truth)
                )
                is_correct = (
                    normalize_identity(current_prediction)
                    == normalize_identity(current_truth)
                )
                correct_to_incorrect += int(was_correct and not is_correct)
                incorrect_to_correct += int(not was_correct and is_correct)
        result[variant] = {
            "transitions": transitions,
            "changes": switches,
            "change_percent": ratio(switches, transitions, 100),
            "stability_percent": (
                100 - ratio(switches, transitions, 100)
                if transitions else None
            ),
            "mean_run": ratio(event_total, runs),
            "track_consistency": (
                float(np.mean(consistent_percent) * 100)
                if consistent_percent else None
            ),
            "changes_per_minute": (
                switches / (duration / 60) if duration > 0 else None
            ),
            "correct_to_incorrect": (
                correct_to_incorrect if identity_labels else None
            ),
            "incorrect_to_correct": (
                incorrect_to_correct if identity_labels else None
            ),
        }
    return result


def evaluate_detection_annotations(session_dir, session):
    path = session_dir / "boxes_annotations.csv"
    if not path.is_file():
        return None
    ground_truth = {}
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            frame = row.get("frame_number")
            raw_boxes = (row.get("ground_truth_boxes_json") or "").strip()
            if not raw_boxes:
                continue
            try:
                boxes = json.loads(raw_boxes)
            except json.JSONDecodeError:
                raise ValueError(
                    f"JSON inválido de cajas anotadas en frame {frame}."
                )
            if not isinstance(boxes, list):
                raise ValueError(f"Las cajas del frame {frame} deben ser una lista.")
            ground_truth[int(frame)] = boxes
    if not ground_truth:
        return None

    frame_records = {
        item["frame_number"]: item for item in session.get("frames", [])
    }
    gt_count = sum(len(boxes) for boxes in ground_truth.values())
    if not gt_count:
        return None
    detections = []
    matched = {frame: set() for frame in ground_truth}
    for frame, boxes in ground_truth.items():
        frame_record = frame_records.get(frame, {})
        for detection in frame_record.get("detections", []):
            detections.append((
                float(detection.get("confidence", 0)),
                frame,
                detection.get("bbox", []),
            ))
    detections.sort(key=lambda row: row[0], reverse=True)
    true_positives = []
    false_positives = []
    for _, frame, bbox in detections:
        candidates = ground_truth[frame]
        best_index = None
        best_iou = 0.0
        for index, candidate in enumerate(candidates):
            if index in matched[frame]:
                continue
            iou = intersection_over_union(bbox, candidate)
            if iou > best_iou:
                best_iou, best_index = iou, index
        is_true_positive = best_index is not None and best_iou >= 0.5
        if is_true_positive:
            matched[frame].add(best_index)
        true_positives.append(int(is_true_positive))
        false_positives.append(int(not is_true_positive))
    tp = np.cumsum(true_positives)
    fp = np.cumsum(false_positives)
    recall_curve = tp / gt_count
    precision_curve = tp / np.maximum(tp + fp, 1)
    recall_points = np.concatenate(([0.0], recall_curve, [1.0]))
    precision_points = np.concatenate(([0.0], precision_curve, [0.0]))
    for index in range(len(precision_points) - 2, -1, -1):
        precision_points[index] = max(
            precision_points[index], precision_points[index + 1]
        )
    change_points = np.where(recall_points[1:] != recall_points[:-1])[0]
    average_precision = float(np.sum(
        (recall_points[change_points + 1] - recall_points[change_points])
        * precision_points[change_points + 1]
    ))
    final_tp = int(tp[-1]) if len(tp) else 0
    final_fp = int(fp[-1]) if len(fp) else 0
    return {
        "map50": average_precision * 100,
        "precision": final_tp / (final_tp + final_fp) if final_tp + final_fp else 0,
        "recall": final_tp / gt_count,
        "annotated_frames": len(ground_truth),
        "ground_truth_boxes": gt_count,
    }


def intersection_over_union(left, right):
    if len(left) != 4 or len(right) != 4:
        return 0.0
    x1 = max(float(left[0]), float(right[0]))
    y1 = max(float(left[1]), float(right[1]))
    x2 = min(float(left[2]), float(right[2]))
    y2 = min(float(left[3]), float(right[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, float(left[2]) - float(left[0])) * max(
        0.0, float(left[3]) - float(left[1])
    )
    right_area = max(0.0, float(right[2]) - float(right[0])) * max(
        0.0, float(right[3]) - float(right[1])
    )
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def flight_metrics(session, detection_metrics):
    meta = session["session"]
    telemetry = session["telemetry"]
    frames = session.get("frames", [])
    tracks = session.get("tracks", [])
    timings = telemetry.get("timings_ms", {})
    duration = meta.get("duration_seconds") or 0
    frame_count = meta.get("frames") or 0
    pipeline = timings.get("pipeline", [])
    read_attempts = telemetry.get("read_attempts", 0)
    failed_reads = telemetry.get("read_failures", 0)
    detections_per_frame = [
        len(frame.get("detections", [])) for frame in frames
    ]
    box_heights = []
    for frame in frames:
        for detection in frame.get("detections", []):
            bbox = detection.get("bbox", [])
            if len(bbox) == 4:
                box_heights.append(bbox[3] - bbox[1])
    active_counts = [
        len(frame.get("active_tracks", [])) for frame in frames
    ]
    confirmed_tracks = [track for track in tracks if track.get("confirmed")]
    durations = [
        float(track.get("duration_seconds", 0)) for track in confirmed_tracks
    ]
    known_identity_tracks = [
        track for track in confirmed_tracks
        if track.get("identities") and track["identities"][-1] != "Desconocido"
    ]
    tracks_by_identity = defaultdict(list)
    for track in known_identity_tracks:
        tracks_by_identity[track["identities"][-1]].append(track)
    reappearances = 0
    for identity_tracks in tracks_by_identity.values():
        identity_tracks.sort(key=lambda track: track["first_elapsed_seconds"])
        for previous, current in zip(identity_tracks, identity_tracks[1:]):
            gap = current["first_elapsed_seconds"] - previous["last_elapsed_seconds"]
            if 0 <= gap <= 5:
                reappearances += 1
    duplicate_instances = 0
    for frame in frames:
        identities = [
            track.get("identity") for track in frame.get("active_tracks", [])
            if track.get("identity") and track.get("identity") != "Desconocido"
        ]
        duplicate_instances += sum(
            count - 1 for count in Counter(identities).values() if count > 1
        )
    process_p50 = percentile(pipeline, 50)
    return {
        "duration": duration,
        "frames": frame_count,
        "fps": frame_count / duration if duration > 0 else None,
        "capacity_fps": 1000 / process_p50 if process_p50 else None,
        "proc_p50": process_p50,
        "proc_p95": percentile(pipeline, 95),
        "proc_p99": percentile(pipeline, 99),
        "yolo_p50": percentile(timings.get("yolo", []), 50),
        "tracking_p50": percentile(timings.get("tracking", []), 50),
        "reid_p50": percentile(timings.get("reid", []), 50),
        "gpu_memory": telemetry.get("gpu_memory_peak_gb"),
        "ram": telemetry.get("ram_peak_gb"),
        "gpu_util": telemetry.get("gpu_util_mean_percent"),
        "gpu_temp": telemetry.get("gpu_temp_max_c"),
        "read_fail_percent": ratio(failed_reads, read_attempts, 100),
        "late_percent": ratio(telemetry.get("late_frames", 0), frame_count, 100),
        "reconnections": telemetry.get("reconnections", 0),
        "stability": ratio(max(read_attempts - failed_reads, 0), read_attempts, 100),
        "people_per_frame": (
            float(np.mean(detections_per_frame)) if detections_per_frame else None
        ),
        "empty_frames_percent": (
            ratio(sum(value == 0 for value in detections_per_frame),
                  len(detections_per_frame), 100)
            if detections_per_frame else None
        ),
        "box_height_p10": percentile(box_heights, 10),
        "box_height_p50": percentile(box_heights, 50),
        "box_height_p90": percentile(box_heights, 90),
        "tracks_created": len(tracks),
        "tracks_confirmed": len(confirmed_tracks),
        "track_duration_median": percentile(durations, 50),
        "track_duration_p10": percentile(durations, 10),
        "track_duration_p90": percentile(durations, 90),
        "short_tracks_percent": ratio(
            sum(value < 1 for value in durations), len(durations), 100
        ),
        "tracks_per_minute": (
            len(confirmed_tracks) / (duration / 60) if duration > 0 else None
        ),
        "simultaneous_mean": (
            float(np.mean(active_counts)) if active_counts else None
        ),
        "simultaneous_max": max(active_counts) if active_counts else None,
        "reappearances": reappearances,
        "duplicate_instances": duplicate_instances,
        "unknown_track_percent": ratio(len(confirmed_tracks) - len(known_identity_tracks),
                                        len(confirmed_tracks), 100),
        "id_switches_proxy": sum(
            max(0, len(identity_tracks) - 1)
            for identity_tracks in tracks_by_identity.values()
        ),
        "mixed_tracks": sum(
            len(set(
                identity for identity in track.get("identities", [])
                if identity != "Desconocido"
            )) > 1
            for track in tracks
        ),
        "detection_metrics": detection_metrics,
    }


def exact_mcnemar_pvalue(predictions_a, predictions_b):
    both = min(len(predictions_a), len(predictions_b))
    discordant_a = discordant_b = 0
    for left, right in zip(predictions_a[:both], predictions_b[:both]):
        if left and not right:
            discordant_a += 1
        elif right and not left:
            discordant_b += 1
    total = discordant_a + discordant_b
    if total == 0:
        return None
    tail = sum(math.comb(total, index) for index in range(min(discordant_a, discordant_b) + 1))
    return min(1.0, 2 * tail / (2 ** total))


def variant_mcnemar(events, identity_labels, variant_labels):
    known_ids = [
        event["event_id"] for event in events
        if event["event_id"] in identity_labels
        and normalize_identity(identity_labels[event["event_id"]]) != "desconocido"
    ]
    if len(known_ids) < 10:
        return {}
    result = {}
    for variant in SESSION_VARIANTS:
        comparable_ids = [
            event_id for event_id in known_ids
            if variant_labels.get(event_id, {}).get("osnet_x1_0")
            and variant_labels.get(event_id, {}).get(variant)
        ]
        if len(comparable_ids) < 10:
            result[variant] = None
            continue
        osnet_correct = []
        correct = []
        for event_id in comparable_ids:
            truth = normalize_identity(identity_labels[event_id])
            osnet_prediction = variant_labels[event_id]["osnet_x1_0"]
            prediction = variant_labels.get(event_id, {}).get(variant)
            osnet_correct.append(
                normalize_identity(osnet_prediction) == truth
            )
            correct.append(
                normalize_identity(prediction) == truth
            )
        result[variant] = exact_mcnemar_pvalue(osnet_correct, correct)
    return result


def aggregate_session(session_dir, session, model_error):
    identity_labels, domains = load_identity_labels(session_dir)
    score_rows = {}
    if not model_error:
        score_rows, model_error = session_predictions(session_dir, session)
    events = session.get("events", [])
    predictions = create_variant_labels(events, score_rows)
    reid = reid_metrics(events, score_rows, identity_labels, predictions)
    stability = track_stability(
        events,
        predictions,
        identity_labels,
        session.get("session", {}).get("duration_seconds", 0),
    )
    detection = evaluate_detection_annotations(session_dir, session)
    metrics = flight_metrics(session, detection)
    agreement = {}
    for variant in SESSION_VARIANTS:
        variant_predictions = [
            predictions.get(event["event_id"], {}).get(variant)
            for event in events
        ]
        agreement[variant] = {}
        for other in SESSION_VARIANTS:
            other_predictions = [
                predictions.get(event["event_id"], {}).get(other)
                for event in events
            ]
            valid = [
                (left, right)
                for left, right in zip(variant_predictions, other_predictions)
                if left is not None and right is not None
            ]
            agreement[variant][other] = (
                ratio(sum(left == right for left, right in valid), len(valid), 100)
                if valid else None
            )
    mcnemar = variant_mcnemar(events, identity_labels, predictions)
    known_labeled = sum(
        normalize_identity(value) != "desconocido"
        for value in identity_labels.values()
    )
    unknown_labeled = sum(
        normalize_identity(value) == "desconocido"
        for value in identity_labels.values()
    )
    annotated_frames = (
        detection["annotated_frames"] if detection else 0
    )
    result = {
        "session_dir": session_dir,
        "session": session,
        "events": events,
        "score_rows": score_rows,
        "predictions": predictions,
        "identity_labels": identity_labels,
        "domains": domains,
        "reid": reid,
        "stability": stability,
        "agreement": agreement,
        "mcnemar": mcnemar,
        "metrics": metrics,
        "known_labeled": known_labeled,
        "unknown_labeled": unknown_labeled,
        "available_variants": sum(
            any(
                predictions.get(event["event_id"], {}).get(variant) is not None
                for event in events
            )
            for variant in SESSION_VARIANTS
        ),
        "annotated_frames": annotated_frames,
        "model_error": model_error,
    }
    return result


def status_for(value, threshold, strong):
    if value is None:
        return "⚪ sin dato"
    if threshold.startswith(">"):
        minimum = float(threshold[1:])
        if value > minimum:
            return "🟢 valor fuerte" if value > float(strong[1:]) else "🟢 cumple mínimo"
        return "🔴 no cumple"
    maximum = float(threshold[1:])
    if value < maximum:
        return "🟢 valor fuerte" if value < float(strong[1:]) else "🟢 cumple mínimo"
    return "🔴 no cumple"


def format_efficiency_row(item):
    meta = item["session"]["session"]
    metrics = item["metrics"]
    return (
        f'| {meta["session_id"]} | {meta.get("mode", "completo")} '
        f'| {meta.get("model", "osnet_x1_0")} | {meta.get("equipment", "N/D")} '
        f'| {formatted(meta.get("altitude_m"), 3)} | {formatted(metrics["duration"], 1)} '
        f'| {metrics["frames"]} | {formatted(metrics["fps"], 1)} '
        f'| {formatted(metrics["capacity_fps"], 1)} | {formatted(metrics["proc_p50"], 1)} '
        f'| {formatted(metrics["proc_p95"], 1)} | {formatted(metrics["proc_p99"], 1)} '
        f'| {formatted(metrics["yolo_p50"], 1)} | {formatted(metrics["tracking_p50"], 3)} '
        f'| {formatted(metrics["reid_p50"], 1)} | {formatted(metrics["gpu_memory"], 3)} '
        f'| {formatted(metrics["ram"], 3)} | {formatted(metrics["gpu_util"], 1)} '
        f'| {formatted(metrics["gpu_temp"], 1)} | {formatted(metrics["read_fail_percent"], 3)} '
        f'| {formatted(metrics["late_percent"], 1)} | {metrics["reconnections"]} '
        f'| {formatted(metrics["stability"], 1)} |'
    )


def render_report(items):
    lines = [
        "# Análisis automatizado de sesiones de vuelo",
        "",
        f"- Fecha del informe: {datetime.now().astimezone().isoformat(timespec='minutes')}",
        "- Generación automática al finalizar `deteccion_reid_dron_contador.py`.",
        "- El umbral de detección Re-ID no se modifica.",
        "- Para guardar el video fuente y poder anotar cajas, configura "
        "`$env:DRONE_RECORD_SESSION_VIDEO=\"1\"` antes de iniciar el detector.",
        "",
        "## Cobertura de datos de la sesión",
        "",
        "| Sesiones analizadas | Eventos de Re-ID | Eventos persona enrolada etiquetada "
        "| Eventos DESCONOCIDO etiquetados | Variantes comparadas | Tracks registrados "
        "| Sesiones con video grabado | Detección vs referencia | Sesiones con cajas anotadas |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in items:
        meta = item["session"]["session"]
        lines.append(
            f'| 1 | {len(item["events"])} | {item["known_labeled"]} '
            f'| {item["unknown_labeled"]} | '
            f'{item["available_variants"]} '
            f'| {item["metrics"]["tracks_created"]} '
            f'| {int(bool(meta.get("video_recorded")))} | 0 '
            f'| {int(item["annotated_frames"] > 0)} |'
        )
    if not items:
        lines.append("| 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |")

    lines.extend([
        "",
        "## Eficiencia del pipeline con datos reales del dron",
        "",
        "| Sesión | Modo | Modelo principal | Equipo | Altura (m) | Duración (s) "
        "| Frames | FPS efectivo | Capacidad (FPS sin esperar stream) | Proc p50 (ms) "
        "| Proc p95 (ms) | Proc p99 (ms) | YOLO p50 (ms) | Tracking p50 (ms) "
        "| Re-ID principal p50 (ms) | GPU mem pico (GB) | RAM (GB) | GPU util media (%) "
        "| GPU temp máx (°C) | Fallos de lectura (%) | Frames tardíos (%) "
        "| Reconexiones | Estabilidad (%) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    lines.extend(format_efficiency_row(item) for item in items)

    lines.extend([
        "",
        "## Proxy en vivo: detecciones por frame y tamaño de cajas",
        "",
        "| Sesión | Altura (m) | Personas/frame (media) | Frames sin personas (%) "
        "| Alto de caja p10 (px) | Alto p50 (px) | Alto p90 (px) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for item in items:
        meta = item["session"]["session"]
        metrics = item["metrics"]
        lines.append(
            f'| {meta["session_id"]} | {formatted(meta.get("altitude_m"), 3)} '
            f'| {formatted(metrics["people_per_frame"], 3)} '
            f'| {formatted(metrics["empty_frames_percent"], 1)} '
            f'| {formatted(metrics["box_height_p10"], 1)} '
            f'| {formatted(metrics["box_height_p50"], 1)} '
            f'| {formatted(metrics["box_height_p90"], 1)} |'
        )

    lines.extend([
        "",
        "## Tracking y fragmentación de identidades",
        "",
        "| Sesión | Concepto | Valor | Detalle |",
        "|---|---|---:|---|",
    ])
    tracking_rows = (
        ("Tracks creados", "tracks_created", "incluye tracks no confirmados"),
        ("Tracks confirmados", "tracks_confirmed", "mínimo de detecciones del tracker"),
        ("Duración track confirmado (s), mediana", "track_duration_median", "p10/p90 incluidos"),
        ("Tracks cortos (<1 s) (%)", "short_tracks_percent", "tracks confirmados"),
        ("Tracks confirmados por minuto", "tracks_per_minute", "por duración de sesión"),
        ("Personas simultáneas (media)", "simultaneous_mean", "tracks activos por frame"),
        ("Personas simultáneas (máx)", "simultaneous_max", "tracks activos por frame"),
        ("Reapariciones de identidad en track nuevo (≤5 s)", "reappearances", "proxy identidad del sistema"),
        ("Duplicados simultáneos", "duplicate_instances", "tracks activos con mismo nombre"),
        ('Tracks con identidad "Desconocido" (%)', "unknown_track_percent", "identidad final del track"),
        ("ID switches por fragmentación", "id_switches_proxy", "proxy con identidad del sistema"),
        ("Tracks con 2+ identidades", "mixed_tracks", "identidades emitidas por Re-ID"),
    )
    for item in items:
        metrics = item["metrics"]
        meta = item["session"]["session"]
        for label, key, detail in tracking_rows:
            value = metrics[key]
            if key == "track_duration_median" and value is not None:
                detail = (
                    f'p10={formatted(metrics["track_duration_p10"], 1)} s; '
                    f'p90={formatted(metrics["track_duration_p90"], 1)} s'
                )
            lines.append(
                f'| {meta["session_id"]} | {label} | {formatted(value, 3)} | {detail} |'
            )

    lines.extend([
        "",
        "## Estabilidad temporal de la identidad por variante",
        "",
        "| Sesión | Variante | Tipo | Transiciones | Cambios de identidad | Cambios (%) "
        "| Estabilidad (%) | Racha media (eventos) | Consistencia del track (%) "
        "| Cambios por minuto | Correcto→incorrecto | Incorrecto→correcto |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for item in items:
        meta = item["session"]["session"]
        for variant in SESSION_VARIANTS:
            stats = item["stability"].get(variant, {})
            kind = (
                "voto" if variant.endswith("+voto")
                else "clasico" if variant in CLASSIC_VARIANTS
                else "fusion" if "@" in variant
                else "deep"
            )
            lines.append(
                f'| {meta["session_id"]} | {variant} | {kind} '
                f'| {formatted(stats.get("transitions"), 0)} '
                f'| {formatted(stats.get("changes"), 0)} '
                f'| {formatted(stats.get("change_percent"), 3)} '
                f'| {formatted(stats.get("stability_percent"), 3)} '
                f'| {formatted(stats.get("mean_run"), 3)} '
                f'| {formatted(stats.get("track_consistency"), 1)} '
                f'| {formatted(stats.get("changes_per_minute"), 3)} '
                f'| {formatted(stats.get("correct_to_incorrect"), 0)} '
                f'| {formatted(stats.get("incorrect_to_correct"), 0)} |'
            )

    lines.extend([
        "",
        "## Comparación de cada variante contra OSNet",
        "",
        "| Sesión | Variante | Tipo | Eventos | Acuerdo con OSNet (%) | Eventos comparables |",
        "|---|---|---|---:|---:|---:|",
    ])
    for item in items:
        meta = item["session"]["session"]
        for variant in SESSION_VARIANTS:
            kind = (
                "voto" if variant.endswith("+voto")
                else "clasico" if variant in CLASSIC_VARIANTS
                else "fusion" if "@" in variant
                else "deep"
            )
            valid_events = sum(
                item["predictions"].get(event["event_id"], {}).get(variant) is not None
                and item["predictions"].get(event["event_id"], {}).get("osnet_x1_0") is not None
                for event in item["events"]
            )
            value = item["agreement"].get(variant, {}).get("osnet_x1_0")
            lines.append(
                f'| {meta["session_id"]} | {variant} | {kind} | {len(item["events"])} '
                f'| {formatted(value, 3)} | {valid_events} |'
            )

    lines.extend([
        "",
        "## Acuerdo de identidad entre pares de variantes (%)",
        "",
    ])
    for item in items:
        meta = item["session"]["session"]
        lines.extend([
            f'### {meta["session_id"]}',
            "",
            "| Variante | " + " | ".join(SESSION_VARIANTS) + " |",
            "|" + "---|" * (len(SESSION_VARIANTS) + 1),
        ])
        for variant in SESSION_VARIANTS:
            row = [variant]
            row.extend(
                formatted(item["agreement"].get(variant, {}).get(other), 3)
                for other in SESSION_VARIANTS
            )
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    lines.extend([
        "## Valores obtenidos vs mínimos/fuertes de la sesión",
        "",
        "| Sesión | Aspecto | Obtenido | Mínimo (doc) | Fuerte (doc) | Estado | Cómo obtenerlo |",
        "|---|---|---:|---:|---:|---|---|",
    ])
    for item in items:
        meta = item["session"]["session"]
        metrics = item["metrics"]
        reid_values = item["reid"]
        known_values = [
            value for value in reid_values.values() if value.get("top1") is not None
        ]
        top1 = next(
            (value["top1"] for key, value in reid_values.items()
             if key == "osnet_x1_0" and value.get("top1") is not None),
            None,
        )
        top5 = reid_values.get("osnet_x1_0", {}).get("top5")
        mrr = reid_values.get("osnet_x1_0", {}).get("mrr")
        f1 = reid_values.get("osnet_x1_0", {}).get("f1")
        map50 = metrics["detection_metrics"]["map50"] if metrics["detection_metrics"] else None
        best_variant_top1 = max(
            (value["top1"] for value in known_values if value.get("top1") is not None),
            default=None,
        )
        improvement = (
            best_variant_top1 - top1
            if best_variant_top1 is not None and top1 is not None
            else None
        )
        mcnemar_values = [
            value for key, value in item["mcnemar"].items()
            if key != "osnet_x1_0" and value is not None
        ]
        mcnemar = min(mcnemar_values) if mcnemar_values else None
        metrics_by_name = {
            "Detección mAP@0.5 (%)": map50,
            "Re-ID Rank-1 / Top-1 en vivo (%)": top1,
            "Re-ID Rank-5 / Top-5 en vivo (%)": top5,
            "Re-ID mAP (MRR en vivo ×100)": mrr * 100 if mrr is not None else None,
            "F1-score (umbral óptimo)": f1,
            "Mejora vs modelo profundo solo (pp)": improvement,
            "FPS del pipeline": metrics["fps"],
            "Latencia de procesamiento por frame (ms)": metrics["proc_p50"],
            "Memoria GPU pico (GB)": metrics["gpu_memory"],
            "Pérdida de frames (%)": metrics["read_fail_percent"],
            "Estabilidad del pipeline (%)": metrics["stability"],
            "Cross-domain webcam→dron: Top-1 (%)": None,
            "p-value (McNemar)": mcnemar,
        }
        for aspect, minimum, strong, required in FLIGHT_TARGETS:
            value = metrics_by_name[aspect]
            if aspect in ("F1-score (umbral óptimo)", "p-value (McNemar)"):
                passed = (
                    None if value is None
                    else (value > 0.8 if aspect.startswith("F1") else value < 0.05)
                )
                status = (
                    "⚪ sin dato" if passed is None
                    else "🟢 cumple mínimo" if passed
                    else "🔴 no cumple"
                )
            elif aspect == "Mejora vs modelo profundo solo (pp)":
                status = "⚪ sin dato" if value is None else (
                    "🟢 cumple mínimo" if value > 4 else "🔴 no cumple"
                )
            elif aspect == "Re-ID mAP (MRR en vivo ×100)":
                status = (
                    "⚪ sin dato" if value is None
                    else "🟢 cumple mínimo" if value > 72
                    else "🔴 no cumple"
                )
            else:
                status = status_for(value, minimum, strong)
            rendered = (
                formatted(value, 3) if value is not None
                else "N/D"
            )
            if aspect == "FPS del pipeline":
                required = "FPS leídos / duración"
            elif aspect == "Latencia de procesamiento por frame (ms)":
                required = "tiempo medido en cada frame"
            elif aspect == "Memoria GPU pico (GB)":
                required = "torch.cuda peak allocated"
            elif aspect == "Pérdida de frames (%)":
                required = "fallos de lectura / intentos"
            elif aspect == "Estabilidad del pipeline (%)":
                required = "lecturas válidas / intentos"
            elif aspect == "Mejora vs modelo profundo solo (pp)":
                required = "etiquetar eventos known"
            elif aspect == "Cross-domain webcam→dron: Top-1 (%)":
                required = "etiquetas en ambos dominios"
            elif aspect == "p-value (McNemar)":
                required = "≥10 eventos conocidos pareados"
            lines.append(
                f'| {meta["session_id"]} | {aspect} | {rendered} | {minimum} '
                f'| {strong} | {status} | {required} |'
            )

    lines.extend([
        "",
        "## Datos de anotación y limitaciones explícitas",
        "",
        "Al terminar cada vuelo se generan `labels.csv` (event_id, identity, "
        "domain) y `boxes_annotations.csv` (frame_number, "
        "ground_truth_boxes_json). Completa `identity` con la persona real o "
        "`Desconocido`; para cajas usa JSON como `[[x1,y1,x2,y2]]` y `[]` "
        "cuando el frame no tenga personas. Luego ejecuta de nuevo el script "
        "para regenerar este informe con Top-K, MRR, open-set, McNemar y mAP@0.5.",
        "",
        "La capacidad en FPS se estima como 1000/proc-p50; FPS efectivo usa "
        "frames válidos/duración. Los porcentajes de fallos y estabilidad usan "
        "intentos de lectura observados. GPU util/temp y RAM quedan N/D si no "
        "están disponibles los sensores (`nvidia-smi`/`psutil`).",
        "",
    ])
    for item in items:
        if item["model_error"]:
            lines.append(
                f'- **{item["session"]["session"]["session_id"]}:** '
                f'No se calcularon predicciones de variantes: {item["model_error"]}'
            )
    return "\n".join(lines)


def generate_session_reports(sessions_dir=SESSIONS_DIR, report_path=DEFAULT_REPORT):
    sessions_dir = Path(sessions_dir)
    report_path = Path(report_path)
    session_files = sorted(sessions_dir.glob("*/session.json"))
    items = []
    for session_path in session_files:
        session = load_json(session_path)
        items.append(aggregate_session(
            session_path.parent,
            session,
            None,
        ))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(items), encoding="utf-8")
    print(f"Informe post-vuelo generado: {report_path}")
    return items


def main():
    parser = argparse.ArgumentParser(
        description="Recalcula las tablas de las sesiones de vuelo."
    )
    parser.add_argument("--input", type=Path, default=SESSIONS_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    items = generate_session_reports(args.input, args.report)
    print(f"Sesiones procesadas: {len(items)}")
    if not items:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
