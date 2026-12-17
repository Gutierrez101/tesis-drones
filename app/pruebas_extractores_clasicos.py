"""Compara extractores clásicos, modelos profundos y fusiones score-level."""

import argparse
import itertools
import pickle
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from skimage.feature import hog, local_binary_pattern
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from timm.data import resolve_model_data_config
from torchreid.utils import FeatureExtractor

from config import BASE_EMBEDDINGS, DATA_DIR, MODEL_PATH, PERSONAS_BASE


APP_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = Path(PERSONAS_BASE)
DEFAULT_REPORT = (
    APP_DIR / "data" / "evaluaciones" / "reporte_pruebas_extractores.md"
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
IMAGE_SIZE = (128, 256)
LBP_POINTS = 24
LBP_RADIUS = 3
LBP_BINS = LBP_POINTS + 2
HSV_BINS = 32
DEEP_MODELS = {
    "osnet_x1_0": "osnet_x1_0",
    "repvit_m1_0": "repvit_m1_0",
    "efficientformerv2_s0": "efficientformerv2_s0",
    "fastvit_t8": "fastvit_t8",
    "swiftformer_xs": "swiftformer_xs",
}
CLASSIC_VARIANTS = tuple(
    itertools.chain.from_iterable(
        itertools.combinations(("hog", "lbp", "hsv"), count)
        for count in (1, 2, 3)
    )
)
FUSION_ALPHAS = (0.5, 0.7, 0.85)


def l2_normalize(vector):
    vector = np.asarray(vector, dtype=np.float32).ravel()
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector


def augment_image(image):
    return (
        image,
        cv2.flip(image, 1),
        cv2.convertScaleAbs(image, alpha=1.2, beta=20),
        cv2.convertScaleAbs(image, alpha=0.8, beta=-20),
    )


def extract_hog(image):
    gray = cv2.cvtColor(cv2.resize(image, IMAGE_SIZE), cv2.COLOR_BGR2GRAY)
    return l2_normalize(hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        feature_vector=True,
    ))


def extract_lbp(image):
    gray = cv2.cvtColor(cv2.resize(image, IMAGE_SIZE), cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, LBP_POINTS, LBP_RADIUS, method="uniform")
    descriptor = np.concatenate([
        np.histogram(
            stripe.ravel(),
            bins=LBP_BINS,
            range=(0, LBP_BINS),
            density=True,
        )[0]
        for stripe in np.array_split(lbp, 3, axis=0)
    ])
    return l2_normalize(descriptor)


def extract_hsv(image):
    hsv = cv2.cvtColor(cv2.resize(image, IMAGE_SIZE), cv2.COLOR_BGR2HSV)
    descriptor = []
    for channel, limits in ((0, (0, 180)), (1, (0, 256)), (2, (0, 256))):
        histogram = cv2.calcHist(
            [hsv], [channel], None, [HSV_BINS], list(limits)
        ).ravel()
        descriptor.extend(histogram / max(float(histogram.sum()), 1.0))
    return l2_normalize(descriptor)


CLASSIC_EXTRACTORS = {
    "hog": extract_hog,
    "lbp": extract_lbp,
    "hsv": extract_hsv,
}


class TimmFeatureExtractor:
    def __init__(self, model_name, device):
        self.device = device
        self.model = timm.create_model(
            model_name, pretrained=True, num_classes=0, global_pool="avg"
        ).to(device).eval()
        config = resolve_model_data_config(self.model)
        _, self.height, self.width = config["input_size"]
        self.mean = torch.tensor(
            config["mean"], device=device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            config["std"], device=device
        ).view(1, 3, 1, 1)
        self.pad_color = tuple(
            int(round(value * 255))
            for value in (config["mean"][2], config["mean"][1], config["mean"][0])
        )

    def prepare(self, image):
        height, width = image.shape[:2]
        scale = min(self.width / width, self.height / height)
        target_width = max(1, round(width * scale))
        target_height = max(1, round(height * scale))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(
            image, (target_width, target_height), interpolation=interpolation
        )
        canvas = np.empty((self.height, self.width, 3), dtype=np.uint8)
        canvas[:] = self.pad_color
        left = (self.width - target_width) // 2
        top = (self.height - target_height) // 2
        canvas[top:top + target_height, left:left + target_width] = resized
        return canvas

    def __call__(self, image):
        rgb = cv2.cvtColor(self.prepare(image), cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(np.ascontiguousarray(rgb))
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(
            self.device, dtype=torch.float32
        ) / 255.0
        with torch.inference_mode():
            features = self.model((tensor - self.mean) / self.std)
        if not isinstance(features, torch.Tensor) or features.ndim != 2:
            raise RuntimeError(
                f"{type(self.model).__name__} produjo embeddings inválidos."
            )
        return l2_normalize(features[0].detach().cpu().numpy())


def load_people(data_dir):
    people = {}
    for person_dir in sorted(
        path for path in data_dir.iterdir() if path.is_dir()
    ):
        images = sorted(
            path for path in person_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not images:
            continue
        if len(images) < 2:
            raise ValueError(f"{person_dir.name}: faltan imágenes para la partición.")
        gallery_size = (len(images) + 1) // 2
        people[person_dir.name] = {
            "gallery": images[:gallery_size],
            "queries": images[gallery_size:],
        }
    if len(people) < 2:
        raise ValueError(f"Se requieren al menos dos identidades en {data_dir}.")
    return people


def load_images(people):
    images = {}
    failures = []
    for person in people.values():
        for path in person["gallery"] + person["queries"]:
            image = cv2.imread(str(path))
            if image is None:
                failures.append(str(path))
            else:
                images[path] = image
    if failures:
        raise ValueError("Imágenes ilegibles:\n" + "\n".join(failures[:20]))
    return images


def extract_classic_features(images):
    features = {}
    times = {name: [] for name in CLASSIC_EXTRACTORS}
    for path, image in images.items():
        features[path] = {}
        for name, extractor in CLASSIC_EXTRACTORS.items():
            started = time.perf_counter()
            query_feature = extractor(image)
            times[name].append((time.perf_counter() - started) * 1000)
            gallery_features = [query_feature]
            features[path][name] = {
                "query": query_feature,
                "gallery": gallery_features,
            }
            features[path][name]["gallery"].extend(
                extractor(variant)
                for variant in augment_image(image)[1:]
            )
    return features, times


def load_deep_extractor(name, device):
    if name == "osnet_x1_0":
        if not Path(MODEL_PATH).is_file():
            raise FileNotFoundError(f"No existe el checkpoint OSNet: {MODEL_PATH}")
        model = FeatureExtractor(
            model_name=name,
            model_path=str(MODEL_PATH),
            device=device,
            verbose=False,
        )

        def extract(image):
            image = cv2.resize(image, IMAGE_SIZE)
            with torch.inference_mode():
                return l2_normalize(
                    model(image)[0].detach().cpu().numpy()
                )

        return extract, str(MODEL_PATH)
    return TimmFeatureExtractor(name, device), "pesos ImageNet vía timm"


def extract_deep_features(name, images, device):
    extractor, weights = load_deep_extractor(name, device)
    features = {}
    query_times = []
    for path, image in images.items():
        gallery = path in CURRENT_GALLERY_PATHS
        views = augment_image(image) if gallery else (image,)
        vectors = []
        for index, view in enumerate(views):
            started = time.perf_counter()
            vector = extractor(view)
            elapsed = (time.perf_counter() - started) * 1000
            vectors.append(vector)
            if not gallery and index == 0:
                query_times.append(elapsed)
        features[path] = {
            "query": vectors[0],
            "gallery": vectors if gallery else [vectors[0]],
        }
    return features, query_times, weights


def descriptor(parts, features, path, mode):
    vectors = []
    for name in parts:
        entry = features[path]
        component = entry[name][mode] if name in entry else entry[mode]
        if mode == "gallery":
            component = np.mean(component, axis=0)
        vectors.append(l2_normalize(component))
    return l2_normalize(np.concatenate(vectors))


def prototypes(people, features, parts):
    return {
        identity: l2_normalize(np.mean([
            descriptor(parts, features, path, "gallery")
            for path in person["gallery"]
        ], axis=0))
        for identity, person in people.items()
    }


def cosine_score_matrix(people, features, parts, query_paths, ids, mode):
    gallery = prototypes(people, features, parts)
    vectors = np.stack([
        descriptor(parts, features, path, mode) for path in query_paths
    ])
    matrix = vectors @ np.stack([gallery[identity] for identity in ids]).T
    return matrix


def rank_metrics(scores, truth_indices):
    order = np.argsort(scores, axis=1)[:, ::-1]
    ranks = np.array([
        int(np.where(row == truth)[0][0]) + 1
        for row, truth in zip(order, truth_indices)
    ])
    return {
        "top1": float(np.mean(ranks <= 1) * 100),
        "top3": float(np.mean(ranks <= min(3, scores.shape[1])) * 100),
        "top5": float(np.mean(ranks <= min(5, scores.shape[1])) * 100),
        "mrr": float(np.mean(1.0 / ranks)),
    }


def open_set_metrics(known_scores, unknown_scores):
    labels = np.concatenate((
        np.ones(len(known_scores), dtype=np.int32),
        np.zeros(len(unknown_scores), dtype=np.int32),
    ))
    scores = np.concatenate((known_scores, unknown_scores))
    thresholds = np.concatenate((
        [scores.min() - 1e-9],
        np.unique(scores),
        [scores.max() + 1e-9],
    ))
    best_threshold = float(thresholds[0])
    best_f1 = -1.0
    for threshold in thresholds:
        current_f1 = f1_score(labels, scores >= threshold, zero_division=0)
        if current_f1 > best_f1 or (
            current_f1 == best_f1 and threshold > best_threshold
        ):
            best_f1 = float(current_f1)
            best_threshold = float(threshold)
    predictions = scores >= best_threshold
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "f1": best_f1,
        "threshold": best_threshold,
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "far": float(np.mean(unknown_scores >= best_threshold)),
    }


def person_label(folder_name):
    parts = folder_name.split("_")
    if len(parts) >= 3:
        return " ".join(parts[:-1]).title()
    return folder_name.replace("_", " ").title()


def normalize_label(name):
    return "".join(character for character in name.casefold() if character.isalnum())


def load_embedding_gallery(model_name):
    base_dir = Path(DATA_DIR) / "bases"
    base_path = base_dir / f"base_{model_name}.pkl"
    if model_name == "osnet_x1_0" and not base_path.is_file():
        base_path = Path(BASE_EMBEDDINGS)
    if not base_path.is_file():
        raise FileNotFoundError(f"No existe la galería {model_name}: {base_path}")
    with base_path.open("rb") as file:
        rows = pickle.load(file)
    gallery = {}
    for row in rows:
        label = normalize_label(row["nombre"])
        if label in gallery:
            raise ValueError(f"Identidad duplicada en la galería {base_path}: {row['nombre']}")
        gallery[label] = l2_normalize(row["embedding"])
    return gallery, base_path


def predict_session_crops(crop_paths, data_dir=DEFAULT_DATA_DIR):
    """Calcula rankings de los 27 métodos sobre recortes de una sesión."""
    data_dir = Path(data_dir)
    people_dirs = sorted(path for path in data_dir.iterdir() if path.is_dir())
    classic_gallery = {name: {} for name in CLASSIC_EXTRACTORS}
    for person_dir in people_dirs:
        label = normalize_label(person_label(person_dir.name))
        paths = sorted(
            path for path in person_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not paths:
            continue
        for name, extractor in CLASSIC_EXTRACTORS.items():
            image_features = []
            for path in paths:
                image = cv2.imread(str(path))
                if image is None:
                    raise ValueError(f"No se pudo leer imagen de galería: {path}")
                image_features.extend(
                    extractor(view) for view in augment_image(image)
                )
            classic_gallery[name][label] = l2_normalize(
                np.mean(image_features, axis=0)
            )

    loaded_galleries = {
        name: load_embedding_gallery(name) for name in DEEP_MODELS
    }
    deep_galleries = {
        name: rows[0] for name, rows in loaded_galleries.items()
    }
    base_paths = {
        name: rows[1] for name, rows in loaded_galleries.items()
    }
    available_labels = set.intersection(
        *(set(gallery) for gallery in deep_galleries.values()),
        *(set(gallery) for gallery in classic_gallery.values()),
    )
    if len(available_labels) < 2:
        raise ValueError(
            "No hay al menos dos identidades compartidas entre bases clásicas "
            "y profundas."
        )
    labels = sorted(available_labels)
    weights = {}
    deep_scores_by_event = {
        event_id: {} for event_id, _ in crop_paths
    }
    for name in DEEP_MODELS:
        extractor, weight_description = load_deep_extractor(
            name, "cuda" if torch.cuda.is_available() else "cpu"
        )
        weights[name] = (
            f"{weight_description}; galería {base_paths[name].name}"
        )
        gallery = deep_galleries[name]
        for event_id, crop_path in crop_paths:
            image = cv2.imread(str(crop_path))
            if image is None:
                raise ValueError(f"No se pudo leer recorte de sesión: {crop_path}")
            query = extractor(image)
            deep_scores_by_event[event_id][name] = {
                label: float(np.dot(query, gallery[label]))
                for label in sorted(set(labels).intersection(gallery))
            }
        del extractor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    predictions = []
    for event_id, crop_path in crop_paths:
        image = cv2.imread(str(crop_path))
        if image is None:
            raise ValueError(f"No se pudo leer recorte de sesión: {crop_path}")
        classic_query = {
            name: extractor(image)
            for name, extractor in CLASSIC_EXTRACTORS.items()
        }
        scores_by_variant = dict(deep_scores_by_event[event_id])

        classic_scores = {}
        for parts in CLASSIC_VARIANTS:
            name = "+".join(parts)
            query = l2_normalize(np.concatenate([
                classic_query[part] for part in parts
            ]))
            gallery = {
                label: l2_normalize(np.concatenate([
                    classic_gallery[part][label] for part in parts
                ]))
                for label in labels
            }
            classic_scores[name] = {
                label: float(np.dot(query, gallery[label]))
                for label in labels
            }
            scores_by_variant[name] = classic_scores[name]

        for model_name in DEEP_MODELS:
            model_scores = scores_by_variant[model_name]
            common = sorted(set(model_scores).intersection(labels))
            for alpha in FUSION_ALPHAS:
                scores_by_variant[
                    f"{model_name} + hog+lbp+hsv (α={alpha})"
                ] = {
                    label: (
                        alpha * model_scores[label]
                        + (1.0 - alpha) * classic_scores["hog+lbp+hsv"][label]
                    )
                    for label in common
                }

        predictions.append({
            "event_id": event_id,
            "scores": scores_by_variant,
        })
    return predictions, weights


def evaluate_variant(people, score_matrix, query_paths, ids, variant, kind, dim, ms):
    truth_indices = np.array([
        ids.index(next(
            identity for identity, person in people.items()
            if path in person["queries"]
        ))
        for path in query_paths
    ])
    retrieval = rank_metrics(score_matrix, truth_indices)
    known_scores = score_matrix.max(axis=1)

    unknown_scores = []
    for identity, person in people.items():
        held_out_index = ids.index(identity)
        enrolled_indices = [
            index for index in range(len(ids)) if index != held_out_index
        ]
        unknown_scores.extend(
            score_matrix[query_paths.index(path), enrolled_indices].max()
            for path in person["queries"]
        )
    open_metrics = open_set_metrics(
        known_scores, np.asarray(unknown_scores, dtype=np.float64)
    )
    return {
        "name": variant,
        "kind": kind,
        "dim": dim,
        "ms": ms,
        "top1": retrieval["top1"],
        "top3": retrieval["top3"],
        "top5": retrieval["top5"],
        "mrr": retrieval["mrr"],
        "queries": len(query_paths),
        "auc": open_metrics["auc"],
        "f1": open_metrics["f1"],
        "threshold": open_metrics["threshold"],
        "precision": open_metrics["precision"],
        "recall": open_metrics["recall"],
        "far": open_metrics["far"],
        "scores": score_matrix,
    }


def run_evaluation(data_dir, report_path):
    global CURRENT_GALLERY_PATHS
    people = load_people(data_dir)
    ids = sorted(people)
    query_paths = [
        path for identity in ids for path in people[identity]["queries"]
    ]
    gallery_paths = {
        path for person in people.values() for path in person["gallery"]
    }
    CURRENT_GALLERY_PATHS = gallery_paths
    images = load_images(people)
    results = []

    classic_features, classic_times = extract_classic_features(images)
    classic_matrices = {}
    for parts in CLASSIC_VARIANTS:
        name = "+".join(parts)
        matrix = cosine_score_matrix(
            people, classic_features, parts, query_paths, ids, "query"
        )
        classic_matrices[name] = matrix
        dimension = sum(
            len(classic_features[next(iter(images))][part]["query"])
            for part in parts
        )
        ms = sum(float(np.mean(classic_times[part])) for part in parts)
        result = evaluate_variant(
            people, matrix, query_paths, ids, name,
            "individual" if len(parts) == 1 else (
                "pareja" if len(parts) == 2 else "triple"
            ),
            dimension, ms,
        )
        results.append(result)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    deep_times = {}
    deep_weights = {}
    deep_matrices = {}
    deep_dimensions = {}
    for name in DEEP_MODELS:
        print(f"Evaluando modelo profundo: {name}")
        features, times, weights = extract_deep_features(name, images, device)
        deep_times[name] = times
        deep_weights[name] = weights
        matrix = cosine_score_matrix(
            people, features, (name,), query_paths, ids, "query"
        )
        deep_matrices[name] = matrix
        dimension = len(features[next(iter(images))]["query"])
        deep_dimensions[name] = dimension
        results.append(evaluate_variant(
            people, matrix, query_paths, ids, name, "profundo",
            dimension, float(np.mean(times)),
        ))
        del features
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    classic_triple = classic_matrices["hog+lbp+hsv"]
    for deep_name, matrix in deep_matrices.items():
        for alpha in FUSION_ALPHAS:
            fused = alpha * matrix + (1.0 - alpha) * classic_triple
            results.append(evaluate_variant(
                people, fused, query_paths, ids,
                f"{deep_name} + hog+lbp+hsv (α={alpha})",
                "fusión score-level",
                deep_dimensions[deep_name],
                float(np.mean(deep_times[deep_name]))
                + sum(float(np.mean(classic_times[name])) for name in ("hog", "lbp", "hsv")),
            ))

    render_report(
        data_dir, people, results, report_path, device, deep_weights
    )
    return results


def render_report(data_dir, people, results, report_path, device, deep_weights):
    gallery_count = sum(len(person["gallery"]) for person in people.values())
    query_count = sum(len(person["queries"]) for person in people.values())
    lines = [
        "# Evaluación automatizada de extractores Re-ID",
        "",
        f"- Fecha: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"- Personas: {len(people)} | Galería: {gallery_count} imágenes "
        f"| Consultas: {query_count}",
        "- Protocolo: división por persona ordenada por nombre de archivo; "
        "primera mitad para galería y resto para consultas.",
        "- Galería: media L2 normalizada de imagen original, flip horizontal "
        "y dos cambios deterministas de brillo.",
        "- Consulta: una imagen por vez, sin augmentation.",
        f"- Dispositivo: {device}.",
        "- Open-set: leave-one-person-out; cada identidad se excluye de la "
        "galería en una ronda y sus consultas se consideran desconocidas.",
        "- Las fusiones combinan similitudes coseno: "
        "`α × score_profundo + (1 − α) × score_HOG+LBP+HSV`.",
        "- El umbral se elige maximizando F1 sobre el conjunto evaluado; no es "
        "una estimación independiente de producción.",
        "",
        "## Extractores clásicos (HOG / LBP / HSV)",
        "",
        "| Extractores | Tipo | dim | ms/imagen | Top-1 (%) | Top-3 (%) | Top-5 (%) "
        "| MRR | consultas | AUROC open-set | F1 open-set | Umbral óptimo "
        "| Precision | Recall | FAR |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    classic = [result for result in results if result["kind"] in (
        "individual", "pareja", "triple"
    )]
    for result in classic:
        lines.append(format_result_row(result))
    lines.extend([
        "",
        "## Modelos profundos y fusión (score-level)",
        "",
        "| Extractores | Tipo | dim | ms/imagen | Top-1 (%) | Top-3 (%) | Top-5 (%) "
        "| MRR | consultas | AUROC open-set | F1 open-set | Umbral óptimo "
        "| Precision | Recall | FAR |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for result in results:
        if result["kind"] not in ("individual", "pareja", "triple"):
            lines.append(format_result_row(result))
    lines.extend([
        "",
        "## Pesos utilizados",
        "",
        f"- `osnet_x1_0`: `{deep_weights.get('osnet_x1_0', MODEL_PATH)}`.",
    ])
    lines.extend(
        f"- `{name}`: `{deep_weights[name]}`."
        for name in deep_weights if name != "osnet_x1_0"
    )
    lines.extend([
        "",
        "## Definición de los descriptores",
        "",
        "- HOG: gris, 128×256, 9 orientaciones, celdas 8×8, bloques 2×2.",
        "- LBP: gris, `uniform`, P=24, radio=3, tres franjas horizontales (78 dims).",
        "- HSV: histograma de 32 bins por canal H/S/V (96 dims).",
        "- ms/imagen es la latencia media de consulta por extractor. Para "
        "fusiones se suma la latencia de ambos componentes.",
        "",
        "## Interpretación",
        "",
        "Top-K y MRR son closed-set. AUROC, F1, umbral, Precision, Recall y FAR "
        "usan known queries y las mismas consultas como unknown leave-one-person-out. "
        "Los valores de umbral y F1 pueden ser optimistas porque se calculan "
        "sobre la misma partición.",
        "",
    ])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def format_result_row(result):
    return (
        f'| {result["name"]} | {result["kind"]} | {result["dim"]} '
        f'| {result["ms"]:.3f} | {result["top1"]:.2f} | {result["top3"]:.2f} '
        f'| {result["top5"]:.2f} | {result["mrr"]:.3f} | {result["queries"]} '
        f'| {result["auc"]:.3f} | {result["f1"]:.3f} '
        f'| {result["threshold"]:.3f} | {result["precision"]:.3f} '
        f'| {result["recall"]:.3f} | {result["far"]:.3f} |'
    )


def main():
    parser = argparse.ArgumentParser(
        description="Evalúa HOG/LBP/HSV, cinco modelos profundos y 15 fusiones."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    results = run_evaluation(args.data_dir, args.report)
    print(f"Informe generado: {args.report}")
    print(f"Variantes evaluadas: {len(results)}")


if __name__ == "__main__":
    main()
