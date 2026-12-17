# Evaluación automatizada de extractores Re-ID

- Fecha: 2026-12-16T10:40:31-05:00
- Personas: 7 | Galería: 350 imágenes | Consultas: 350
- Protocolo: división por persona ordenada por nombre de archivo; primera mitad para galería y resto para consultas.
- Galería: media L2 normalizada de imagen original, flip horizontal y dos cambios deterministas de brillo.
- Consulta: una imagen por vez, sin augmentation.
- Dispositivo: cuda.
- Open-set: leave-one-person-out; cada identidad se excluye de la galería en una ronda y sus consultas se consideran desconocidas.
- Las fusiones combinan similitudes coseno: `α × score_profundo + (1 − α) × score_HOG+LBP+HSV`.
- El umbral se elige maximizando F1 sobre el conjunto evaluado; no es una estimación independiente de producción.

## Extractores clásicos (HOG / LBP / HSV)

| Extractores | Tipo | dim | ms/imagen | Top-1 (%) | Top-3 (%) | Top-5 (%) | MRR | consultas | AUROC open-set | F1 open-set | Umbral óptimo | Precision | Recall | FAR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hog | individual | 16740 | 10.975 | 71.14 | 94.86 | 100.00 | 0.828 | 350 | 0.605 | 0.668 | 0.670 | 0.507 | 0.977 | 0.949 |
| lbp | individual | 78 | 11.917 | 0.57 | 20.57 | 55.14 | 0.232 | 350 | 0.503 | 0.667 | 0.780 | 0.500 | 1.000 | 1.000 |
| hsv | individual | 96 | 0.230 | 31.43 | 54.57 | 96.29 | 0.513 | 350 | 0.595 | 0.672 | 0.503 | 0.506 | 1.000 | 0.977 |
| hog+lbp | pareja | 16818 | 22.892 | 25.14 | 58.86 | 89.43 | 0.482 | 350 | 0.533 | 0.667 | 0.676 | 0.500 | 1.000 | 1.000 |
| hog+hsv | pareja | 16836 | 11.206 | 39.43 | 61.43 | 98.86 | 0.573 | 350 | 0.625 | 0.673 | 0.614 | 0.508 | 0.997 | 0.966 |
| lbp+hsv | pareja | 174 | 12.147 | 27.43 | 54.00 | 96.00 | 0.485 | 350 | 0.562 | 0.671 | 0.739 | 0.508 | 0.989 | 0.957 |
| hog+lbp+hsv | triple | 16914 | 23.123 | 34.86 | 59.14 | 98.00 | 0.541 | 350 | 0.589 | 0.671 | 0.709 | 0.507 | 0.991 | 0.966 |

## Modelos profundos y fusión (score-level)

| Extractores | Tipo | dim | ms/imagen | Top-1 (%) | Top-3 (%) | Top-5 (%) | MRR | consultas | AUROC open-set | F1 open-set | Umbral óptimo | Precision | Recall | FAR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| osnet_x1_0 | profundo | 512 | 28.867 | 78.00 | 98.86 | 100.00 | 0.884 | 350 | 0.833 | 0.768 | 0.749 | 0.690 | 0.866 | 0.389 |
| repvit_m1_0 | profundo | 448 | 25.690 | 27.43 | 57.43 | 95.71 | 0.492 | 350 | 0.546 | 0.667 | 0.953 | 0.500 | 1.000 | 1.000 |
| efficientformerv2_s0 | profundo | 176 | 22.723 | 27.43 | 53.43 | 94.57 | 0.481 | 350 | 0.552 | 0.667 | 0.667 | 0.518 | 0.937 | 0.871 |
| fastvit_t8 | profundo | 768 | 19.268 | 16.57 | 26.29 | 79.14 | 0.356 | 350 | 0.528 | 0.667 | 0.659 | 0.501 | 0.997 | 0.991 |
| swiftformer_xs | profundo | 220 | 17.468 | 50.29 | 92.00 | 99.43 | 0.720 | 350 | 0.618 | 0.667 | 0.380 | 0.501 | 1.000 | 0.997 |
| osnet_x1_0 + hog+lbp+hsv (α=0.5) | fusión score-level | 512 | 51.990 | 67.71 | 97.71 | 100.00 | 0.818 | 350 | 0.783 | 0.753 | 0.769 | 0.666 | 0.866 | 0.434 |
| osnet_x1_0 + hog+lbp+hsv (α=0.7) | fusión score-level | 512 | 51.990 | 72.29 | 98.86 | 100.00 | 0.852 | 350 | 0.809 | 0.767 | 0.756 | 0.667 | 0.903 | 0.451 |
| osnet_x1_0 + hog+lbp+hsv (α=0.85) | fusión score-level | 512 | 51.990 | 74.29 | 98.86 | 100.00 | 0.866 | 350 | 0.823 | 0.765 | 0.741 | 0.656 | 0.917 | 0.480 |
| repvit_m1_0 + hog+lbp+hsv (α=0.5) | fusión score-level | 448 | 48.813 | 36.86 | 58.00 | 97.71 | 0.550 | 350 | 0.599 | 0.669 | 0.883 | 0.531 | 0.906 | 0.800 |
| repvit_m1_0 + hog+lbp+hsv (α=0.7) | fusión score-level | 448 | 48.813 | 37.71 | 58.00 | 97.43 | 0.555 | 350 | 0.603 | 0.669 | 0.883 | 0.503 | 0.997 | 0.986 |
| repvit_m1_0 + hog+lbp+hsv (α=0.85) | fusión score-level | 448 | 48.813 | 35.71 | 57.14 | 96.57 | 0.543 | 350 | 0.593 | 0.670 | 0.950 | 0.544 | 0.871 | 0.731 |
| efficientformerv2_s0 + hog+lbp+hsv (α=0.5) | fusión score-level | 176 | 45.846 | 30.29 | 52.29 | 98.00 | 0.500 | 350 | 0.578 | 0.671 | 0.735 | 0.532 | 0.909 | 0.800 |
| efficientformerv2_s0 + hog+lbp+hsv (α=0.7) | fusión score-level | 176 | 45.846 | 29.43 | 52.86 | 96.00 | 0.493 | 350 | 0.566 | 0.676 | 0.704 | 0.525 | 0.946 | 0.854 |
| efficientformerv2_s0 + hog+lbp+hsv (α=0.85) | fusión score-level | 176 | 45.846 | 28.29 | 54.29 | 95.43 | 0.487 | 350 | 0.559 | 0.673 | 0.680 | 0.520 | 0.951 | 0.877 |
| fastvit_t8 + hog+lbp+hsv (α=0.5) | fusión score-level | 768 | 42.391 | 22.57 | 33.71 | 89.71 | 0.414 | 350 | 0.562 | 0.667 | 0.683 | 0.501 | 0.997 | 0.994 |
| fastvit_t8 + hog+lbp+hsv (α=0.7) | fusión score-level | 768 | 42.391 | 20.57 | 28.00 | 84.00 | 0.388 | 350 | 0.543 | 0.667 | 0.651 | 0.501 | 1.000 | 0.997 |
| fastvit_t8 + hog+lbp+hsv (α=0.85) | fusión score-level | 768 | 42.391 | 19.43 | 27.71 | 80.57 | 0.375 | 350 | 0.534 | 0.667 | 0.642 | 0.501 | 1.000 | 0.997 |
| swiftformer_xs + hog+lbp+hsv (α=0.5) | fusión score-level | 220 | 40.590 | 52.57 | 90.29 | 99.14 | 0.710 | 350 | 0.657 | 0.674 | 0.758 | 0.571 | 0.823 | 0.617 |
| swiftformer_xs + hog+lbp+hsv (α=0.7) | fusión score-level | 220 | 40.590 | 53.14 | 92.57 | 99.43 | 0.730 | 350 | 0.644 | 0.671 | 0.733 | 0.556 | 0.846 | 0.674 |
| swiftformer_xs + hog+lbp+hsv (α=0.85) | fusión score-level | 220 | 40.590 | 51.14 | 92.57 | 99.43 | 0.724 | 350 | 0.630 | 0.669 | 0.723 | 0.551 | 0.851 | 0.694 |

## Pesos utilizados

- `osnet_x1_0`: `C:\Users\SSD-1Tera\Documents\Universidad\Tesis\reconocimiento-drones-main\app\data\osnet_x1_0_market1501.pth`.
- `repvit_m1_0`: `pesos ImageNet vía timm`.
- `efficientformerv2_s0`: `pesos ImageNet vía timm`.
- `fastvit_t8`: `pesos ImageNet vía timm`.
- `swiftformer_xs`: `pesos ImageNet vía timm`.

## Definición de los descriptores

- HOG: gris, 128×256, 9 orientaciones, celdas 8×8, bloques 2×2.
- LBP: gris, `uniform`, P=24, radio=3, tres franjas horizontales (78 dims).
- HSV: histograma de 32 bins por canal H/S/V (96 dims).
- ms/imagen es la latencia media de consulta por extractor. Para fusiones se suma la latencia de ambos componentes.

## Interpretación

Top-K y MRR son closed-set. AUROC, F1, umbral, Precision, Recall y FAR usan known queries y las mismas consultas como unknown leave-one-person-out. Los valores de umbral y F1 pueden ser optimistas porque se calculan sobre la misma partición.
