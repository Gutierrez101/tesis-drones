# Análisis automatizado de sesiones de vuelo

- Fecha del informe: 2026-12-16T10:42-05:00
- Generación automática al finalizar `deteccion_reid_dron_contador.py`.
- El umbral de detección Re-ID no se modifica.
- Para guardar el video fuente y poder anotar cajas, configura `$env:DRONE_RECORD_SESSION_VIDEO="1"` antes de iniciar el detector.

## Cobertura de datos de la sesión

| Sesiones analizadas | Eventos de Re-ID | Eventos persona enrolada etiquetada | Eventos DESCONOCIDO etiquetados | Variantes comparadas | Tracks registrados | Sesiones con video grabado | Detección vs referencia | Sesiones con cajas anotadas |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Eficiencia del pipeline con datos reales del dron

| Sesión | Modo | Modelo principal | Equipo | Altura (m) | Duración (s) | Frames | FPS efectivo | Capacidad (FPS sin esperar stream) | Proc p50 (ms) | Proc p95 (ms) | Proc p99 (ms) | YOLO p50 (ms) | Tracking p50 (ms) | Re-ID principal p50 (ms) | GPU mem pico (GB) | RAM (GB) | GPU util media (%) | GPU temp máx (°C) | Fallos de lectura (%) | Frames tardíos (%) | Reconexiones | Estabilidad (%) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## Proxy en vivo: detecciones por frame y tamaño de cajas

| Sesión | Altura (m) | Personas/frame (media) | Frames sin personas (%) | Alto de caja p10 (px) | Alto p50 (px) | Alto p90 (px) |
|---|---:|---:|---:|---:|---:|---:|

## Tracking y fragmentación de identidades

| Sesión | Concepto | Valor | Detalle |
|---|---|---:|---|

## Estabilidad temporal de la identidad por variante

| Sesión | Variante | Tipo | Transiciones | Cambios de identidad | Cambios (%) | Estabilidad (%) | Racha media (eventos) | Consistencia del track (%) | Cambios por minuto | Correcto→incorrecto | Incorrecto→correcto |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## Comparación de cada variante contra OSNet

| Sesión | Variante | Tipo | Eventos | Acuerdo con OSNet (%) | Eventos comparables |
|---|---|---|---:|---:|---:|

## Acuerdo de identidad entre pares de variantes (%)

## Valores obtenidos vs mínimos/fuertes de la sesión

| Sesión | Aspecto | Obtenido | Mínimo (doc) | Fuerte (doc) | Estado | Cómo obtenerlo |
|---|---|---:|---:|---:|---|---|

## Datos de anotación y limitaciones explícitas

Al terminar cada vuelo se generan `labels.csv` (event_id, identity, domain) y `boxes_annotations.csv` (frame_number, ground_truth_boxes_json). Completa `identity` con la persona real o `Desconocido`; para cajas usa JSON como `[[x1,y1,x2,y2]]` y `[]` cuando el frame no tenga personas. Luego ejecuta de nuevo el script para regenerar este informe con Top-K, MRR, open-set, McNemar y mAP@0.5.

La capacidad en FPS se estima como 1000/proc-p50; FPS efectivo usa frames válidos/duración. Los porcentajes de fallos y estabilidad usan intentos de lectura observados. GPU util/temp y RAM quedan N/D si no están disponibles los sensores (`nvidia-smi`/`psutil`).
