# Baseline 640 vs EXP-002 960

Столбец EXP-002 заполняется после полного прогона и его оценки по [EXP-002-imgsz960.md](EXP-002-imgsz960.md). В скобках — 95% интервал парного bootstrap по кадрам val (1000 повторов, seed 20261201).

The EXP-002 column is filled after the full run and its evaluation per [EXP-002-imgsz960.md](EXP-002-imgsz960.md). Brackets hold the 95% interval of the paired image bootstrap on val (1000 resamples, seed 20261201).

| Метрика / Metric | Baseline 640 | EXP-002 960 | Разница / Difference |
|---|---:|---:|---:|
| M1 mAP50-95, без усечения / uncut | 0.1850 | — | — |
| M1 mAP50-95, `max_det=902` | 0.1844 | — | — |
| M2 AP all | 0.1851 [0.1767, 0.1947] | — | — |
| M2 AP tiny | 0.0455 [0.0400, 0.0528] | — | — |
| M2 AP small | 0.1344 [0.1277, 0.1444] | — | — |
| M2 AP medium | 0.2803 [0.2693, 0.2964] | — | — |
| M2 AP large | 0.4493 [0.4186, 0.5431] | — | — |
| M2 AP coco_small (`< 32²`) | 0.0976 [0.0926, 0.1051] | — | — |
| M2 AR tiny | 0.1716 [0.1589, 0.1863] | — | — |
| M3 `AP_all`, % | 18.76 [18.13, 19.59] | — | — |
| FPS, batch 1, fp16 (stages) | 79.0 | — | — |
| Latency P95, ms (stages / wall) | 14.5 / 21.0 | — | — |
| Peak VRAM, training (`nvidia-smi`, desktop included) | 3478 MiB, 30 s polling | 4838 MiB in smoke, 5 s polling | — |
| Peak VRAM, inference (`torch` allocator) | 44 MiB | — | — |
| Training time, 100 epochs | 11102 s | — | — |

Источники / sources:

- M1, M2, M3 и интервалы / and intervals: [../baseline/eval/summary.json](../baseline/eval/summary.json)
- `max_det`: [../baseline/max_det_sensitivity.csv](../baseline/max_det_sensitivity.csv)
- задержка / latency: [benchmark_visdrone_yolo11n_baseline.json](benchmark_visdrone_yolo11n_baseline.json)

Задержка измерена на RTX 3070 с настройками predict (`conf=0.25`, `iou=0.7`, `max_det=300`); stages — время Ultralytics на предобработку, сеть и NMS, wall — плюс чтение JPEG. При batch 1 время сети ограничено запуском ядер из Python: на validation с batch 8 та же сеть тратит 1.5 мс на кадр. Для Orange Pi эти числа не переносятся.

Latency was measured on the RTX 3070 with predict settings (`conf=0.25`, `iou=0.7`, `max_det=300`). "Stages" is Ultralytics time for preprocessing, network, and NMS; "wall" adds JPEG decode. At batch 1 network time is bound by Python kernel launches: at batch 8 in validation the same network takes 1.5 ms per image. These numbers do not transfer to the Orange Pi.
