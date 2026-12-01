# Baseline 640 vs EXP-002 960

Оба столбца — необрезанная оценка validation VisDrone, seed 42. В скобках у M2 и M3 — 95% интервал. В столбце разницы скобки — парный bootstrap «960 − 640» (1000 повторов, seed 20261201, одни и те же кадры). Числа без скобок — разница точек, не интервал. Формулировка «960 лучше 640» не используется.

Both columns are the uncut VisDrone validation score, seed 42. Brackets on M2 and M3 are 95% intervals. Brackets in the difference column are the paired "960 − 640" bootstrap (1000 resamples, seed 20261201, the same images). Numbers without brackets are point differences, not intervals. The phrase "960 is better than 640" is not used.

| Метрика / Metric | Baseline 640 | EXP-002 960 | Разница / Difference |
|---|---:|---:|---:|
| M1 mAP50-95, без усечения / uncut | 0.1850 | 0.2552 | +0.0702 |
| M1 mAP50-95, `max_det=902` | 0.1844 | 0.2542 | +0.0698 |
| M2 AP all | 0.1851 [0.1767, 0.1947] | 0.2554 [0.2468, 0.2665] | +0.0706 [0.0654, 0.0761] |
| M2 AP tiny | 0.0455 [0.0400, 0.0528] | 0.0840 [0.0777, 0.0969] | +0.0407 [0.0350, 0.0478] |
| M2 AP small | 0.1344 [0.1277, 0.1444] | 0.2055 [0.1976, 0.2183] | +0.0713 [0.0637, 0.0789] |
| M2 AP medium | 0.2803 [0.2693, 0.2964] | 0.3763 [0.3649, 0.3923] | +0.0959 [0.0857, 0.1054] |
| M2 AP large | 0.4493 [0.4186, 0.5431] | 0.4954 [0.4625, 0.6241] | +0.0563 [−0.0163, 0.1290] |
| M2 AP coco_small (`< 32²`) | 0.0976 [0.0926, 0.1051] | 0.1558 [0.1491, 0.1659] | +0.0585 [0.0532, 0.0642] |
| M2 AR tiny | 0.1716 [0.1589, 0.1863] | 0.2797 [0.2622, 0.2982] | +0.1081 [0.0961, 0.1209] |
| M3 `AP_all`, % | 18.76 [18.13, 19.59] | 26.05 [25.28, 27.01] | +7.29 [6.94, 7.66] |
| FPS, batch 1, fp16 (stages) | 79.0 | 71.9 | −7.1 |
| Latency P95, ms (stages / wall) | 14.5 / 21.0 | 17.8 / 25.0 | +3.3 / +4.0 |
| Peak VRAM, training (`nvidia-smi`, desktop included) | 3478 MiB, 30 s polling | 6755 MiB, 30 s polling | — |
| Peak VRAM, inference (`torch` allocator) | 44 MiB | 52 MiB | +8 MiB |
| Training time | 11102 s, 100 epochs | 12587 s, 99 epochs, early stop | — |

Решение по заранее записанным правилам: гипотеза поддержана. AP tiny и AP small выросли, нижние границы парных интервалов выше нуля, AP all тоже вырос. AP large в пределах шума и в правило не входил. Это один прогон seed 42 на validation VisDrone. Подробности: [EXP-002-imgsz960.md](EXP-002-imgsz960.md), [EXP-002-result.json](EXP-002-result.json).

Pre-registered decision: hypothesis supported. AP tiny and AP small increased, the lower bounds of the paired intervals are above zero, and AP all increased as well. AP large is within noise and was not part of the rule. This is the seed-42 run on VisDrone validation. Detail: [EXP-002-imgsz960.md](EXP-002-imgsz960.md), [EXP-002-result.json](EXP-002-result.json).

Источники / sources:

- Baseline M1, M2, M3 и интервалы / and intervals: [../baseline/eval/summary.json](../baseline/eval/summary.json)
- EXP-002 M1, M2, M3 и интервалы / and intervals: [exp002/eval/summary.json](exp002/eval/summary.json)
- Парные разницы / paired differences: [EXP-002-result.json](EXP-002-result.json)
- `max_det` 640: [../baseline/max_det_sensitivity.csv](../baseline/max_det_sensitivity.csv)
- `max_det` 960: [exp002/max_det_sensitivity.csv](exp002/max_det_sensitivity.csv)
- Задержка / latency: [benchmark_visdrone_yolo11n_baseline.json](benchmark_visdrone_yolo11n_baseline.json), [benchmark_visdrone_yolo11n_imgsz960.json](benchmark_visdrone_yolo11n_imgsz960.json)

Задержка измерена на RTX 3070 с настройками predict (`conf=0.25`, `iou=0.7`, `max_det=300`); stages — время Ultralytics на предобработку, сеть и NMS, wall — плюс чтение JPEG. При batch 1 время сети ограничено запуском ядер из Python: на validation с batch 8 та же сеть тратит около 2 мс на кадр при 960 и 1.5 мс при 640. Для Orange Pi эти числа не переносятся.

Latency was measured on the RTX 3070 with predict settings (`conf=0.25`, `iou=0.7`, `max_det=300`). "Stages" is Ultralytics time for preprocessing, network, and NMS; "wall" adds JPEG decode. At batch 1 network time is bound by Python kernel launches: at batch 8 in validation the same network takes about 2 ms per image at 960 and 1.5 ms at 640. These numbers do not transfer to the Orange Pi.
