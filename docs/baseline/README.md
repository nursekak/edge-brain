# VisDrone YOLO11n baseline

Контрольная точка Sprint 01. Прогон `visdrone_yolo11n_baseline` завершён: 100 эпох, `imgsz=640`, early stopping не сработал. Ниже русский текст, затем тот же отчёт по-английски.

The Sprint 01 control point. Run `visdrone_yolo11n_baseline` is finished: 100 epochs, `imgsz=640`, early stopping did not fire. Russian text is first; the English report follows with the same section numbers.

Weights stay on disk at `experiments/detection/visdrone_yolo11n_baseline/weights/{best,last}.pt` and are not committed. The figures and tables in this directory are the committed copy of that run.

---

## Русский

### 1. Что измерялось

Один прогон, без смены факторов по ходу. YOLO11n, веса COCO, AdamW `lr0=0.001`, `weight_decay=0.0005`, AMP, seed 42, `deterministic=true`, batch 4, workers 2, patience 20, `max_det=902`. Аугментации контроля: mosaic 1.0, RandAugment, flip 0.5, translate 0.1, scale 0.5, HSV, erasing 0.4, `close_mosaic=10`. Mixup, cutmix и copy-paste выключены.

Конфиг и фактические аргументы тренера: [../reproducibility/baseline.yaml](../reproducibility/baseline.yaml), [../reproducibility/trainer-args.yaml](../reproducibility/trainer-args.yaml). Окружение: [../gpu.md](../gpu.md), [../reproducibility/pip-freeze-2026-11-30.txt](../reproducibility/pip-freeze-2026-11-30.txt).

Validation — официальный split VisDrone2019-DET, 548 кадров, 38759 боксов. Test-dev в это число не входил. Двухэпоховый smoke (mAP50 0.187) — проверка пайплайна, не оценка модели.

`best.pt` выбирался по fitness Ultralytics, то есть по mAP50-95 на validation. Строка ниже взята из `results.csv` этой эпохи, а не из последней.

### 2. Итог

| | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Эпоха 90, `best.pt` | 0.455 | 0.334 | 0.329 | 0.185 |
| Эпоха 100, `last.pt` | 0.444 | 0.335 | 0.324 | 0.182 |

Patience равен 20. Лучшая эпоха — 90-я, после неё прошло только 10 эпох, поэтому early stopping не сработал. Прошли все 100 эпох.

`close_mosaic=10` выключает mosaic на эпохах 91–100. На 91-й mAP50-95 падает с 0.185 до 0.183 и до конца выше эпохи 90 не поднимается. Чекпоинт поэтому не совпадает с последней эпохой.

Повторная validation того же `best.pt` (`imgsz=640`, batch 8, `max_det=902`, 69 шагов, как у тренера) даёт mAP50 0.32893 и mAP50-95 0.18513. Расхождение с журналом обучения в четвёртом знаке. Классовая таблица ниже снята с этого повтора. Заголовочные четыре числа — из `results.csv`, потому что именно они выбрали чекпоинт.

Полный журнал: [results.csv](results.csv).

| Эпоха | Время, с | Precision | Recall | mAP50 | mAP50-95 |
|---:|---:|---:|---:|---:|---:|
| 1 | 127 | 0.340 | 0.184 | 0.134 | 0.072 |
| 10 | 1121 | 0.356 | 0.280 | 0.248 | 0.134 |
| 20 | 2153 | 0.385 | 0.291 | 0.271 | 0.147 |
| 40 | 4295 | 0.421 | 0.316 | 0.301 | 0.167 |
| 60 | 6588 | 0.425 | 0.325 | 0.317 | 0.177 |
| 80 | 8888 | 0.447 | 0.336 | 0.324 | 0.182 |
| 90 | 10031 | 0.455 | 0.334 | 0.329 | 0.185 |
| 100 | 11102 | 0.444 | 0.335 | 0.324 | 0.182 |

### 3. Кривые

Потери train и val падают все 100 эпох. Validation-метрики выходят на плато примерно после 70-й: с 80-й по 90-ю mAP50-95 прибавляет 0.002. Ступенька на 91-й — выключение mosaic, не расхождение train/val.

![Кривые обучения](results.png)

PR, precision, recall и F1 по классам:

![PR](BoxPR_curve.png)

![Precision](BoxP_curve.png)

![Recall](BoxR_curve.png)

![F1](BoxF1_curve.png)

### 4. Классы

Среднее по классам прячет, что модель держится на car. На validation 14064 машины из 38759 боксов, и у них mAP50 0.741. У bicycle mAP50 0.085 при 1287 боксах.

| Класс | Боксы | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| car | 14064 | 0.621 | 0.759 | 0.741 | 0.493 |
| bus | 251 | 0.605 | 0.470 | 0.471 | 0.317 |
| van | 1975 | 0.489 | 0.357 | 0.377 | 0.252 |
| motor | 4886 | 0.481 | 0.385 | 0.373 | 0.147 |
| pedestrian | 8844 | 0.449 | 0.366 | 0.347 | 0.145 |
| truck | 750 | 0.493 | 0.281 | 0.292 | 0.184 |
| people | 5125 | 0.497 | 0.246 | 0.265 | 0.091 |
| tricycle | 1045 | 0.413 | 0.223 | 0.217 | 0.115 |
| awning-tricycle | 532 | 0.285 | 0.137 | 0.122 | 0.074 |
| bicycle | 1287 | 0.251 | 0.107 | 0.085 | 0.033 |
| all | 38759 | 0.458 | 0.333 | 0.329 | 0.185 |

Разрыв mAP50 и mAP50-95 у pedestrian (0.347 против 0.145) и motor (0.373 против 0.147) значит, что рамка часто проходит IoU 0.5 и проваливается на более строгих порогах. У car локализация заметно плотнее: 0.741 против 0.493.

Числа: [per_class.csv](per_class.csv).

### 5. Матрица ошибок

Матрица Ultralytics — жадное сопоставление один к одному при confidence 0.001 и IoU 0.5. Это не рабочая точка precision из таблицы выше. Столбец нормирован на число истинных боксов класса и суммируется в 1. Строка `background` — доля истинных боксов без пары.

![Нормированная матрица ошибок](confusion_matrix_normalized.png)

![Матрица ошибок, абсолютные счётчики](confusion_matrix.png)

Доля верного класса и доля пропусков:

| Истинный класс | Верный класс | Ушло в фон | Куда ещё утекает |
|---|---:|---:|---|
| car | 0.835 | 0.137 | почти не путается |
| pedestrian | 0.519 | 0.391 | 0.044 размечается как people |
| motor | 0.516 | 0.247 | 0.112 размечается как pedestrian |
| bus | 0.446 | 0.247 | 0.147 размечается как car |
| truck | 0.345 | 0.203 | 0.323 размечается как car |
| people | 0.312 | 0.399 | 0.178 размечается как pedestrian |
| van | 0.289 | 0.126 | 0.555 размечается как car |
| tricycle | 0.279 | 0.212 | 0.212 размечается как motor |
| bicycle | 0.192 | 0.407 | 0.210 размечается как motor |
| awning-tricycle | 0.132 | 0.235 | 0.306 размечается как car |

Две разные ошибки. Мелкие классы без машины (pedestrian, people, bicycle) в первую очередь не находятся: около 40% боксов остаются без пары. Классы рядом с car находятся, но сливаются с car: больше половины van и треть truck. Bicycle и tricycle часть предсказаний отдают motor.

Счётчики: [confusion_counts.csv](confusion_counts.csv), доли: [confusion_normalized.csv](confusion_normalized.csv).

### 6. Кадры

Слева разметка validation, справа предсказания `best.pt` на тех же батчах. В разметке улица плотная. Модель оставляет редкие рамки и теряет объекты в несколько десятков пикселей. Это тот же факт, что recall 0.33, а не отдельный набор кадров.

![Разметка, batch 0](val_batch0_labels.jpg)

![Предсказания, batch 0](val_batch0_pred.jpg)

![Разметка, batch 1](val_batch1_labels.jpg)

![Предсказания, batch 1](val_batch1_pred.jpg)

![Разметка, batch 2](val_batch2_labels.jpg)

![Предсказания, batch 2](val_batch2_pred.jpg)

Распределение боксов обучающей выборки, как его увидел тренер:

![Боксы train](labels.jpg)

### 7. Время и память

Колонка `time` в `results.csv` на эпохе 100 — 11102 с, 3 ч 5 мин. Стеночные часы процесса — 3 ч 5 мин 28 с.

`nvidia-smi` опрашивался раз в 30 с, 354 замера, файл [vram_samples.csv](vram_samples.csv). Пик занятой памяти — 3478 МиБ из 8192. Пик загрузки GPU — 63%. В строке прогресса тренер показывал около 1.85 ГБ своей аллокации; 3.5 ГБ по `nvidia-smi` включают рабочий стол.

Карта не была занята целиком. Ускорение через `workers` или `cache=disk` существует и в этот прогон сознательно не вносилось: это был бы другой запуск.

### 8. Чего этот отчёт не утверждает

- mAP50 0.329 — не качество детектора «вообще». Это YOLO11n на 640 при замороженном протоколе.
- Разбиение tiny / small / medium / large по предсказаниям не посчитано. Порог 1% площади из EDA сюда не подставляется.
- `imgsz=960`, другой batch и отключение mosaic — отдельные эксперименты. Здесь они не сравнивались.
- Test-dev не оценивался.
- Orange Pi в этот результат не входит.

---

## English

### 1. What was measured

One run, with no factor changed while it was going. YOLO11n, COCO pretrained weights, AdamW `lr0=0.001`, `weight_decay=0.0005`, AMP, seed 42, `deterministic=true`, batch 4, workers 2, patience 20, `max_det=902`. Control augmentations: mosaic 1.0, RandAugment, flip 0.5, translate 0.1, scale 0.5, HSV, erasing 0.4, `close_mosaic=10`. Mixup, cutmix, and copy-paste are off.

Config and the trainer arguments actually stored: [../reproducibility/baseline.yaml](../reproducibility/baseline.yaml), [../reproducibility/trainer-args.yaml](../reproducibility/trainer-args.yaml). Environment: [../gpu.md](../gpu.md), [../reproducibility/pip-freeze-2026-11-30.txt](../reproducibility/pip-freeze-2026-11-30.txt).

Validation is the official VisDrone2019-DET split: 548 images, 38759 boxes. Test-dev is not in that score. The two-epoch smoke test (mAP50 0.187) checked the pipeline. It is not the model score.

`best.pt` was selected by Ultralytics fitness, which is validation mAP50-95. The row below is that epoch of `results.csv`, not the last epoch.

### 2. Result

| | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Epoch 90, `best.pt` | 0.455 | 0.334 | 0.329 | 0.185 |
| Epoch 100, `last.pt` | 0.444 | 0.335 | 0.324 | 0.182 |

Patience is 20. The best epoch is 90, and only 10 epochs followed it, so early stopping did not fire. All 100 epochs ran.

`close_mosaic=10` turns mosaic off for epochs 91–100. At epoch 91, mAP50-95 drops from 0.185 to 0.183 and never passes epoch 90 again. The checkpoint is therefore not the last epoch.

A repeat validation of the same `best.pt` (`imgsz=640`, batch 8, `max_det=902`, 69 steps, matching the trainer) gives mAP50 0.32893 and mAP50-95 0.18513. The gap against the training log is in the fourth decimal. The class table below comes from that repeat. The four headline numbers come from `results.csv`, because those are the numbers that selected the checkpoint.

Full log: [results.csv](results.csv).

| Epoch | Time, s | Precision | Recall | mAP50 | mAP50-95 |
|---:|---:|---:|---:|---:|---:|
| 1 | 127 | 0.340 | 0.184 | 0.134 | 0.072 |
| 10 | 1121 | 0.356 | 0.280 | 0.248 | 0.134 |
| 20 | 2153 | 0.385 | 0.291 | 0.271 | 0.147 |
| 40 | 4295 | 0.421 | 0.316 | 0.301 | 0.167 |
| 60 | 6588 | 0.425 | 0.325 | 0.317 | 0.177 |
| 80 | 8888 | 0.447 | 0.336 | 0.324 | 0.182 |
| 90 | 10031 | 0.455 | 0.334 | 0.329 | 0.185 |
| 100 | 11102 | 0.444 | 0.335 | 0.324 | 0.182 |

### 3. Curves

Train and validation losses fall across all 100 epochs. Validation metrics flatten after about epoch 70: from epoch 80 to epoch 90, mAP50-95 gains 0.002. The step at epoch 91 is mosaic turning off, not a train/val split.

![Training curves](results.png)

Per-class PR, precision, recall, and F1:

![PR](BoxPR_curve.png)

![Precision](BoxP_curve.png)

![Recall](BoxR_curve.png)

![F1](BoxF1_curve.png)

### 4. Classes

The class mean hides that the model stands on car. Validation has 14064 cars out of 38759 boxes, and car mAP50 is 0.741. Bicycle mAP50 is 0.085 on 1287 boxes.

| Class | Boxes | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| car | 14064 | 0.621 | 0.759 | 0.741 | 0.493 |
| bus | 251 | 0.605 | 0.470 | 0.471 | 0.317 |
| van | 1975 | 0.489 | 0.357 | 0.377 | 0.252 |
| motor | 4886 | 0.481 | 0.385 | 0.373 | 0.147 |
| pedestrian | 8844 | 0.449 | 0.366 | 0.347 | 0.145 |
| truck | 750 | 0.493 | 0.281 | 0.292 | 0.184 |
| people | 5125 | 0.497 | 0.246 | 0.265 | 0.091 |
| tricycle | 1045 | 0.413 | 0.223 | 0.217 | 0.115 |
| awning-tricycle | 532 | 0.285 | 0.137 | 0.122 | 0.074 |
| bicycle | 1287 | 0.251 | 0.107 | 0.085 | 0.033 |
| all | 38759 | 0.458 | 0.333 | 0.329 | 0.185 |

The gap between mAP50 and mAP50-95 for pedestrian (0.347 versus 0.145) and motor (0.373 versus 0.147) means a box often clears IoU 0.5 and fails the stricter thresholds. Car localization is tighter: 0.741 versus 0.493.

Numbers: [per_class.csv](per_class.csv).

### 5. Confusion matrix

The Ultralytics matrix is greedy one-to-one matching at confidence 0.001 and IoU 0.5. It is not the precision operating point in the table above. Each column is normalized by the number of true boxes of that class and sums to 1. The `background` row is the share of true boxes left unmatched.

![Normalized confusion matrix](confusion_matrix_normalized.png)

![Confusion matrix, raw counts](confusion_matrix.png)

Correct-class share and miss share:

| True class | Correct class | Left unmatched | Where the rest goes |
|---|---:|---:|---|
| car | 0.835 | 0.137 | almost no class swap |
| pedestrian | 0.519 | 0.391 | 0.044 called people |
| motor | 0.516 | 0.247 | 0.112 called pedestrian |
| bus | 0.446 | 0.247 | 0.147 called car |
| truck | 0.345 | 0.203 | 0.323 called car |
| people | 0.312 | 0.399 | 0.178 called pedestrian |
| van | 0.289 | 0.126 | 0.555 called car |
| tricycle | 0.279 | 0.212 | 0.212 called motor |
| bicycle | 0.192 | 0.407 | 0.210 called motor |
| awning-tricycle | 0.132 | 0.235 | 0.306 called car |

Two different failures. The small non-car classes (pedestrian, people, bicycle) are mostly missed: about 40% of their boxes have no match. Classes that sit next to car are found and then absorbed by car: more than half of vans and a third of trucks. Bicycle and tricycle hand a share of predictions to motor.

Counts: [confusion_counts.csv](confusion_counts.csv). Fractions: [confusion_normalized.csv](confusion_normalized.csv).

### 6. Frames

Validation labels are on the left, `best.pt` predictions on the same batches are on the right. The labels fill the street. The model keeps sparse boxes and drops objects that are only a few dozen pixels across. That is the same fact as recall 0.33, shown on frames.

![Labels, batch 0](val_batch0_labels.jpg)

![Predictions, batch 0](val_batch0_pred.jpg)

![Labels, batch 1](val_batch1_labels.jpg)

![Predictions, batch 1](val_batch1_pred.jpg)

![Labels, batch 2](val_batch2_labels.jpg)

![Predictions, batch 2](val_batch2_pred.jpg)

Train box layout as the trainer recorded it:

![Train boxes](labels.jpg)

### 7. Time and memory

The `time` column of `results.csv` at epoch 100 is 11102 s, 3 h 5 min. Process wall clock was 3 h 5 min 28 s.

`nvidia-smi` was polled every 30 s, 354 samples, file [vram_samples.csv](vram_samples.csv). Peak memory in use was 3478 MiB of 8192. Peak GPU utilization was 63%. The trainer progress line showed about 1.85 GB of its own allocation; the 3.5 GB `nvidia-smi` figure includes the desktop.

The card was not full. A faster run via `workers` or `cache=disk` exists and was deliberately not applied here. That would have been a different launch.

### 8. What this report does not claim

- mAP50 0.329 is not a detector score in the abstract. It is YOLO11n at 640 under the frozen protocol.
- Tiny / small / medium / large scores on predictions are not computed. The 1% area cutoff from the EDA is not reused as that split.
- `imgsz=960`, a different batch, and mosaic turned off are separate experiments. They are not compared here.
- Test-dev was not evaluated.
- Orange Pi is not part of this result.
