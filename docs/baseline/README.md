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

### 8. Пределы детекций: validation baseline была слегка обрезана

Скрипт `scripts/audit_val_limits.py`, данные: [max_det_sensitivity.csv](max_det_sensitivity.csv), [max_det_audit.json](max_det_audit.json).

| `max_det` запрошен | применён | кадров на пределе | mAP50 | mAP50-95 |
|---:|---:|---:|---:|---:|
| 100 | 100 | 542 | 0.2798 | 0.1660 |
| 300 | 317 | 508 | 0.3185 | 0.1809 |
| 301 | 301 | 510 | 0.3179 | 0.1806 |
| 500 | 500 | 486 | 0.3245 | 0.1831 |
| 902 | 902 | 445 | 0.3286 | 0.1844 |
| 2000 | 2000 | 184 | 0.3302 | 0.1850 |
| 10000 | 10000 | 0 | 0.3304 | 0.1850 |

- `max_det=902` действительно доходит до NMS validation. Но при `conf=0.001` NMS оставляет больше 902 рамок на 445 кадрах из 548. Отрезаются самые неуверенные детекции: precision и recall в точке максимума F1 начиная с 500 не меняются (0.457 и 0.332). mAP50-95 занижен на 0.0006, mAP50 — на 0.0018.
- `max_nms=30000` не срабатывает: кандидатов на кадр максимум 6928. Лимит NMS по времени не сработал ни разу. Голова `Detect` в `best.pt` не end2end.
- 300 — особое значение: Ultralytics поднимает его до 317, максимума разметки на кадр val. Явное 301 остаётся 301.
- Хуки замера результат не меняют: прогон без них совпал побитно.
- 0.18466 из `results.csv` (эпоха 90) считались на EMA-весах в fp32 без слияния Conv+BN. Тем же путём, что у тренера, `best.pt` даёт 0.18439; standalone validation в fp16 со слиянием — 0.18445. `best.pt` хранит EMA в fp16, поэтому побитно повторить 0.18466 из файла нельзя; расхождение 0.0003.
- Все дальнейшие метрики считаются по выгрузке с `max_det=10000`, без усечения. Обучение и выбор `best.pt` не менялись.

### 9. Три метрики и их сверка

Спецификация: [../eval/metrics-spec.md](../eval/metrics-spec.md). Сверка: [evaluator_parity.md](evaluator_parity.md).

| Метрика | Значение | Сверка |
|---|---:|---|
| M1 Ultralytics parity, mAP50-95 / mAP50 | 0.1850 / 0.3304 | 0 расхождений с валидатором на 940965 детекциях |
| M2 COCO-style, AP / AP50, `maxDets=500` | 0.1851 / 0.3305 | совпадение с `pycocotools` на 548 кадрах |
| M3 тулкит VisDrone, `AP_all` / AP50 | 18.76% / 34.89% | совпадение с тулкитом под Octave на 50 кадрах |

M1 и M2 почти равны: сопоставление в Ultralytics 8.4 устроено как в COCO. Отличаются предел (на кадр против на кадр и класс), координаты и правило равного IoU.

M3 выше по построению, причины не разложены количественно:

- тулкит удаляет детекции, которые не меньше чем наполовину лежат в зонах ignored;
- среднее взвешено числом кадров с классом;
- AP считается по VOC по всем точкам.

### 10. Качество по размерам

M2, `maxDets=500`, 95% интервал bootstrap по кадрам val (1000 повторов). Числа рамок посчитаны по полуоткрытым бинам; COCO включает границы в оба соседних бина.

| Размер, площадь в пикселях исходного кадра | Рамок val | AP | AP50 | AR | Интервал AP |
|---|---:|---:|---:|---:|---|
| tiny `< 16²` | 11950 | 0.045 | 0.129 | 0.172 | [0.040, 0.053] |
| small `16²–32²` | 14625 | 0.134 | 0.298 | 0.357 | [0.128, 0.144] |
| medium `32²–96²` | 11116 | 0.280 | 0.473 | 0.542 | [0.269, 0.296] |
| large `≥ 96²` | 1068 | 0.449 | 0.583 | 0.687 | [0.419, 0.543] |
| coco_small `< 32²` | 26575 | 0.098 | 0.226 | 0.284 | [0.093, 0.105] |
| all | 38759 | 0.185 | 0.331 | 0.389 | [0.177, 0.195] |

AP tiny в 10 раз ниже AP large. Почти 70% рамок val — tiny и small, и на них AP 0.045 и 0.134.

Правило площади COCO на tiny исключило 674707 непарных детекций, которые модель поставила с площадью вне tiny ([eval/m2_by_area.csv](eval/m2_by_area.csv)). Значит, AP tiny описывает качество на tiny-объектах без штрафа за FP других размеров.

По классам: [eval/m2_class_ap.csv](eval/m2_class_ap.csv). На tiny у car AP 0.131, у остальных классов 0.013–0.077.

### 11. Ошибки в рабочей точке

Рабочая точка — уверенность 0.190, максимум средней F1, как на `BoxF1_curve.png`. Сопоставление COCO при IoU 0.5. Таблицы: [eval/fn_by_class_size.csv](eval/fn_by_class_size.csv), [eval/fp_by_class_type.csv](eval/fp_by_class_type.csv), [eval/fp_by_size_type.csv](eval/fp_by_size_type.csv).

TP 18516, FP 15807, FN 20243.

| Размер | Рамок | Пропущено | Recall | Доля всех FN |
|---|---:|---:|---:|---:|
| tiny | 11950 | 9651 | 0.19 | 48% |
| small | 14625 | 7674 | 0.48 | 38% |
| medium | 11116 | 2794 | 0.75 | 14% |
| large | 1068 | 124 | 0.88 | 0.6% |

86% пропусков приходятся на tiny и small.

| Тип FP | Число | Доля |
|---|---:|---:|
| путаница класса | 4897 | 31% |
| фон | 4633 | 29% |
| локализация, IoU 0.1–0.5 | 3542 | 22% |
| дубль | 2735 | 17% |

Самые уверенные FP — почти все путаница car и van. 1319 FP (8%) лежат в зонах ignored: тулкит VisDrone их бы удалил.

32 случайных пропуска tiny и small:

![FN tiny и small](eval/fn_tiny_small.jpg)

32 самых уверенных FP; подпись — тип, класс детекции, уверенность:

![Самые уверенные FP](eval/fp_most_confident.jpg)

### 12. Цена инференса

RTX 3070, batch 1, fp16, настройки predict (`conf=0.25`, `iou=0.7`):

- предобработка 1.6 мс, сеть 9.3 мс, NMS 1.7 мс;
- вместе 12.7 мс, это 79 кадров/с; P95 14.5 мс;
- с чтением JPEG — 17.3 мс, P95 21.0 мс;
- пик памяти инференса 44 МиБ.

При batch 1 время сети упирается в запуск ядер: на validation с batch 8 сеть тратит 1.5 мс на кадр. Данные: [../experiments/benchmark_visdrone_yolo11n_baseline.json](../experiments/benchmark_visdrone_yolo11n_baseline.json).

### 13. Чего этот отчёт не утверждает

- mAP50 0.329 — не качество детектора «вообще». Это YOLO11n на 640 при замороженном протоколе.
- AP по размерам — это семантика COCO area ranges с ограничением из раздела 10, а не полное качество на мелких объектах.
- `imgsz=960`, другой batch и отключение mosaic — отдельные эксперименты. Протокол EXP-002: [../experiments/EXP-002-imgsz960.md](../experiments/EXP-002-imgsz960.md).
- Один seed: интервалы bootstrap описывают выборку val, а не разброс обучения.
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

### 8. Detection limits: baseline validation was slightly truncated

Script `scripts/audit_val_limits.py`, data: [max_det_sensitivity.csv](max_det_sensitivity.csv), [max_det_audit.json](max_det_audit.json).

| `max_det` requested | applied | images at cap | mAP50 | mAP50-95 |
|---:|---:|---:|---:|---:|
| 100 | 100 | 542 | 0.2798 | 0.1660 |
| 300 | 317 | 508 | 0.3185 | 0.1809 |
| 301 | 301 | 510 | 0.3179 | 0.1806 |
| 500 | 500 | 486 | 0.3245 | 0.1831 |
| 902 | 902 | 445 | 0.3286 | 0.1844 |
| 2000 | 2000 | 184 | 0.3302 | 0.1850 |
| 10000 | 10000 | 0 | 0.3304 | 0.1850 |

- `max_det=902` does reach validation NMS. At `conf=0.001`, though, NMS keeps more than 902 boxes on 445 of 548 images. The cut drops the least confident detections: precision and recall at the max-F1 point stop changing from 500 up (0.457 and 0.332). mAP50-95 was understated by 0.0006 and mAP50 by 0.0018.
- `max_nms=30000` never triggers: the largest per-image candidate count is 6928. The NMS time limit never fired. The `Detect` head in `best.pt` is not end2end.
- 300 is special: Ultralytics raises it to 317, the per-image label maximum on val. An explicit 301 stays 301.
- The measuring hooks do not change the result: a run without them matched bit for bit.
- The 0.18466 in `results.csv` (epoch 90) came from fp32 EMA weights with Conv and BN unfused. The trainer's own path on `best.pt` gives 0.18439; standalone fp16 validation with fusion gives 0.18445. `best.pt` stores the EMA in fp16, so 0.18466 cannot be reproduced bit for bit from the file; the gap is 0.0003.
- Every metric below uses a capture with `max_det=10000`, uncut. Training and the choice of `best.pt` were not changed.

### 9. Three metrics and their parity

Spec: [../eval/metrics-spec.md](../eval/metrics-spec.md). Parity: [evaluator_parity.md](evaluator_parity.md).

| Metric | Value | Parity |
|---|---:|---|
| M1 Ultralytics parity, mAP50-95 / mAP50 | 0.1850 / 0.3304 | 0 mismatches with the validator on 940965 detections |
| M2 COCO-style, AP / AP50, `maxDets=500` | 0.1851 / 0.3305 | matches `pycocotools` on 548 images |
| M3 VisDrone toolkit, `AP_all` / AP50 | 18.76% / 34.89% | matches the toolkit under Octave on 50 images |

M1 and M2 are close because Ultralytics 8.4 matching follows COCO. They differ in the cap (per image versus per image and class), in coordinates, and in the equal-IoU rule.

M3 is higher by construction; the causes are not split out numerically:

- the toolkit drops detections that lie at least half inside ignored regions;
- the mean is weighted by the number of images containing each class;
- AP is VOC all-point.

### 10. Quality by size

M2, `maxDets=500`, 95% interval from the image bootstrap on val (1000 resamples). Box counts use half-open bins; COCO puts a boundary box in both neighbouring bins.

| Size, area in original-image pixels | Val boxes | AP | AP50 | AR | AP interval |
|---|---:|---:|---:|---:|---|
| tiny `< 16²` | 11950 | 0.045 | 0.129 | 0.172 | [0.040, 0.053] |
| small `16²–32²` | 14625 | 0.134 | 0.298 | 0.357 | [0.128, 0.144] |
| medium `32²–96²` | 11116 | 0.280 | 0.473 | 0.542 | [0.269, 0.296] |
| large `≥ 96²` | 1068 | 0.449 | 0.583 | 0.687 | [0.419, 0.543] |
| coco_small `< 32²` | 26575 | 0.098 | 0.226 | 0.284 | [0.093, 0.105] |
| all | 38759 | 0.185 | 0.331 | 0.389 | [0.177, 0.195] |

AP tiny is a tenth of AP large. Almost 70% of val boxes are tiny or small, and their AP is 0.045 and 0.134.

On tiny, the COCO area rule excluded 674707 unmatched detections that the model sized outside tiny ([eval/m2_by_area.csv](eval/m2_by_area.csv)). AP tiny therefore measures quality on tiny objects without a penalty for false positives of other sizes.

Per class: [eval/m2_class_ap.csv](eval/m2_class_ap.csv). On tiny, car AP is 0.131; every other class is 0.013–0.077.

### 11. Errors at the operating point

The operating point is confidence 0.190, the maximum of mean F1, as on `BoxF1_curve.png`. COCO matching at IoU 0.5. Tables: [eval/fn_by_class_size.csv](eval/fn_by_class_size.csv), [eval/fp_by_class_type.csv](eval/fp_by_class_type.csv), [eval/fp_by_size_type.csv](eval/fp_by_size_type.csv).

TP 18516, FP 15807, FN 20243.

| Size | Boxes | Missed | Recall | Share of all FN |
|---|---:|---:|---:|---:|
| tiny | 11950 | 9651 | 0.19 | 48% |
| small | 14625 | 7674 | 0.48 | 38% |
| medium | 11116 | 2794 | 0.75 | 14% |
| large | 1068 | 124 | 0.88 | 0.6% |

86% of misses are tiny or small.

| FP type | Count | Share |
|---|---:|---:|
| class confusion | 4897 | 31% |
| background | 4633 | 29% |
| localization, IoU 0.1–0.5 | 3542 | 22% |
| duplicate | 2735 | 17% |

The most confident false positives are almost all car versus van. 1319 false positives (8%) sit in ignored regions and would be dropped by the VisDrone toolkit.

32 random tiny and small misses:

![FN tiny and small](eval/fn_tiny_small.jpg)

The 32 most confident false positives; caption is type, detected class, confidence:

![Most confident FP](eval/fp_most_confident.jpg)

### 12. Inference cost

RTX 3070, batch 1, fp16, predict settings (`conf=0.25`, `iou=0.7`):

- preprocessing 1.6 ms, network 9.3 ms, NMS 1.7 ms;
- 12.7 ms in total, which is 79 frames per second; P95 14.5 ms;
- with JPEG decode, 17.3 ms and P95 21.0 ms;
- peak inference memory 44 MiB.

At batch 1 network time is bound by kernel launches: at batch 8 in validation the network takes 1.5 ms per image. Data: [../experiments/benchmark_visdrone_yolo11n_baseline.json](../experiments/benchmark_visdrone_yolo11n_baseline.json).

### 13. What this report does not claim

- mAP50 0.329 is not a detector score in the abstract. It is YOLO11n at 640 under the frozen protocol.
- AP by size is COCO area-range semantics with the limit stated in section 10, not complete small-object quality.
- `imgsz=960`, a different batch, and mosaic turned off are separate experiments. EXP-002 protocol: [../experiments/EXP-002-imgsz960.md](../experiments/EXP-002-imgsz960.md).
- One seed: bootstrap intervals describe the val sample, not training spread.
- Test-dev was not evaluated.
- Orange Pi is not part of this result.
