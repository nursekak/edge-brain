# EXP-005: TensorRT FP16 и INT8

Протокол записан до сборки engine. Дообучение не начинается. Числа появятся в разделе 8 после замера.

The protocol is written before any engine is built. No training starts. Numbers go in section 8 after the measurement.

---

## Русский

### 1. Вопрос

Те же веса seed 42, другое исполнение. PyTorch fp16 на validation уже измерен. Вопрос: сохраняет ли TensorRT FP16 эту точность, и теряет ли TensorRT INT8 мелкие объекты на том же val.

Это замер выкладки, не утверждение «INT8 лучше».

### 2. Что меняется и что нет

Меняется один фактор: исполнение уже выбранных `best.pt`.

Чекпоинты не переобучаются:

- `experiments/detection/visdrone_yolo11n_baseline/weights/best.pt`, imgsz 640
- `experiments/detection/visdrone_yolo11n_imgsz960-2/weights/best.pt`, imgsz 960

Не меняются данные, split, seed обучения, гиперпараметры, test-dev. Engine и onnx в git не входят.

Два замера не смешиваются.

Точность. Статический engine той же rect-формы, что у необрезанной val ([../analysis/input-geometry.md](../analysis/input-geometry.md)): 384×672 при 640 и 576×992 при 960, batch 8. NMS в граф не запекается. Пороги val остаются `conf=0.001`, `iou=0.7`. Потолок `max_det` тот же, что у контроля: 10000 при 640 и 30000 при 960. Выгрузка обязана иметь `images_at_cap = 0`. Квадратный вход сюда не подставляется.

Скорость. Отдельный engine batch 1, квадратный imgsz, настройки [../../scripts/benchmark_inference.py](../../scripts/benchmark_inference.py): `conf=0.25`, `iou=0.7`, `max_det=300`. Сравнение с уже опубликованными 79.0 FPS при 640 и 71.9 FPS при 960. В правило точности скорость не входит.

На каждый чекпоинт четыре engine: FP16 и INT8, каждый в двух формах.

### 3. Калибровка INT8

Только train. `split=train`, `fraction=400`: первые 400 кадров отсортированного train. Список пишется рядом с engine. Кадр val или test-dev в списке останавливает экспорт. Скалярная доля в Ultralytics 8.4.223 применяется к train; пустой `split` у экспортёра по умолчанию означает val, поэтому `split` задаётся явно.

### 4. Метрики

- Основные: AP tiny и AP small по M2, разница «engine − PyTorch fp16».
- Контрольная: AP all по M2.
- Дополнительно: рабочая уверенность max-F1. Порог PyTorch на INT8 не переносится.
- Bootstrap: 1000 повторов, seed 20261201, те же кадры и те же веса, что у уже посчитанных выгрузок PyTorch. Сверка кода метрик с pycocotools и Octave повторно не гоняется.

### 5. Правила

Интервал — 95% перцентильный интервал парной разницы. «Падение» — верхняя граница меньше 0. «В пределах шума» — интервал содержит 0. «Рост» — нижняя граница больше 0.

Порядок на каждом чекпоинте:

1. Сначала FP16 engine против существующей PyTorch-выгрузки по AP tiny. Если интервал целиком ниже нуля, экспорт изменил модель. INT8 этого чекпоинта не читается, пока расхождение не разобрано.
2. Если FP16 в шуме или выше, тогда INT8 против той же PyTorch-выгрузки:
   - AP tiny падает — на этом val INT8 теряет мелкие объекты;
   - AP tiny в пределах шума — потери tiny по выборке val не видно;
   - AP tiny растёт — факт фиксируется и не называется улучшением детектора.

AP small и AP all читаются тем же правилом и не отменяют пункт про tiny. Формулировка «INT8 лучше FP16» не используется. Допустимо: «на этих весах seed 42 на validation VisDrone».

### 6. Ограничения

- Bootstrap измеряет разброс выборки val, не разброс обучения и не разброс калибровочной выборки.
- Валидатор для engine выключает `rect`. Все кадры val — 16:9, поэтому letterbox в ту же форму 384×672 или 576×992 совпадает с rect-батчем. Если пробный прогон покажет другую форму, замер точности останавливается и квадратный вход не подменяется.
- Числа RTX 3070 на Orange Pi и на другой версии TensorRT не переносятся. Engine собран на этой машине.

### 7. Что этот замер не запускает

Обучение не стартует. Незакрытый пункт протокола после записи результата — второй seed пары 640/960. Аугментация `scale` идёт следующим новым фактором после этого решения, не вместо него. ByteTrack и Orange Pi остаются вне блока.

---

## English

### 1. Question

The same seed-42 weights, a different runtime. PyTorch fp16 on validation is already measured. The question is whether TensorRT FP16 keeps that accuracy, and whether TensorRT INT8 loses small objects on the same val set.

This is a deployment measurement, not a claim that INT8 is better.

### 2. What changes and what does not

One factor changes: the runtime of the already selected `best.pt` files.

Checkpoints are not retrained:

- `experiments/detection/visdrone_yolo11n_baseline/weights/best.pt`, imgsz 640
- `experiments/detection/visdrone_yolo11n_imgsz960-2/weights/best.pt`, imgsz 960

Data, split, training seed, hyperparameters, and test-dev stay fixed. Engines and onnx files stay out of git.

Two measurements stay separate.

Accuracy. A static engine at the same rect shape as the uncut val ([../analysis/input-geometry.md](../analysis/input-geometry.md)): 384×672 at 640 and 576×992 at 960, batch 8. NMS is not baked into the graph. Val thresholds stay `conf=0.001`, `iou=0.7`. The `max_det` cap matches the control: 10000 at 640 and 30000 at 960. The capture must have `images_at_cap = 0`. A square input is not substituted here.

Speed. A separate batch-1 engine, square imgsz, with the settings in [../../scripts/benchmark_inference.py](../../scripts/benchmark_inference.py): `conf=0.25`, `iou=0.7`, `max_det=300`. Compared with the published 79.0 FPS at 640 and 71.9 FPS at 960. Speed is not part of the accuracy rule.

Each checkpoint gets four engines: FP16 and INT8, each in both shapes.

### 3. INT8 calibration

Train only. `split=train`, `fraction=400`: the first 400 images of the sorted train list. The list is written next to the engine. A val or test-dev frame in that list aborts the export. In Ultralytics 8.4.223 a scalar fraction applies to train; an empty exporter `split` defaults to val, so `split` is set explicitly.

### 4. Metrics

- Primary: M2 AP tiny and AP small, difference "engine − PyTorch fp16".
- Control: M2 AP all.
- Also reported: the max-F1 operating confidence. A PyTorch threshold is not reused on INT8.
- Bootstrap: 1000 resamples, seed 20261201, the same images and the same weights as the existing PyTorch captures. The metric code is not re-checked against pycocotools and Octave.

### 5. Rules

The interval is the 95% percentile interval of the paired difference. "Decrease": the upper bound is below 0. "Within noise": the interval contains 0. "Increase": the lower bound is above 0.

Order on each checkpoint:

1. FP16 engine against the existing PyTorch capture on AP tiny first. If the interval lies entirely below zero, the export changed the model. INT8 for that checkpoint is not interpreted until the gap is understood.
2. If FP16 is within noise or higher, INT8 is compared with the same PyTorch capture:
   - AP tiny decreases — on this val, INT8 loses tiny objects;
   - AP tiny within noise — no tiny-object loss is visible in the val sample;
   - AP tiny increases — the fact is recorded and is not called a better detector.

AP small and AP all are read with the same rule and do not override the tiny clause. The phrase "INT8 is better than FP16" is not used. Allowed: "on these seed-42 weights on VisDrone validation".

### 6. Limits

- The bootstrap measures validation sampling spread, not training spread and not calibration-sample spread.
- The engine validator turns `rect` off. Every val frame is 16:9, so letterboxing into the same 384×672 or 576×992 shape matches the rect batch. If the smoke run shows a different shape, the accuracy measurement stops and a square input is not substituted.
- RTX 3070 numbers do not transfer to the Orange Pi or to another TensorRT build. The engine is built on this machine.

### 7. What this measurement does not start

Training does not start. After the result is written, the open protocol item is a second seed of the 640/960 pair. The `scale` augmentation is the next new factor after that decision, not a substitute for it. ByteTrack and the Orange Pi stay outside this block.

### 8. Результат / Result

Снято 1 декабря 2026 года на RTX 3070. TensorRT 10.16.1.11, Ultralytics 8.4.223, `workspace` 2 GiB, статический граф, `simplify=False`, NMS в граф не входил. Входной binding engine — FP32; FP16 и INT8 относятся к счёту внутри графа. Экспортёр оставляет 26 слоёв головы вне INT8: sigmoid головы в FP32, часть свёрток головы в FP16. Калибровка INT8 — первые 400 кадров отсортированного train, ни одного кадра val или test-dev. Файл `labels/train.cache`, который экспортёр перезаписал этими 400 кадрами, удалён.

Recorded on 1 December 2026 on the RTX 3070. TensorRT 10.16.1.11, Ultralytics 8.4.223, `workspace` 2 GiB, static graph, `simplify=False`, NMS not in the graph. The engine input binding is FP32; FP16 and INT8 name the compute inside the graph. The exporter keeps 26 head layers out of INT8: the head sigmoid stays FP32, and part of the head convolutions stay FP16. INT8 calibration is the first 400 images of the sorted train list, with no val or test-dev frame. The `labels/train.cache` file the exporter rewrote with those 400 images was deleted.

Валидатор для engine выключает `rect`. Все 548 кадров val легли в форму контроля: 384×672 при 640 и 576×992 при 960, batch 8. `images_at_cap = 0` на всех четырёх выгрузках. M1 совпал с AP валидатора (расхождение 0, ни одного несовпавшего детекта). Повторной сверки с pycocotools и Octave не было.

The engine validator turns `rect` off. All 548 val frames landed on the control shape: 384×672 at 640 and 576×992 at 960, batch 8. `images_at_cap = 0` on all four captures. M1 matched the validator AP (difference 0, no mismatched detection). pycocotools and Octave were not run again.

Разница ниже — «engine − PyTorch fp16», парный bootstrap, 1000 повторов, seed 20261201. Поле `decision` у `compare_runs.py` считает правила EXP-002 и здесь не используется. В json записано поле `reading`.

The differences below are "engine − PyTorch fp16", paired bootstrap, 1000 resamples, seed 20261201. The `decision` field of `compare_runs.py` applies the EXP-002 rules and is not used here. The json files carry a `reading` field.

| Чекпоинт | Исполнение | AP tiny | AP small | AP all | Чтение |
|---|---|---|---|---|---|
| 640 | FP16 | +0.0047 [0.0002, 0.0091] | +0.0058 [0.0007, 0.0115] | +0.0052 [0.0019, 0.0086] | tiny выше нуля; INT8 читается |
| 640 | INT8 | −0.0028 [−0.0072, 0.0011] | −0.0058 [−0.0105, −0.0011] | −0.0058 [−0.0095, −0.0023] | tiny в шуме; small и all ниже нуля |
| 960 | FP16 | +0.0032 [−0.0011, 0.0070] | +0.0105 [0.0046, 0.0166] | +0.0040 [0.0006, 0.0073] | tiny в шуме; INT8 читается |
| 960 | INT8 | −0.0057 [−0.0110, −0.0012] | −0.0008 [−0.0068, 0.0049] | −0.0078 [−0.0112, −0.0045] | tiny ниже нуля; small в шуме; all ниже нуля |

| Checkpoint | Runtime | AP tiny | AP small | AP all | Reading |
|---|---|---|---|---|---|
| 640 | FP16 | +0.0047 [0.0002, 0.0091] | +0.0058 [0.0007, 0.0115] | +0.0052 [0.0019, 0.0086] | tiny above zero; INT8 is read |
| 640 | INT8 | −0.0028 [−0.0072, 0.0011] | −0.0058 [−0.0105, −0.0011] | −0.0058 [−0.0095, −0.0023] | tiny within noise; small and all below zero |
| 960 | FP16 | +0.0032 [−0.0011, 0.0070] | +0.0105 [0.0046, 0.0166] | +0.0040 [0.0006, 0.0073] | tiny within noise; INT8 is read |
| 960 | INT8 | −0.0057 [−0.0110, −0.0012] | −0.0008 [−0.0068, 0.0049] | −0.0078 [−0.0112, −0.0045] | tiny below zero; small within noise; all below zero |

На весах 640 FP16 не роняет AP tiny: интервал выше нуля. Рост записан и не называется улучшением детектора. Поэтому INT8 этого чекпоинта читается. У INT8 AP tiny содержит ноль: потери tiny по выборке val не видно. AP small и AP all целиком ниже нуля.

На весах 960 FP16 AP tiny в пределах шума, INT8 читается. У INT8 AP tiny целиком ниже нуля: на этом val INT8 теряет мелкие объекты. AP small в шуме, AP all ниже нуля.

On the 640 weights, FP16 does not drop AP tiny: the interval lies above zero. The increase is recorded and is not called a better detector, so INT8 for that checkpoint is read. For INT8, AP tiny contains zero: no tiny-object loss is visible on this val sample. AP small and AP all lie entirely below zero.

On the 960 weights, FP16 AP tiny is within noise, so INT8 is read. For INT8, AP tiny lies entirely below zero: on this val, INT8 loses tiny objects. AP small is within noise, and AP all is below zero.

Рабочая уверенность max-F1. Порог PyTorch на engine не переносится.

| Чекпоинт | PyTorch | TensorRT FP16 | TensorRT INT8 |
|---|---:|---:|---:|
| 640 | 0.190 | 0.181 | 0.176 |
| 960 | 0.216 | 0.224 | 0.203 |

Max-F1 operating confidence. A PyTorch threshold is not copied onto an engine.

Скорость — отдельный замер, batch 1, квадратный imgsz, те же настройки predict, что у опубликованных 79.0 и 71.9 FPS (время stages). В правило точности она не входит. Wall добавляет чтение JPEG и остаётся близко к PyTorch, потому что при batch 1 сеть больше не занимает почти весь вызов.

Speed is a separate measurement, batch 1, square imgsz, the same predict settings as the published 79.0 and 71.9 FPS (stages time). It is not part of the accuracy rule. Wall time adds JPEG decode and stays near the PyTorch figure, because at batch 1 the network is no longer most of the call.

| imgsz | PyTorch FPS | FP16 FPS | INT8 FPS | FP16 сеть, мс | INT8 сеть, мс |
|---:|---:|---:|---:|---:|---:|
| 640 | 79.0 | 159.2 | 163.3 | 2.28 | 1.72 |
| 960 | 71.9 | 119.5 | 135.9 | 3.08 | 2.48 |

| imgsz | PyTorch FPS | FP16 FPS | INT8 FPS | FP16 network, ms | INT8 network, ms |
|---:|---:|---:|---:|---:|---:|
| 640 | 79.0 | 159.2 | 163.3 | 2.28 | 1.72 |
| 960 | 71.9 | 119.5 | 135.9 | 3.08 | 2.48 |

Источники / sources: [exp005](exp005).

### 9. Следующий пункт / Next item

На момент записи этого файла второй seed не запускался. Сейчас он идёт: [EXP-006-second-seed.md](EXP-006-second-seed.md), старт 2026-12-01, чтения ещё нет. Аугментация `scale` — следующий новый фактор после этого решения, не вместо него. ByteTrack и Orange Pi остаются вне блока.

When this file was written, the second seed had not been started. It is running now: [EXP-006-second-seed.md](EXP-006-second-seed.md), started 2026-12-01, with no reading yet. The `scale` augmentation is the next new factor after that decision, not a substitute for it. ByteTrack and the Orange Pi stay outside this block.
