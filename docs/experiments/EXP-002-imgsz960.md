# EXP-002: imgsz 960

Протокол записан до полного прогона. Прогон seed 42 завершён: 99 эпох, early stopping. Решение по разделу 5 — гипотеза поддержана. Числа: [comparison.md](comparison.md), [EXP-002-result.json](EXP-002-result.json).

The protocol was written before the full run. The seed-42 run has finished: 99 epochs, early stopping. The section 5 decision is hypothesis supported. Numbers: [comparison.md](comparison.md), [EXP-002-result.json](EXP-002-result.json).

---

## Русский

### 1. Гипотеза

На 640 у 45% рамок val короткая сторона меньше 8 px, у pedestrian — у 73% ([../analysis/input-geometry.md](../analysis/input-geometry.md)). При 960 площадь каждого объекта на входе ровно в 2.25 раза больше. Гипотеза: это поднимет AP tiny и AP small.

### 2. Что меняется и что нет

Меняется один фактор: `image_size` 640 → 960. Конфиг — [../../configs/train/exp002_imgsz960.yaml](../../configs/train/exp002_imgsz960.yaml), он отличается от [../../configs/train/baseline.yaml](../../configs/train/baseline.yaml) только этим полем и именем прогона.

Не меняются:

- YOLO11n и веса COCO
- AdamW, `lr0=0.001`, `weight_decay=0.0005`, AMP
- batch 4, workers 2
- аугментации: mosaic 1.0, `close_mosaic=10`, RandAugment, flip, translate, scale 0.5, HSV, erasing
- seed 42, `deterministic=true`, 100 эпох, patience 20
- данные, split и окружение ([../reproducibility/](../reproducibility/))
- `max_det=902` при обучении. Это значит, что `best.pt` выбирается по тому же, слегка обрезанному fitness, что у baseline. Итоговое сравнение этим пределом не ограничено (раздел 4)

### 3. Метрики

- Основные: AP tiny и AP small по M2 (COCO-style, `maxDets=500`, [../eval/metrics-spec.md](../eval/metrics-spec.md)).
- Контрольная: AP all по M2.
- Дополнительно: M1 mAP50-95, M3 `AP_all`, AR tiny, FPS и задержка P95, пик VRAM.

### 4. Порядок оценки

1. Аудит пределов на модели 960: `scripts/audit_val_limits.py --imgsz 960`. Кандидатов на кадр будет больше, чем на 640, поэтому основной предел выгрузки поднимается выше их максимума; скрипт останавливается, если выгрузка всё ещё обрезана.
2. `scripts/evaluate.py` на выгрузке 960: M1, M2, M3, сверка, ошибки, bootstrap.
3. `scripts/compare_runs.py --a <baseline> --b <imgsz960>`: парные разницы и решение по разделу 5.
4. `scripts/benchmark_inference.py --imgsz 960`.

Обе модели оцениваются на одних 548 кадрах val, в одном порядке, с одним seed bootstrap (20261201, 1000 повторов). Разница считается на одинаковых выборках кадров.

### 5. Правила решения

Интервал — 95% перцентильный интервал разницы «960 − 640» по парному bootstrap.

- «рост» — нижняя граница интервала больше 0
- «падение» — верхняя граница меньше 0
- «в пределах шума» — интервал содержит 0

Правила проверяются по порядку, срабатывает первое подходящее:

1. AP tiny падает — гипотеза не подтверждена.
2. AP tiny в пределах шума — данных недостаточно, что бы ни было с small и all.
3. AP tiny растёт, AP all падает — компромисс разрешения.
4. AP tiny растёт, AP small растёт — гипотеза поддержана.
5. AP tiny растёт, AP small не растёт — частичная поддержка.

Формулировка «960 лучше 640» не используется. Допустимо: «на прогоне seed 42 на validation VisDrone».

### 6. Ограничения

- Один seed. Bootstrap оценивает разброс выборки val, а не разброс обучения. Второй seed пары 640/960 записан отдельно и запущен 2026-12-01, чтения ещё нет: [EXP-006-second-seed.md](EXP-006-second-seed.md). Раздел 5 и таблица seed 42 этим не переписываются.
- Обучение при 960 — это не только больший объект: при обучении `RandomPerspective` с `scale=0.5` уменьшает часть кадров, а mosaic собирает четыре кадра. Эти шаги одинаковы в обоих прогонах.
- test-dev не используется.

### 7. Smoke, 2 эпохи

Проверялись только память и скорость; метрики двух эпох результатом не считаются.

| | Smoke 640 | Smoke 960 |
|---|---:|---:|
| batch | 4 | 4 |
| Время двух эпох, с | 243 | 284 |
| Память тренера (`GPU_mem`) | 1.67 ГБ | 3.71 ГБ |
| Пик `nvidia-smi`, МиБ из 8192 | нет замера | 4838 (опрос раз в 5 с, с рабочим столом) |
| Загрузка GPU, медиана / пик | нет замера | 64% / 76% |

batch 4 при 960 помещается с запасом около 3.3 ГБ, протокол не меняется. Оценка полного прогона: эпоха примерно на 17% дольше, около 3.5–4 часов на 100 эпох.

### 8. Условия полного прогона

| Условие | Статус |
|---|---|
| Спецификация метрик проверена тобой | построчно не разбиралась |
| Аудит `max_det` и NMS baseline | готово, [../baseline/max_det_sensitivity.csv](../baseline/max_det_sensitivity.csv) |
| Сверка M1 и M2 | пройдена, [../baseline/evaluator_parity.md](../baseline/evaluator_parity.md) |
| Smoke 960 при batch 4 | пройден |
| Подтверждение запуска | да, прогон выполнен |

Команда:

```powershell
. .\scripts\use_d_drive_cache.ps1
.\.venv\Scripts\python.exe scripts\train_baseline.py --config configs\train\exp002_imgsz960.yaml
```

### 9. Результат прогона seed 42

Каталог: `experiments/detection/visdrone_yolo11n_imgsz960-2`. Суффикс `-2` появился потому, что каталог без него уже занимал файл опроса VRAM, а `exist_ok` выключен. Факторы те же, что в разделе 2.

- В `results.csv` 99 эпох. Лучшая по mAP50-95 — 79 (0.25452 в логе обучения, при `max_det=902`). Patience 20 остановил прогон до эпохи 100.
- Время тренера: 12587 с. Пик `nvidia-smi`: 6755 МиБ из 8192, опрос раз в 30 с, вместе с рабочим столом. Пик загрузки GPU: 80%.
- Аудит на 960 ([exp002/max_det_sensitivity.csv](exp002/max_det_sensitivity.csv)): кандидатов до NMS до 10690, в NMS вошли все, предупреждений по лимиту времени нет, `end2end` выключен. При `max_det=902` кадр режется на 431 изображении из 548 (mAP50-95 0.2542). Необрезанная выгрузка — `max_det=30000`: максимум 7063 бокса на кадр, `images_at_cap` = 0, mAP50-95 0.2552. Сравнение использует её.
- Сверка выгрузки 960: M1 совпала с валидатором (0 расхождений), M2 с `pycocotools` на всех 548 кадрах (разница 0), M3 с тулкитом под Octave на 50 кадрах (максимальная разница 4.6e-14).

Сработало правило 4. На прогоне seed 42 на validation VisDrone:

- AP tiny: +0.0407 [0.0350, 0.0478]
- AP small: +0.0713 [0.0637, 0.0789]
- AP all: +0.0706 [0.0654, 0.0761]

AP large в пределах шума: +0.0563 [−0.0163, 0.1290]. В правило он не входил.

Цена на этой машине: инференс batch 1, fp16 — 71.9 FPS по стадиям против 79.0 у 640, p95 стадий 17.8 мс против 14.5. Память обучения 6755 МиБ против 3478.

Один seed. Bootstrap измеряет разброс выборки val, не разброс обучения. Второй seed не запускался.

---

## English

### 1. Hypothesis

At 640, 45% of val boxes have a short side under 8 px, and 73% for pedestrian ([../analysis/input-geometry.md](../analysis/input-geometry.md)). At 960 every object's input area is exactly 2.25 times larger. Hypothesis: this raises AP tiny and AP small.

### 2. What changes and what does not

One factor changes: `image_size` 640 → 960. The config is [../../configs/train/exp002_imgsz960.yaml](../../configs/train/exp002_imgsz960.yaml); it differs from [../../configs/train/baseline.yaml](../../configs/train/baseline.yaml) only in that field and the run name.

Held fixed:

- YOLO11n and COCO weights
- AdamW, `lr0=0.001`, `weight_decay=0.0005`, AMP
- batch 4, workers 2
- augmentation: mosaic 1.0, `close_mosaic=10`, RandAugment, flip, translate, scale 0.5, HSV, erasing
- seed 42, `deterministic=true`, 100 epochs, patience 20
- data, split, and environment ([../reproducibility/](../reproducibility/))
- `max_det=902` during training. `best.pt` is therefore selected by the same slightly truncated fitness as the baseline. The final comparison is not limited by that cap (section 4)

### 3. Metrics

- Primary: AP tiny and AP small from M2 (COCO-style, `maxDets=500`, [../eval/metrics-spec.md](../eval/metrics-spec.md)).
- Control: M2 AP all.
- Also reported: M1 mAP50-95, M3 `AP_all`, AR tiny, FPS and P95 latency, peak VRAM.

### 4. Evaluation order

1. Limit audit on the 960 model: `scripts/audit_val_limits.py --imgsz 960`. There will be more candidates per image than at 640, so the capture cap is raised above their maximum; the script stops if the capture is still cut.
2. `scripts/evaluate.py` on the 960 capture: M1, M2, M3, parity, errors, bootstrap.
3. `scripts/compare_runs.py --a <baseline> --b <imgsz960>`: paired differences and the section 5 decision.
4. `scripts/benchmark_inference.py --imgsz 960`.

Both models are scored on the same 548 val images, in the same order, with the same bootstrap seed (20261201, 1000 resamples). Differences are taken on identical image resamples.

### 5. Decision rules

The interval is the 95% percentile interval of the "960 − 640" difference from the paired bootstrap.

- "increase": the lower bound is above 0
- "decrease": the upper bound is below 0
- "within noise": the interval contains 0

Rules are checked in order; the first that applies decides:

1. AP tiny decreases — hypothesis not supported.
2. AP tiny within noise — insufficient evidence, whatever small and all do.
3. AP tiny increases and AP all decreases — resolution trade-off.
4. AP tiny increases and AP small increases — hypothesis supported.
5. AP tiny increases and AP small does not — partial support.

The phrase "960 is better than 640" is not used. Allowed: "on the seed-42 run on VisDrone validation".

### 6. Limits

- One seed. The bootstrap measures validation sampling spread, not training spread. A second seed of the 640/960 pair is written separately and was started on 2026-12-01; there is no reading yet: [EXP-006-second-seed.md](EXP-006-second-seed.md). Section 5 and the seed-42 table are not rewritten by that.
- Training at 960 is not only a larger object: `RandomPerspective` with `scale=0.5` shrinks some frames, and mosaic combines four frames. Those steps are identical in both runs.
- test-dev is not used.

### 7. Smoke, 2 epochs

Only memory and speed were checked; two-epoch metrics are not a result.

| | Smoke 640 | Smoke 960 |
|---|---:|---:|
| batch | 4 | 4 |
| Two-epoch time, s | 243 | 284 |
| Trainer memory (`GPU_mem`) | 1.67 GB | 3.71 GB |
| `nvidia-smi` peak, MiB of 8192 | not sampled | 4838 (5 s polling, desktop included) |
| GPU utilization, median / peak | not sampled | 64% / 76% |

Batch 4 at 960 fits with about 3.3 GB to spare, so the protocol stands. Full-run estimate: about 17% longer per epoch, roughly 3.5–4 hours for 100 epochs.

### 8. Conditions for the full run

| Condition | Status |
|---|---|
| Metric spec reviewed by you | not reviewed line by line |
| Baseline `max_det` and NMS audit | done, [../baseline/max_det_sensitivity.csv](../baseline/max_det_sensitivity.csv) |
| M1 and M2 parity | passed, [../baseline/evaluator_parity.md](../baseline/evaluator_parity.md) |
| Smoke at 960, batch 4 | passed |
| Approval to launch | yes, the run finished |

Command:

```powershell
. .\scripts\use_d_drive_cache.ps1
.\.venv\Scripts\python.exe scripts\train_baseline.py --config configs\train\exp002_imgsz960.yaml
```

### 9. Seed-42 run result

Directory: `experiments/detection/visdrone_yolo11n_imgsz960-2`. The `-2` suffix appeared because the unsuffixed directory already held the VRAM poll file and `exist_ok` is off. The factors are those in section 2.

- `results.csv` has 99 epochs. The best by mAP50-95 is epoch 79 (0.25452 in the training log, at `max_det=902`). Patience 20 stopped the run before epoch 100.
- Trainer time: 12587 s. `nvidia-smi` peak: 6755 MiB of 8192, polled every 30 s, desktop included. Peak GPU utilization: 80%.
- Audit at 960 ([exp002/max_det_sensitivity.csv](exp002/max_det_sensitivity.csv)): up to 10690 candidates before NMS, all of them entered NMS, no time-limit warnings, `end2end` is off. At `max_det=902` the capture is cut on 431 of 548 images (mAP50-95 0.2542). The uncut capture is `max_det=30000`: at most 7063 boxes per image, `images_at_cap` = 0, mAP50-95 0.2552. The comparison uses that capture.
- Parity on the 960 capture: M1 matches the validator (0 mismatches), M2 matches `pycocotools` on all 548 images (difference 0), M3 matches the toolkit under Octave on 50 images (maximum difference 4.6e-14).

Rule 4 fired. On the seed-42 run on VisDrone validation:

- AP tiny: +0.0407 [0.0350, 0.0478]
- AP small: +0.0713 [0.0637, 0.0789]
- AP all: +0.0706 [0.0654, 0.0761]

AP large is within noise: +0.0563 [−0.0163, 0.1290]. It was not part of the rule.

Cost on this machine: batch-1 fp16 inference is 71.9 FPS by stages against 79.0 at 640, and the stage p95 is 17.8 ms against 14.5. Training memory is 6755 MiB against 3478.

One seed. The bootstrap measures validation sampling spread, not training spread. A second seed was not started.
