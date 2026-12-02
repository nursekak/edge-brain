# EXP-007: scale 0.5 → 0.0 при imgsz 960

Протокол записан после чтения EXP-006 и до этого обучения. Номер EXP-003 не используется.

The protocol is written after the EXP-006 reading and before this training. The number EXP-003 is not reused.

---

## Русский

### 1. Вопрос

Меняет ли выключение `scale` AP tiny и AP small относительно уже обученных весов imgsz 960, seed 42.

`scale=0.5` у Ultralytics берёт множитель из [0.5, 1.5]. Ноль убирает и уменьшение, и увеличение. Падение tiny не объявляется достоинством старого значения. Результат на другой imgsz не переносится.

### 2. Что меняется

Один фактор: `scale` 0.5 → 0.0.

Ветку выбрал пункт 4 в [EXP-006-second-seed.md](EXP-006-second-seed.md): этот прогон идёт при imgsz 960. Контроль — готовые веса `experiments/detection/visdrone_yolo11n_imgsz960-2`. Они не переобучаются.

Новый прогон: `configs/train/exp007_scale0_imgsz960.yaml`, каталог `visdrone_yolo11n_scale0_imgsz960`. Опрос VRAM пишется рядом с каталогом, не внутрь него.

### 3. Что не меняется

Seed 42. YOLO11n с весов COCO, AdamW, `lr0=0.001`, `weight_decay=0.0005`, AMP, batch 4, workers 2, mosaic 1.0, `close_mosaic=10`, RandAugment, flip, translate, HSV, erasing, `deterministic=true`, 100 эпох, patience 20, `max_det=902` при выборе `best.pt`. imgsz 960. test-dev закрыт. Эпоха `best.pt` — исход этого прогона.

### 4. Метрики

- Основные: AP tiny и AP small по M2. Разница «scale 0 − scale 0.5».
- Контрольная: AP all по M2.
- Bootstrap: 1000 повторов, seed `20261201`, одни и те же кадры val.
- Чтение только если выгрузка нового прогона необрезана: `images_at_cap = 0`, `max_det` на val 30000.
- `compare_runs.py` для этой пары вызывается без `--rules`. Текст решения EXP-002 сюда не переносится.

### 5. Правила

Интервал — 95% перцентильный интервал парной разницы. «Падение» — верхняя граница меньше 0. «В пределах шума» — интервал содержит 0. «Рост» — нижняя граница больше 0.

Срабатывает первое подходящее:

1. AP tiny падает — выключение `scale` на этом imgsz стоит tiny-объектов.
2. AP tiny в пределах шума — этот прогон не показывает эффекта на tiny.
3. AP tiny растёт, AP all падает — прирост tiny при падении общей AP.
4. AP tiny растёт и AP small растёт — растут обе полосы мелких объектов.
5. AP tiny растёт, AP small не растёт — частичный сдвиг только tiny.

AP large в правило не входит.

### 6. Результат

Обучение не начато.

---

## English

### 1. Question

Whether turning `scale` off changes AP tiny and AP small relative to the existing imgsz-960, seed-42 weights.

Ultralytics `scale=0.5` draws a multiplier from [0.5, 1.5]. Zero removes both shrink and enlarge. A drop in tiny is not called a virtue of the old value. The result is not transferred to the other imgsz.

### 2. What changes

One factor: `scale` 0.5 → 0.0.

Rule 4 in [EXP-006-second-seed.md](EXP-006-second-seed.md) selected the branch: this run is at imgsz 960. The control is the existing weights `experiments/detection/visdrone_yolo11n_imgsz960-2`. They are not retrained.

The new run is `configs/train/exp007_scale0_imgsz960.yaml`, directory `visdrone_yolo11n_scale0_imgsz960`. The VRAM poll is written beside the directory, not inside it.

### 3. What does not change

Seed 42. YOLO11n from COCO weights, AdamW, `lr0=0.001`, `weight_decay=0.0005`, AMP, batch 4, workers 2, mosaic 1.0, `close_mosaic=10`, RandAugment, flip, translate, HSV, erasing, `deterministic=true`, 100 epochs, patience 20, `max_det=902` when selecting `best.pt`. imgsz 960. test-dev stays closed. The `best.pt` epoch is this run's own outcome.

### 4. Metrics

- Primary: M2 AP tiny and AP small. Difference "scale 0 − scale 0.5".
- Control: M2 AP all.
- Bootstrap: 1000 resamples, seed `20261201`, the same val frames.
- The reading is made only when the new capture is uncut: `images_at_cap = 0`, val `max_det` 30000.
- `compare_runs.py` for this pair is called without `--rules`. The EXP-002 decision text is not copied onto it.

### 5. Rules

The interval is the 95% percentile interval of the paired difference. "Decrease": the upper bound is below 0. "Within noise": the interval contains 0. "Increase": the lower bound is above 0.

The first rule that applies is the reading:

1. AP tiny decreases — turning `scale` off costs tiny objects at this imgsz.
2. AP tiny within noise — this run does not show an effect on tiny.
3. AP tiny increases and AP all decreases — a tiny gain with an overall AP drop.
4. AP tiny increases and AP small increases — both small-object bands rise.
5. AP tiny increases and AP small does not — a partial shift on tiny only.

AP large is not part of the rule.

### 6. Result

Training has not started.
