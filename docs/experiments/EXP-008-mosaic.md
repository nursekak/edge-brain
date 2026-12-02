# EXP-008: mosaic 1.0 → 0.0 при imgsz 960

Протокол записан после чтения EXP-007. Обучение не начато.

The protocol is written after the EXP-007 reading. Training has not started.

---

## Русский

### 1. Вопрос

Меняет ли выключение mosaic AP tiny и AP small относительно уже обученных весов imgsz 960, seed 42, при `scale=0.5`.

Контроль — `experiments/detection/visdrone_yolo11n_imgsz960-2`, не веса прогона scale 0. Иначе сравнивались бы два фактора сразу.

### 2. Что меняется

Один фактор: mosaic 1.0 → 0.0.

imgsz тот же, что у прогона scale: 960. `scale` в конфиге не задаётся и остаётся 0.5.

Новый прогон, когда его запустят: `configs/train/exp008_mosaic0_imgsz960.yaml`, каталог `visdrone_yolo11n_mosaic0_imgsz960`. Опрос VRAM пишется рядом с каталогом, не внутрь него.

### 3. Что не меняется

Seed 42. YOLO11n с весов COCO, AdamW, `lr0=0.001`, `weight_decay=0.0005`, AMP, batch 4, workers 2, `close_mosaic=10`, RandAugment, flip, translate, `scale=0.5`, HSV, erasing, `deterministic=true`, 100 эпох, patience 20, `max_det=902` при выборе `best.pt`. test-dev закрыт. Эпоха `best.pt` — исход этого прогона. Контрольные веса не переобучаются.

### 4. Метрики

- Основные: AP tiny и AP small по M2. Разница «mosaic 0 − mosaic 1.0».
- Контрольная: AP all по M2.
- Bootstrap: 1000 повторов, seed `20261201`, одни и те же кадры val.
- Чтение только если выгрузка необрезана: `images_at_cap = 0`, `max_det` на val 30000.
- `compare_runs.py` вызывается без `--rules`.

### 5. Правила

Интервал — 95% перцентильный интервал парной разницы. «Падение» — верхняя граница меньше 0. «В пределах шума» — интервал содержит 0. «Рост» — нижняя граница больше 0.

Срабатывает первое подходящее:

1. AP tiny падает — выключение mosaic на этом imgsz стоит tiny-объектов.
2. AP tiny в пределах шума — этот прогон не показывает эффекта на tiny.
3. AP tiny растёт, AP all падает — прирост tiny при падении общей AP.
4. AP tiny растёт и AP small растёт — растут обе полосы мелких объектов.
5. AP tiny растёт, AP small не растёт — частичный сдвиг только tiny.

AP large в правило не входит. Результат не переносится на другой imgsz.

### 6. Результат

Обучение не начато.

---

## English

### 1. Question

Whether turning mosaic off changes AP tiny and AP small relative to the existing imgsz-960, seed-42 weights, with `scale` left at 0.5.

The control is `experiments/detection/visdrone_yolo11n_imgsz960-2`, not the scale-0 weights. Otherwise the comparison would change two factors at once.

### 2. What changes

One factor: mosaic 1.0 → 0.0.

The imgsz is the same one the scale run used: 960. `scale` is not set in the config and stays 0.5.

The new run, when it is launched: `configs/train/exp008_mosaic0_imgsz960.yaml`, directory `visdrone_yolo11n_mosaic0_imgsz960`. The VRAM poll is written beside the directory, not inside it.

### 3. What does not change

Seed 42. YOLO11n from COCO weights, AdamW, `lr0=0.001`, `weight_decay=0.0005`, AMP, batch 4, workers 2, `close_mosaic=10`, RandAugment, flip, translate, `scale=0.5`, HSV, erasing, `deterministic=true`, 100 epochs, patience 20, `max_det=902` when selecting `best.pt`. test-dev stays closed. The `best.pt` epoch is this run's own outcome. The control weights are not retrained.

### 4. Metrics

- Primary: M2 AP tiny and AP small. Difference "mosaic 0 − mosaic 1.0".
- Control: M2 AP all.
- Bootstrap: 1000 resamples, seed `20261201`, the same val frames.
- The reading is made only when the capture is uncut: `images_at_cap = 0`, val `max_det` 30000.
- `compare_runs.py` is called without `--rules`.

### 5. Rules

The interval is the 95% percentile interval of the paired difference. "Decrease": the upper bound is below 0. "Within noise": the interval contains 0. "Increase": the lower bound is above 0.

The first rule that applies is the reading:

1. AP tiny decreases — turning mosaic off costs tiny objects at this imgsz.
2. AP tiny within noise — this run does not show an effect on tiny.
3. AP tiny increases and AP all decreases — a tiny gain with an overall AP drop.
4. AP tiny increases and AP small increases — both small-object bands rise.
5. AP tiny increases and AP small does not — a partial shift on tiny only.

AP large is not part of the rule. The result is not transferred to the other imgsz.

### 6. Result

Training has not started.
