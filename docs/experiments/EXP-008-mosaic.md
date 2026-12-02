# EXP-008: mosaic 1.0 → 0.0 при imgsz 960

Протокол записан до обучения. Прогон закончен. Сработал пункт 1, чтение в разделе 6.

The protocol is written before training. The run is finished. Rule 1 fired; the reading is in section 6.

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

Каталог `experiments/detection/visdrone_yolo11n_mosaic0_imgsz960`, без суффикса. В `args.yaml`: mosaic 0.0, scale 0.5, imgsz 960, seed 42. 100 эпох, время тренера 12179.5 с. В логе тренера лучшая эпоха 99 (mAP50-95 0.24813 при `max_det=902`). Пик `nvidia-smi` 5802 МиБ из 8192. Это цифра тренера, не чтение.

Выгрузка необрезана: `max_det=30000`, `images_at_cap=0`, максимум 6779 боксов, кандидатов до NMS до 10234, предупреждений по времени нет. M1 совпала с валидатором (0 расхождений). M2 совпала с `pycocotools` на всех 548 кадрах. M3 совпала с тулкитом под Octave на 50 кадрах (максимальная разница 8.5e-14).

Сработал пункт 1. На этом прогоне при imgsz 960, разница «mosaic 0 − mosaic 1.0»:

- AP tiny: −0.0055 [−0.0113, −0.0009]
- AP small: −0.0054 [−0.0111, 0.0005]
- AP all: −0.0065 [−0.0101, −0.0029]

AP small в пределах шума. AP large в правило не входил и тоже в шуме. Выключение mosaic на этом imgsz стоит tiny-объектов. Это не переносится на 640. Таблица [comparison.md](comparison.md) не переписывается. Отчёт: [exp008](exp008).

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

Directory `experiments/detection/visdrone_yolo11n_mosaic0_imgsz960`, no suffix. `args.yaml` has mosaic 0.0, scale 0.5, imgsz 960, seed 42. 100 epochs, trainer time 12179.5 s. The trainer log's best epoch is 99 (mAP50-95 0.24813 at `max_det=902`). The `nvidia-smi` peak is 5802 MiB of 8192. That is the trainer's figure, not the reading.

The capture is uncut: `max_det=30000`, `images_at_cap=0`, at most 6779 boxes, up to 10234 candidates before NMS, no time-limit warnings. M1 matches the validator (0 mismatches). M2 matches `pycocotools` on all 548 images. M3 matches the toolkit under Octave on 50 images (maximum difference 8.5e-14).

Rule 1 fired. On this run at imgsz 960, difference "mosaic 0 − mosaic 1.0":

- AP tiny: −0.0055 [−0.0113, −0.0009]
- AP small: −0.0054 [−0.0111, 0.0005]
- AP all: −0.0065 [−0.0101, −0.0029]

AP small is within noise. AP large is not part of the rule and is within noise too. Turning mosaic off costs tiny objects at this imgsz. The result is not transferred to 640. [comparison.md](comparison.md) is not rewritten. Report: [exp008](exp008).
