# EXP-006: второй seed пары 640/960

Протокол записан до обучения. Оба прогона закончены. На seed 20261202 сработал пункт 4, чтение в разделе 8. Таблица seed 42 в [comparison.md](comparison.md) этим файлом не переписывается. Номер EXP-003 сюда не переносится: в [../analysis/input-geometry.md](../analysis/input-geometry.md) он уже занят разрешением 1280.

The protocol is written before training. Both runs are finished. Rule 4 fired on seed 20261202; the reading is in section 8. This file does not rewrite the seed-42 table in [comparison.md](comparison.md). The number EXP-003 is not reused: [../analysis/input-geometry.md](../analysis/input-geometry.md) already uses it for resolution 1280.

---

## Русский

### 1. Вопрос

Повторяется ли на новом seed то же чтение парной разницы «960 − 640», которое на seed 42 сработало как пункт 4 в [EXP-002-imgsz960.md](EXP-002-imgsz960.md).

Bootstrap seed 42 измеряет разброс 548 кадров val. Этот прогон измеряет, согласуется ли номер правила на другом обучении. Два seed не усредняются.

### 2. Что меняется

Один фактор: seed обучения, `42` → `20261202`.

Пара повторяется целиком:

- `configs/train/exp006_baseline_seed20261202.yaml`, imgsz 640
- `configs/train/exp006_imgsz960_seed20261202.yaml`, imgsz 960

Имена каталогов: `visdrone_yolo11n_baseline_seed20261202` и `visdrone_yolo11n_imgsz960_seed20261202`. Опрос VRAM пишется рядом с каталогом, не внутрь него. Иначе Ultralytics снова сдвинет имя, как было с `imgsz960-2`.

Оба прогона выполнены. Конфиги: `configs/train/exp006_baseline_seed20261202.yaml` и `configs/train/exp006_imgsz960_seed20261202.yaml`.

### 3. Что не меняется

YOLO11n с весов COCO, AdamW, `lr0=0.001`, `weight_decay=0.0005`, AMP, batch 4, workers 2, mosaic 1.0, `close_mosaic=10`, RandAugment, flip, translate, `scale=0.5`, HSV, erasing, `deterministic=true`, 100 эпох, patience 20, `max_det=902` при выборе `best.pt`. Данные, split и test-dev те же: test-dev закрыт. Эпоха `best.pt` — исход этого seed. Прогоны не выравнивают по длине.

Веса seed 42 не переобучаются.

### 4. Метрики

- Основные: AP tiny и AP small по M2, разница «960 − 640» внутри seed `20261202`.
- Контрольная: AP all по M2.
- Bootstrap: 1000 повторов, seed `20261201`, одни и те же кадры val внутри нового seed.
- Чтение выполняется только если обе выгрузки необрезаны: `images_at_cap = 0`. Потолок `max_det` на val: 10000 при 640 и 30000 при 960.

### 5. Правила

Интервал — 95% перцентильный интервал парной разницы. «Падение» — верхняя граница меньше 0. «В пределах шума» — интервал содержит 0. «Рост» — нижняя граница больше 0.

Порядок тот же, что в EXP-002. Срабатывает первое подходящее:

1. AP tiny падает — чтение раздела 5 на этом seed не повторилось.
2. AP tiny в пределах шума — на этом seed данных недостаточно.
3. AP tiny растёт, AP all падает — компромисс разрешения на этом seed.
4. AP tiny растёт и AP small растёт — то же правило, что на seed 42.
5. AP tiny растёт, AP small не растёт — частичная поддержка на этом seed.

Повтором считается только пункт 4. Пункт 5 повтором не считается. AP large в правило не входит. Формулировка «960 лучше 640» не используется.

Совпадение пункта 4 расширяет фразу до двух seed на validation. Любой другой пункт оставляет утверждение EXP-002 на seed 42. Интервалы seed 42 не заменяются.

`compare_runs.py` добавляет текст решения EXP-002 только с `--rules exp002`. Для этой пары флаг уместен, потому что правило то же. Для диагностического сдвига ниже флаг не ставится.

### 6. Диагностика, которая правило не отменяет

Отдельно, тем же bootstrap: «seed 20261202 − seed 42» при фиксированном imgsz, для 640 и для 960, по AP tiny. Сдвиг записывается. Он не заменяет парную разницу внутри нового seed и не правит [comparison.md](comparison.md).

### 7. Что чтение выбирает дальше

Следующий новый фактор обучения — `scale` 0.5 → 0.0, один прогон, seed 42. Его собственный протокол пишется после этого чтения и до того запуска.

Ветка imgsz фиксируется здесь, до чисел EXP-006:

- сработал пункт 4 — прогон `scale` идёт при imgsz 960 против уже готовых весов `visdrone_yolo11n_imgsz960-2`;
- сработал любой другой пункт — тот же прогон идёт при imgsz 640 против baseline seed 42.

### 8. Результат

Оба каталога без суффикса. 640: 100 эпох, 11134.5 с, в логе тренера лучшая эпоха 86 (mAP50-95 0.18455 при `max_det=902`), пик `nvidia-smi` 3103 МиБ. 960: 100 эпох, 13332.5 с, лучшая эпоха лога 90 (0.2541 при `max_det=902`), пик 5902 МиБ. Это цифры тренера, не чтение.

Необрезанные выгрузки: при 640 `max_det=10000`, `images_at_cap=0`, максимум 5319 боксов; при 960 `max_det=30000`, `images_at_cap=0`, максимум 6484. Предупреждений NMS по времени нет. M1 совпала с валидатором (0 расхождений) на обеих выгрузках. M2 совпала с `pycocotools` на всех 548 кадрах. M3 совпала с тулкитом под Octave на 50 кадрах (максимальная разница 4.3e-14).

Сработал пункт 4. На прогоне seed 20261202 на validation VisDrone, разница «960 − 640»:

- AP tiny: +0.0370 [0.0298, 0.0438]
- AP small: +0.0761 [0.0677, 0.0842]
- AP all: +0.0702 [0.0653, 0.0749]

AP large в правило не входил: +0.0656 [0.0071, 0.1392]. Пункт 4 здесь повторился, поэтому фраза раздела 5 распространяется на два seed validation. Интервалы seed 42 не заменяются. Таблица [comparison.md](comparison.md) не переписывается.

Диагностика «seed 20261202 − seed 42» по AP tiny, тем же bootstrap, без `--rules`: при 640 +0.0003 [−0.0023, 0.0032], при 960 −0.0034 [−0.0090, 0.0012]. Оба интервала содержат 0. Это не заменяет парную разницу внутри нового seed.

Отчёты: [exp006](exp006). Следующий прогон по разделу 7 — `scale` 0.5 → 0.0 при imgsz 960 против `visdrone_yolo11n_imgsz960-2`.

---

## English

### 1. Question

Whether the paired "960 − 640" reading that fired as rule 4 on seed 42 in [EXP-002-imgsz960.md](EXP-002-imgsz960.md) fires again on a new seed.

The seed-42 bootstrap measures the spread of the 548 val frames. This run measures whether the rule number agrees on another training. The two seeds are not averaged.

### 2. What changes

One factor: the training seed, `42` → `20261202`.

The pair is repeated whole:

- `configs/train/exp006_baseline_seed20261202.yaml`, imgsz 640
- `configs/train/exp006_imgsz960_seed20261202.yaml`, imgsz 960

Run directory names: `visdrone_yolo11n_baseline_seed20261202` and `visdrone_yolo11n_imgsz960_seed20261202`. The VRAM log is written beside the run directory, not inside it. Otherwise Ultralytics shifts the name again, as it did for `imgsz960-2`.

Both runs are done. The configs are `configs/train/exp006_baseline_seed20261202.yaml` and `configs/train/exp006_imgsz960_seed20261202.yaml`.

### 3. What does not change

YOLO11n from COCO weights, AdamW, `lr0=0.001`, `weight_decay=0.0005`, AMP, batch 4, workers 2, mosaic 1.0, `close_mosaic=10`, RandAugment, flip, translate, `scale=0.5`, HSV, erasing, `deterministic=true`, 100 epochs, patience 20, `max_det=902` when selecting `best.pt`. Data, split, and test-dev stay as they are: test-dev stays closed. The `best.pt` epoch is this seed's own outcome. The runs are not aligned to the same length.

The seed-42 weights are not retrained.

### 4. Metrics

- Primary: M2 AP tiny and AP small, difference "960 − 640" inside seed `20261202`.
- Control: M2 AP all.
- Bootstrap: 1000 resamples, seed `20261201`, the same val frames inside the new seed.
- The reading is made only when both captures are uncut: `images_at_cap = 0`. The val `max_det` cap is 10000 at 640 and 30000 at 960.

### 5. Rules

The interval is the 95% percentile interval of the paired difference. "Decrease": the upper bound is below 0. "Within noise": the interval contains 0. "Increase": the lower bound is above 0.

The order is the EXP-002 order. The first rule that applies is the reading:

1. AP tiny decreases — the section 5 reading did not repeat on this seed.
2. AP tiny within noise — this seed does not have enough evidence.
3. AP tiny increases and AP all decreases — a resolution trade-off on this seed.
4. AP tiny increases and AP small increases — the same rule as on seed 42.
5. AP tiny increases and AP small does not — partial support on this seed.

Only rule 4 counts as a repeat. Rule 5 does not. AP large is not part of the rule. The phrase "960 is better than 640" is not used.

A repeat of rule 4 extends the statement to two seeds on validation. Any other rule leaves the EXP-002 statement on seed 42. The seed-42 intervals are not replaced.

`compare_runs.py` adds the EXP-002 decision text only with `--rules exp002`. That flag fits this pair, because the rule is the same one. It is not set for the diagnostic shift below.

### 6. A diagnostic that does not override the rule

Separately, with the same bootstrap: "seed 20261202 − seed 42" at a fixed imgsz, for 640 and for 960, on AP tiny. The shift is recorded. It does not replace the paired difference inside the new seed and it does not edit [comparison.md](comparison.md).

### 7. What the reading selects next

The next new training factor is `scale` 0.5 → 0.0, one run, seed 42. Its own protocol is written after this reading and before that launch.

The imgsz branch is fixed here, before the EXP-006 numbers exist:

- rule 4 fired — the `scale` run is at imgsz 960 against the existing `visdrone_yolo11n_imgsz960-2` weights;
- any other rule fired — the same run is at imgsz 640 against the seed-42 baseline.

### 8. Result

Both directories have no suffix. At 640: 100 epochs, 11134.5 s, trainer-log best epoch 86 (mAP50-95 0.18455 at `max_det=902`), `nvidia-smi` peak 3103 MiB. At 960: 100 epochs, 13332.5 s, trainer-log best epoch 90 (0.2541 at `max_det=902`), peak 5902 MiB. Those are trainer figures, not the reading.

The captures are uncut: at 640 `max_det=10000`, `images_at_cap=0`, at most 5319 boxes; at 960 `max_det=30000`, `images_at_cap=0`, at most 6484. There are no NMS time-limit warnings. M1 matches the validator (0 mismatches) on both captures. M2 matches `pycocotools` on all 548 images. M3 matches the toolkit under Octave on 50 images (maximum difference 4.3e-14).

Rule 4 fired. On the seed-20261202 run on VisDrone validation, difference "960 − 640":

- AP tiny: +0.0370 [0.0298, 0.0438]
- AP small: +0.0761 [0.0677, 0.0842]
- AP all: +0.0702 [0.0653, 0.0749]

AP large is not part of the rule: +0.0656 [0.0071, 0.1392]. Rule 4 repeated here, so the section 5 statement now covers two validation seeds. The seed-42 intervals are not replaced. [comparison.md](comparison.md) is not rewritten.

The diagnostic "seed 20261202 − seed 42" on AP tiny, same bootstrap, without `--rules`: at 640 +0.0003 [−0.0023, 0.0032], at 960 −0.0034 [−0.0090, 0.0012]. Both intervals contain 0. This does not replace the paired difference inside the new seed.

Reports: [exp006](exp006). The next run under section 7 is `scale` 0.5 → 0.0 at imgsz 960 against `visdrone_yolo11n_imgsz960-2`.
