# EXP-009: CIoU → NWD при imgsz 960

Протокол записан до обучения. Прогон закончен. Сработал пункт 1, чтение в разделе 7.

The protocol is written before training. The run is finished. Rule 1 fired; the reading is in section 7.

---

## Русский

### 1. Основание

Xu, Wang, Yang и соавторы (ISPRS Journal of Photogrammetry and Remote Sensing, 2022; arXiv:2206.13996) заменяют IoU нормализованным расстоянием Вассерштейна между рамками, заданными двумерными гауссианами. На VisDrone2019 у DetectoRS сообщённый прирост AP приходится на диапазоны very tiny и tiny. EXP-007 и EXP-008 при imgsz 960 дали падение AP tiny после отключения scale и после отключения mosaic. Настоящий прогон проверяет замену CIoU на NWD у YOLO11n при том же назначении меток и тех же аугментациях, что у `visdrone_yolo11n_imgsz960-2`.

RFLA (Xu et al., ECCV 2022, arXiv:2208.08738) меняет назначение по рецептивным полям пирамиды. Similarity Distance (Shi et al., IROS 2024, arXiv:2407.02394) измерен на RPN. SR-TOD, YOLC и ESOD меняют голову или процедуру вывода. Эти работы в фактор EXP-009 не входят.

### 2. Вопрос

Меняет ли замена CIoU на NWD в члене лосса рамки AP tiny и AP small относительно весов imgsz 960, seed 42, при mosaic 1.0 и `scale=0.5`.

Контроль — `experiments/detection/visdrone_yolo11n_imgsz960-2`. Веса прогонов scale 0 и mosaic 0 контролем не являются.

### 3. Что меняется

Один фактор: член `(1 - CIoU)` в `BboxLoss` заменяется на `(1 - NWD)`.

NWD считается по уравнению (6) статьи и следующей за ним экспоненте. Для рамок \(A=(c_x, c_y, w, h)\) и \(B\):

\[
W_2^2 = (c_{x_a}-c_{x_b})^2 + (c_{y_a}-c_{y_b})^2 + \left(\frac{w_a-w_b}{2}\right)^2 + \left(\frac{h_a-h_b}{2}\right)^2,
\quad \mathrm{NWD} = \exp\left(-\sqrt{W_2^2}/C\right).
\]

\(C = 12.7\). В табл. 11 Xu et al. это значение зафиксировано, в том числе для строк VisDrone2019. Рамки в лоссе заданы в пикселях входа сети. Пересчёт \(C\) под размер исходного кадра в этот фактор не входит. Перебор \(C\) этим протоколом не предусмотрен.

DFL не меняется. Назначение TAL не меняется.

Новый прогон: `configs/train/exp009_nwd_imgsz960.yaml`, каталог `visdrone_yolo11n_nwd_imgsz960`. Опрос VRAM пишется рядом с каталогом, не внутрь него.

### 4. Что не меняется

Seed 42. YOLO11n с весов COCO, AdamW, `lr0=0.001`, `weight_decay=0.0005`, AMP, batch 4, workers 2, mosaic 1.0, `close_mosaic=10`, RandAugment, flip, translate, `scale=0.5`, HSV, erasing, `deterministic=true`, 100 эпох, patience 20, `max_det=902` при выборе `best.pt`. imgsz 960. test-dev закрыт. Эпоха `best.pt` — исход этого прогона. Контрольные веса не переобучаются.

Ключи `nwd` и `nwd_constant` в Ultralytics не передаются. Прогон без `nwd: true` остаётся на CIoU.

### 5. Метрики

- Основные: AP tiny и AP small по M2. Разница «NWD − CIoU».
- Контрольная: AP all по M2.
- Bootstrap: 1000 повторов, seed `20261201`, одни и те же кадры val.
- Чтение только если выгрузка необрезана: `images_at_cap = 0`, `max_det` на val 30000.
- `compare_runs.py` вызывается без `--rules`.

### 6. Правила

Интервал — 95% перцентильный интервал парной разницы. «Падение» — верхняя граница меньше 0. «В пределах шума» — интервал содержит 0. «Рост» — нижняя граница больше 0.

Срабатывает первое подходящее:

1. AP tiny падает — замена CIoU на NWD на этом imgsz стоит tiny-объектов.
2. AP tiny в пределах шума — этот прогон не показывает эффекта на tiny.
3. AP tiny растёт, AP all падает — прирост tiny при падении общей AP.
4. AP tiny растёт и AP small растёт — растут обе полосы мелких объектов.
5. AP tiny растёт, AP small не растёт — частичный сдвиг только tiny.

AP large в правило не входит. Результат не переносится на другой imgsz. Падение tiny не читается как довод в пользу CIoU вне этого правила.

### 7. Результат

Каталог `experiments/detection/visdrone_yolo11n_nwd_imgsz960`, без суффикса. В `args.yaml`: `nwd: true`, `nwd_constant: 12.7`, mosaic 1.0, scale 0.5, imgsz 960, seed 42. 100 эпох, время тренера 14571.5 с. В логе тренера лучшая эпоха 86 (mAP50-95 0.24921 при `max_det=902`). Пик `nvidia-smi` 7007 МиБ из 8192. Это цифра тренера, не чтение.

Выгрузка необрезана: `max_det=30000`, `images_at_cap=0`, максимум 6575 боксов, кандидатов до NMS до 9463, предупреждений по времени нет. M1 совпала с валидатором (0 расхождений). M2 совпала с `pycocotools` на всех 548 кадрах. M3 совпала с тулкитом под Octave на 50 кадрах (максимальная разница 6.0e-14).

Сработал пункт 1. На этом прогоне при imgsz 960, разница «NWD − CIoU»:

- AP tiny: −0.0121 [−0.0168, −0.0080]
- AP small: −0.0081 [−0.0136, −0.0022]
- AP all: −0.0052 [−0.0087, −0.0017]

Замена CIoU на NWD при \(C = 12.7\) на этом imgsz стоит tiny-объектов. AP small и AP all тоже ниже нуля; в правило они входят только как контрольная величина для пунктов 3–5, которые не достигнуты. Результат не переносится на 640. Таблица [comparison.md](comparison.md) не переписывается. Отчёт: [exp009](exp009).

---

## English

### 1. Basis

Xu, Wang, Yang, and coauthors (ISPRS Journal of Photogrammetry and Remote Sensing, 2022; arXiv:2206.13996) replace IoU with a normalized Wasserstein distance between boxes represented as 2D Gaussians. On VisDrone2019 the AP gain reported for DetectoRS falls in the very tiny and tiny ranges. EXP-007 and EXP-008 at imgsz 960 recorded a drop in AP tiny after scale was turned off and after mosaic was turned off. This run tests the substitution of NWD for CIoU in YOLO11n, with the same label assignment and the same augmentations as `visdrone_yolo11n_imgsz960-2`.

RFLA (Xu et al., ECCV 2022, arXiv:2208.08738) changes assignment by pyramid receptive fields. Similarity Distance (Shi et al., IROS 2024, arXiv:2407.02394) was measured on an RPN. SR-TOD, YOLC, and ESOD change the head or the inference procedure. Those works are outside the EXP-009 factor.

### 2. Question

Whether replacing CIoU with NWD in the box-loss term changes AP tiny and AP small relative to the imgsz-960, seed-42 weights, with mosaic 1.0 and `scale=0.5`.

The control is `experiments/detection/visdrone_yolo11n_imgsz960-2`. The scale-0 and mosaic-0 weights are not the control.

### 3. What changes

One factor: the `(1 - CIoU)` term in `BboxLoss` is replaced by `(1 - NWD)`.

NWD follows equation (6) of the paper and the exponential that follows it. For boxes \(A=(c_x, c_y, w, h)\) and \(B\):

\[
W_2^2 = (c_{x_a}-c_{x_b})^2 + (c_{y_a}-c_{y_b})^2 + \left(\frac{w_a-w_b}{2}\right)^2 + \left(\frac{h_a-h_b}{2}\right)^2,
\quad \mathrm{NWD} = \exp\left(-\sqrt{W_2^2}/C\right).
\]

\(C = 12.7\). Table 11 of Xu et al. holds this value fixed, including the VisDrone2019 rows. Boxes in the loss are in network-input pixels. Rescaling \(C\) to the source frame is not part of this factor. A sweep of \(C\) is not part of this protocol.

DFL is unchanged. TAL assignment is unchanged.

The new run is `configs/train/exp009_nwd_imgsz960.yaml`, directory `visdrone_yolo11n_nwd_imgsz960`. The VRAM poll is written beside the directory, not inside it.

### 4. What does not change

Seed 42. YOLO11n from COCO weights, AdamW, `lr0=0.001`, `weight_decay=0.0005`, AMP, batch 4, workers 2, mosaic 1.0, `close_mosaic=10`, RandAugment, flip, translate, `scale=0.5`, HSV, erasing, `deterministic=true`, 100 epochs, patience 20, `max_det=902` when selecting `best.pt`. imgsz 960. test-dev stays closed. The `best.pt` epoch is this run's own outcome. The control weights are not retrained.

The keys `nwd` and `nwd_constant` are not passed to Ultralytics. A run without `nwd: true` stays on CIoU.

### 5. Metrics

- Primary: M2 AP tiny and AP small. Difference "NWD − CIoU".
- Control: M2 AP all.
- Bootstrap: 1000 resamples, seed `20261201`, the same val frames.
- The reading is made only when the capture is uncut: `images_at_cap = 0`, val `max_det` 30000.
- `compare_runs.py` is called without `--rules`.

### 6. Rules

The interval is the 95% percentile interval of the paired difference. "Decrease": the upper bound is below 0. "Within noise": the interval contains 0. "Increase": the lower bound is above 0.

The first rule that applies is the reading:

1. AP tiny decreases — replacing CIoU with NWD costs tiny objects at this imgsz.
2. AP tiny within noise — this run does not show an effect on tiny.
3. AP tiny increases and AP all decreases — a tiny gain with an overall AP drop.
4. AP tiny increases and AP small increases — both small-object bands rise.
5. AP tiny increases and AP small does not — a partial shift on tiny only.

AP large is not part of the rule. The result is not transferred to the other imgsz. A tiny drop is not read as a case for CIoU beyond this rule.

### 7. Result

Directory `experiments/detection/visdrone_yolo11n_nwd_imgsz960`, no suffix. `args.yaml` has `nwd: true`, `nwd_constant: 12.7`, mosaic 1.0, scale 0.5, imgsz 960, seed 42. 100 epochs, trainer time 14571.5 s. The trainer log's best epoch is 86 (mAP50-95 0.24921 at `max_det=902`). The `nvidia-smi` peak is 7007 MiB of 8192. That is the trainer's figure, not the reading.

The capture is uncut: `max_det=30000`, `images_at_cap=0`, at most 6575 boxes, up to 9463 candidates before NMS, no time-limit warnings. M1 matches the validator (0 mismatches). M2 matches `pycocotools` on all 548 images. M3 matches the toolkit under Octave on 50 images (maximum difference 6.0e-14).

Rule 1 fired. On this run at imgsz 960, difference "NWD − CIoU":

- AP tiny: −0.0121 [−0.0168, −0.0080]
- AP small: −0.0081 [−0.0136, −0.0022]
- AP all: −0.0052 [−0.0087, −0.0017]

Replacing CIoU with NWD at \(C = 12.7\) costs tiny objects at this imgsz. AP small and AP all also lie below zero; they enter the rule only as the control for items 3–5, which were not reached. The result is not transferred to 640. [comparison.md](comparison.md) is not rewritten. Report: [exp009](exp009).
