# EDGE BRAIN

Research stack for aerial object detection. Sprint 01 freezes a reproducible VisDrone detection baseline on an RTX 3070 before any architecture, resolution, or tracking change.

Русская версия ниже. English version follows the same section numbers.

**Control point.** `imgsz=640`. Run `visdrone_yolo11n_baseline` finished 100 epochs. `best.pt` is epoch 90: precision 0.455, recall 0.334, mAP50 0.329, mAP50-95 0.185. Curves, the class table, and the confusion matrix: [docs/baseline](docs/baseline/README.md). Two-epoch mAP50 of 0.187 was a plumbing check, not this score.

**Audited evaluation.** The validation cap `max_det=902` truncated 445 of 548 images; uncut, mAP50-95 is 0.1850. Three separately verified metrics ([spec](docs/eval/metrics-spec.md), [parity](docs/baseline/evaluator_parity.md)): Ultralytics parity, COCO-style by object size (AP tiny 0.045, small 0.134, medium 0.280, large 0.449), and the official VisDrone toolkit (`AP_all` 18.76%). On the seed-42 VisDrone validation run, EXP-002 (`imgsz=960`) supports the pre-registered small-object hypothesis: paired AP tiny +0.0407 [0.0350, 0.0478], AP small +0.0713 [0.0637, 0.0789]. Table: [docs/experiments/comparison.md](docs/experiments/comparison.md). The same weights through TensorRT FP16 and INT8: [docs/experiments/EXP-005-tensorrt.md](docs/experiments/EXP-005-tensorrt.md).

---

## Русский

### 1. Постановка

EDGE BRAIN изучает обнаружение объектов на кадрах с дрона и, следующим этапом, временное сопровождение. Sprint 01 не улучшает детектор. Он фиксирует данные, код подготовки, окружение и один измеримый baseline, относительно которого будут считаться все последующие изменения.

Принципы этого репозитория:

- Предобработка, проверка разметки, EDA и конфиги экспериментов принадлежат проекту.
- Детектор Sprint 01 — Ultralytics YOLO11n. Это реализация, а не скрытая часть пайплайна. Лицензия зависимости: AGPL-3.0.
- Собственный код, конфиги и документация этого репозитория — MIT, файл [LICENSE](LICENSE).
- Train, validation и test-dev не перемешиваются.
- Сырые аннотации VisDrone не редактируются.
- Один эксперимент меняет один фактор. Текущий baseline этот фактор не меняет: он сам является контролем.

Дальше по плану:

1. Контрольная точка записана: конфиг, версии пакетов, `results.csv` и графики. Веса `best.pt` и `last.pt` лежат локально и в git не входят.
2. Ошибки разобраны по confusion matrix, PR-кривым, кадрам validation и типам FP/FN. Отчёт: [docs/baseline](docs/baseline/README.md).
3. Качество по tiny / small / medium / large посчитано собственным evaluator, сверенным с `pycocotools` и с официальным тулкитом VisDrone. Спецификация: [docs/eval/metrics-spec.md](docs/eval/metrics-spec.md).
4. EXP-002 меняет один фактор: `imgsz=640` против `imgsz=960`. На прогоне seed 42 на validation VisDrone гипотеза поддержана: парный AP tiny +0.0407 [0.0350, 0.0478], AP small +0.0713 [0.0637, 0.0789]. Таблица: [docs/experiments/comparison.md](docs/experiments/comparison.md).
5. После устойчивого детектора подключить ByteTrack и собирать временные последовательности координат. VisDrone2019-DET — отдельные кадры, для трекинга понадобится VisDrone2019-VID или MOT.

EXP-005 гоняет те же веса seed 42 через TensorRT 10.16, без дообучения. На validation VisDrone FP16 не роняет AP tiny: при 640 интервал выше нуля, при 960 он содержит ноль. INT8 при 640 не показывает потери tiny, но AP small и AP all ниже нуля; при 960 AP tiny ниже нуля. Это замер выкладки, не утверждение «INT8 лучше». Скорость batch 1 на этой 3070, время stages: 159.2 и 163.3 FPS при 640, 119.5 и 135.9 FPS при 960, против 79.0 и 71.9 у PyTorch. Таблица: [docs/experiments/EXP-005-tensorrt.md](docs/experiments/EXP-005-tensorrt.md). Следующий пункт — [EXP-006](docs/experiments/EXP-006-second-seed.md), второй seed пары 640/960. На seed 20261202 пункт 4 повторился. Таблица seed 42 не заменена. [EXP-007](docs/experiments/EXP-007-scale.md): выключение `scale` при imgsz 960 стоит tiny-объектов. [EXP-008](docs/experiments/EXP-008-mosaic.md): выключение mosaic при imgsz 960 стоит tiny-объектов. [EXP-009](docs/experiments/EXP-009-nwd.md): замена CIoU на NWD при imgsz 960 и \(C = 12.7\) стоит tiny-объектов. [EXP-010](docs/experiments/EXP-010-tracking.md): ByteTrack на семи роликах VisDrone2019-VID-val, HOTA 0.2062, IDF1 0.4514, MOTA 0.2161. [EXP-011](docs/experiments/EXP-011-motion.md) фиксирует гомографию и Kalman; км/ч на этих роликах нет. [EXP-012](docs/experiments/EXP-012-forecast.md) задаёт постоянную скорость и ускорение; highD не загружался. Заметка по статьям: [docs/analysis/zh-papers.md](docs/analysis/zh-papers.md). Направление продукта, после этой очереди: прогноз движения с неподвижной камеры, [docs/architecture/PREDICTIVE-TRAFFIC-INTELLIGENCE.md](docs/architecture/PREDICTIVE-TRAFFIC-INTELLIGENCE.md).

Перенос на Orange Pi 5 Pro — отдельное окружение и отдельная задача. Тренировочный пин PyTorch туда не копируется.

### 2. Зафиксированная машина

Снято 30 ноября 2026 года. Это окружение контрольной точки. Следующий эксперимент его не подменяет.

| Параметр | Значение |
|---|---|
| ОС | Windows 10 22H2, сборка 19045, 16 ГБ RAM |
| GPU | NVIDIA GeForce RTX 3070, Ampere, sm_86, 8 ГБ |
| Драйвер | 621.01, CUDA UMD 13.5 |
| Python | 3.12.10, интерпретатор `D:\Python312` |
| Окружение | `D:\work\edge-brain\.venv` |
| PyTorch | `2.14.1+cu130` |
| torchvision | `0.29.1+cu130` |
| Ultralytics | 8.4.223 |
| CUDA в колесе | 13.0 |
| Commit на старте прогона | `780b6afcfff281009b339bbf1ebec490ed8fe82e` |

RTX 3070 — Ampere. Колесо CUDA 13.0 содержит cubin `sm_86`, и матричное умножение на `cuda:0` прошло. Пин `2.14.1+cu126` относился к другой машине с Pascal P106-100 и здесь не используется. Подробности: [docs/gpu.md](docs/gpu.md).

Полный список пакетов: [docs/reproducibility/pip-freeze-2026-11-30.txt](docs/reproducibility/pip-freeze-2026-11-30.txt).

Проверка, что колесо действительно исполняется на этой GPU, а не только загружает драйвер:

```powershell
.\.venv\Scripts\python.exe scripts\check_gpu.py
```

Ожидается `Compute capability: (8, 6)`, `sm_86` в списке архитектур и `GPU test: SUCCESS`.

### 3. Данные

Используется только **VisDrone2019-DET**: отдельные кадры, не видеопоследовательности и не MOT. Источник: [VisDrone/VisDrone-Dataset](https://github.com/VisDrone/VisDrone-Dataset).

Официальные архивы train / val / test-dev лежат в `data/raw/VisDrone/`. Google Drive на эти файлы в день загрузки отдал квоту, поэтому архивы взяты с зеркала релизов Ultralytics. Имена и объёмы совпали с опубликованными: train 1.44 ГБ, val 78 МБ, test-dev 297 МБ. Папки после распаковки не переименовывались.

| Split | Изображения | Боксы после конвертации |
|---|---:|---:|
| train | 6471 | 343204 |
| val | 548 | 38759 |
| test-dev | 1610 | 75102 |
| всего | 8629 | 457065 |

Проверка `edge_brain.data.validate`: 0 ошибок. У каждого изображения есть метка, координаты нормализованы, классы лежат в 0…9.

Строка VisDrone: `left, top, width, height, score, category, truncation, occlusion`. Категории 0 (ignored) и 11 (others) в обучение не входят. Категории 1…10 сдвигаются в классы YOLO 0…9:

| VisDrone | YOLO | Класс |
|---:|---:|---|
| 1 | 0 | pedestrian |
| 2 | 1 | people |
| 3 | 2 | bicycle |
| 4 | 3 | car |
| 5 | 4 | van |
| 6 | 5 | truck |
| 7 | 6 | tricycle |
| 8 | 7 | awning-tricycle |
| 9 | 8 | bus |
| 10 | 9 | motor |

Конвертер обрезает бокс по границе кадра, выбрасывает неположительную ширину и высоту и сохраняет кадр даже если валидных объектов не осталось. В этом выпуске таких пустых кадров после фильтра не оказалось. Аугментаций на этапе конвертации нет.

На train дисбаланс большой. Car — 144866 боксов, pedestrian — 79337, awning-tricycle — 3246. Медианная относительная площадь бокса 0.00046 кадра, средняя 0.00153. Доля боксов с площадью меньше 1% кадра — 97.5%. Порог 1% — аналитическая отметка этого отчёта, не определение COCO small.

Отчёты: `data/reports/class_distribution.png`, `box_area.png`, `spatial_distribution.png`, `summary.csv`, `annotated_samples/`.

Будущее разбиение по масштабу, ещё не посчитанное на предсказаниях:

- tiny: площадь на исходном кадре `< 16²` пикселей
- small: `16² … 32²`
- medium: `32² … 96²`
- large: `≥ 96²`

Граница 32² / 96² совпадает с COCO. Дополнительный tiny-бин нужен потому, что на VisDrone значимая часть объектов мельче COCO-small.

### 4. Протокол baseline

Имя прогона: `visdrone_yolo11n_baseline`.

Конфиг, с которого стартовал тренер: [docs/reproducibility/baseline.yaml](docs/reproducibility/baseline.yaml). Фактические аргументы Ultralytics, записанные в начале прогона: [docs/reproducibility/trainer-args.yaml](docs/reproducibility/trainer-args.yaml).

| Параметр | Значение | Зачем зафиксирован |
|---|---|---|
| Архитектура | YOLO11n, pretrained COCO | Быстрый контроль, не обучение с нуля |
| `imgsz` | **640** | Единственное разрешение этого прогона |
| Эпохи | 100 | Полный baseline, не smoke |
| Batch | 4 | Первый измеренный режим на 8 ГБ |
| Workers | 2 | 16 ГБ RAM, Windows |
| Оптимизатор | AdamW | `lr0=0.001`, `weight_decay=0.0005` |
| AMP | включён | На Ampere есть Tensor Cores |
| Seed | 42, `deterministic=true` | Повторяемость |
| Patience | 20 | Early stopping только при отсутствии улучшения |
| `max_det` | 902 | В train есть кадр с 902 боксами; потолок 300 обрезает validation |
| Save period | 10 | Промежуточные чекпоинты |

Штатные аугментации Ultralytics, которые входят в этот контроль и отдельно не выключались: mosaic 1.0, RandAugment, горизонтальный flip 0.5, translate 0.1, scale 0.5, HSV, erasing 0.4, `close_mosaic=10`. Mixup, cutmix и copy-paste выключены. Это часть контрольной точки. Отключение mosaic будет отдельным экспериментом.

Каталог прогона:

```
experiments/detection/visdrone_yolo11n_baseline/
```

Там лежат `weights/best.pt`, `weights/last.pt`, `results.csv`, `results.png`, `confusion_matrix.png`, `args.yaml`. Копия графиков и таблиц, которая входит в git: [docs/baseline](docs/baseline/README.md). Образцы VRAM лежат рядом в `vram_samples.csv`. Это внешний опрос `nvidia-smi` раз в 30 секунд, он на тренер не влиял.

Smoke на 2 эпохи уже завершён и метрикой качества не считается. Val, 548 изображений, 38759 боксов: precision 0.294, recall 0.225, mAP50 0.187, mAP50-95 0.099. Каталог: `experiments/detection/visdrone_yolo11n_smoke/`.

### 5. Результат

Прогон закончен. `imgsz` был 640. Early stopping не сработал: лучшая эпоха 90, patience 20, до конца оставалось 10 эпох.

| | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Эпоха 90, `best.pt` | 0.455 | 0.334 | 0.329 | 0.185 |
| Эпоха 100, `last.pt` | 0.444 | 0.335 | 0.324 | 0.182 |

Время по `results.csv` — 11102 с, 3 ч 5 мин. Пик VRAM по `nvidia-smi` — 3478 МиБ из 8192, пик загрузки GPU — 63%. Кривые, классы и матрица ошибок: [docs/baseline](docs/baseline/README.md).

### 6. Почему этот прогон не ускорялся

На эпохе 4 загрузка GPU была около 42% при ~14 итерациях в секунду. Тренер показывал 1.1–1.9 ГБ, `nvidia-smi` в тот же момент — около 2.9 ГБ из 8 ГБ. К финишу пик опроса составил 3478 МиБ и 63% загрузки. Эпоха занимала около 110 секунд.

Узкое место — подготовка батча на CPU: два worker и mosaic. Ускорение есть, и каждое из них заменило бы контрольную точку:

- больше `workers` или `cache=disk` — другой запуск при том же оптимизаторе
- batch 8 или 16 — другой шум градиента; память это позволяет, и это отдельный эксперимент
- `imgsz=960` — другой эксперимент, не ускорение
- `compile` — другой численный путь

Прогон поэтому не перезапускался. Следующий запуск может замерить `workers` и дисковый cache при тех же `imgsz`, batch, seed и аугментациях.

### 7. Воспроизведение

Кэши и колёса ставятся на `D:`. `C:` почти заполнен.

```powershell
cd D:\work\edge-brain
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
. .\scripts\use_d_drive_cache.ps1

$py = ".\.venv\Scripts\python.exe"
$proxy = "http://127.0.0.1:10809"
& $py -m pip install --proxy $proxy --upgrade pip setuptools wheel
& $py -m pip install --proxy $proxy -r requirements-torch.txt
& $py -m pip install --proxy $proxy --upgrade-strategy only-if-needed -r requirements.txt
& $py -m pip install --proxy $proxy --upgrade-strategy only-if-needed -e .
& $py scripts\check_gpu.py
```

Если CUDA недоступна, датасет не качается и обучение не стартует.

```powershell
& $py -m edge_brain.data.download
& $py -m edge_brain.data.convert
& $py -m edge_brain.data.validate
& $py scripts\run_eda.py
& $py scripts\train_baseline.py --config configs\train\smoke.yaml
& $py scripts\train_baseline.py --config configs\train\baseline.yaml
```

`download` сам архивы не скачивает. Он распаковывает уже положенные zip и проверяет имена `VisDrone2019-DET-train`, `VisDrone2019-DET-val`, `VisDrone2019-DET-test-dev`.

Оценка. Эталоны нужны только для тестов и сверки: `pycocotools` из `requirements-dev.txt`, GNU Octave portable в `D:\dev-cache\octave` и клон [VisDrone2018-DET-toolkit](https://github.com/VisDrone/VisDrone2018-DET-toolkit) в `D:\dev-cache\visdrone-toolkit`. Пути меняются переменными `EDGE_BRAIN_OCTAVE` и `EDGE_BRAIN_VISDRONE_TOOLKIT`.

```powershell
& $py -m pip install --proxy $proxy --upgrade-strategy only-if-needed -r requirements-dev.txt
& $py -m pytest -q
& $py scripts\audit_val_limits.py
& $py scripts\evaluate.py
& $py scripts\input_geometry_report.py
& $py scripts\benchmark_inference.py
```

`audit_val_limits.py` пишет выгрузку `experiments/detection/<run>/eval/val_capture.npz`. `evaluate.py` по ней считает M1, M2, M3, сверку, ошибки и bootstrap; на RTX 3070 и 12 потоках это около 40 минут, из них 30 — bootstrap.

### 8. Каталоги

```
configs/          параметры экспериментов, не код
data/raw/         неизменяемые оригиналы
data/processed/   YOLO-датасет
data/reports/     EDA
src/edge_brain/   конвертер, проверка, EDA, evaluator
scripts/          точки входа
tools/            драйвер тулкита VisDrone для Octave
tests/            тесты конвертера и синтетические случаи метрик
experiments/      артефакты прогонов, не коммитятся
docs/baseline/    отчёт контрольной точки, графики, оценка
docs/eval/        спецификация метрик
docs/analysis/    геометрия входа
docs/experiments/ протоколы экспериментов и сравнение
docs/reproducibility/   снимок окружения контрольной точки
```

---

## English

### 1. Problem

EDGE BRAIN studies object detection on drone frames and, in a later stage, temporal tracking. Sprint 01 does not improve the detector. It freezes the data, the preparation code, the environment, and one measurable baseline. Every later change is scored against that run.

Repository rules:

- Preprocessing, annotation checks, EDA, and experiment configs belong to this project.
- The Sprint 01 detector is Ultralytics YOLO11n. That dependency is AGPL-3.0.
- This repository's own code, configs, and documentation are MIT. See [LICENSE](LICENSE).
- Train, validation, and test-dev are never mixed.
- Raw VisDrone annotations are never edited.
- One experiment changes one factor. The current baseline is the control, so its factors stay put.

Sequence from here:

1. The control point is recorded: config, package versions, `results.csv`, and the figures. `best.pt` and `last.pt` stay on disk and are not in git.
2. Errors are read from the confusion matrix, the PR curves, the validation frames, and FP/FN types. Report: [docs/baseline](docs/baseline/README.md).
3. Quality by tiny / small / medium / large comes from this project's evaluator, checked against `pycocotools` and the official VisDrone toolkit. Spec: [docs/eval/metrics-spec.md](docs/eval/metrics-spec.md).
4. EXP-002 changes one factor: `imgsz=640` against `imgsz=960`. On the seed-42 VisDrone validation run the hypothesis is supported: paired AP tiny +0.0407 [0.0350, 0.0478], AP small +0.0713 [0.0637, 0.0789]. Table: [docs/experiments/comparison.md](docs/experiments/comparison.md).
5. Once the detector is stable, attach ByteTrack and start storing coordinate sequences. VisDrone2019-DET is still images; tracking needs VisDrone2019-VID or MOT.

EXP-005 runs the same seed-42 weights through TensorRT 10.16, with no further training. On VisDrone validation, FP16 does not drop AP tiny: at 640 the interval lies above zero, and at 960 it contains zero. At 640, INT8 shows no tiny-object loss, while AP small and AP all lie below zero; at 960, AP tiny lies below zero. This is a deployment measurement, not a claim that INT8 is better. Batch-1 stages FPS on this 3070: 159.2 and 163.3 at 640, 119.5 and 135.9 at 960, against the PyTorch 79.0 and 71.9. Table: [docs/experiments/EXP-005-tensorrt.md](docs/experiments/EXP-005-tensorrt.md). The next item is [EXP-006](docs/experiments/EXP-006-second-seed.md), a second seed of the 640/960 pair. Rule 4 repeated on seed 20261202. The seed-42 table is not replaced. [EXP-007](docs/experiments/EXP-007-scale.md): turning `scale` off at imgsz 960 costs tiny objects. [EXP-008](docs/experiments/EXP-008-mosaic.md): turning mosaic off at imgsz 960 costs tiny objects. [EXP-009](docs/experiments/EXP-009-nwd.md): replacing CIoU with NWD at imgsz 960 and \(C = 12.7\) costs tiny objects. [EXP-010](docs/experiments/EXP-010-tracking.md): ByteTrack on the seven VisDrone2019-VID-val recordings, HOTA 0.2062, IDF1 0.4514, MOTA 0.2161. [EXP-011](docs/experiments/EXP-011-motion.md) fixes the homography and the Kalman filter; these recordings have no km/h. [EXP-012](docs/experiments/EXP-012-forecast.md) specifies constant velocity and constant acceleration; highD was not downloaded. Paper note: [docs/analysis/zh-papers.md](docs/analysis/zh-papers.md). The product direction after that queue is motion forecasting from a fixed camera: [docs/architecture/PREDICTIVE-TRAFFIC-INTELLIGENCE.md](docs/architecture/PREDICTIVE-TRAFFIC-INTELLIGENCE.md).

Orange Pi 5 Pro deployment is a separate environment and a separate task. The training PyTorch pin is not copied there.

### 2. Frozen machine

Recorded on 30 November 2026. This is the control-point environment. The next experiment does not replace it.

| Item | Value |
|---|---|
| OS | Windows 10 22H2, build 19045, 16 GB RAM |
| GPU | NVIDIA GeForce RTX 3070, Ampere, sm_86, 8 GB |
| Driver | 621.01, CUDA UMD 13.5 |
| Python | 3.12.10 from `D:\Python312` |
| Environment | `D:\work\edge-brain\.venv` |
| PyTorch | `2.14.1+cu130` |
| torchvision | `0.29.1+cu130` |
| Ultralytics | 8.4.223 |
| Wheel CUDA | 13.0 |
| Commit at launch | `780b6afcfff281009b339bbf1ebec490ed8fe82e` |

The RTX 3070 is Ampere. The CUDA 13.0 wheel ships an `sm_86` cubin, and a matrix multiply on `cuda:0` succeeded. The older `2.14.1+cu126` pin belonged to a different machine with a Pascal P106-100 and is not used here. Detail: [docs/gpu.md](docs/gpu.md).

Full package list: [docs/reproducibility/pip-freeze-2026-11-30.txt](docs/reproducibility/pip-freeze-2026-11-30.txt).

The GPU check proves the wheel can execute on this device. `torch.cuda.is_available()` only proves that the driver loaded.

```powershell
.\.venv\Scripts\python.exe scripts\check_gpu.py
```

Expected: `Compute capability: (8, 6)`, `sm_86` in the arch list, and `GPU test: SUCCESS`.

### 3. Data

The corpus is **VisDrone2019-DET** only: still images, not video and not MOT. Source: [VisDrone/VisDrone-Dataset](https://github.com/VisDrone/VisDrone-Dataset).

Official train, val, and test-dev archives live in `data/raw/VisDrone/`. Google Drive quota blocked those files on the download day, so the same named archives were taken from the Ultralytics release mirror. Sizes match the published figures: train 1.44 GB, val 78 MB, test-dev 297 MB. Extracted folder names were left untouched.

| Split | Images | Boxes after conversion |
|---|---:|---:|
| train | 6471 | 343204 |
| val | 548 | 38759 |
| test-dev | 1610 | 75102 |
| total | 8629 | 457065 |

`edge_brain.data.validate` reported 0 errors. Every image has a label file, coordinates are normalized, and class ids are in `0…9`.

A VisDrone row is `left, top, width, height, score, category, truncation, occlusion`. Categories 0 (ignored) and 11 (others) are excluded. Categories 1…10 become YOLO classes 0…9:

| VisDrone | YOLO | Name |
|---:|---:|---|
| 1 | 0 | pedestrian |
| 2 | 1 | people |
| 3 | 2 | bicycle |
| 4 | 3 | car |
| 5 | 4 | van |
| 6 | 5 | truck |
| 7 | 6 | tricycle |
| 8 | 7 | awning-tricycle |
| 9 | 8 | bus |
| 10 | 9 | motor |

The converter clips each box to the frame, drops non-positive width or height, and keeps an image even when no valid object remains. This release had no such empty frames after filtering. Conversion applies no augmentation.

Train is imbalanced. Car has 144866 boxes, pedestrian 79337, awning-tricycle 3246. Median relative box area is 0.00046 of the frame, mean 0.00153. The share of boxes under 1% of the frame is 97.5%. The 1% mark is an analytical cutoff for that report, not the COCO small-object definition.

Reports: `data/reports/class_distribution.png`, `box_area.png`, `spatial_distribution.png`, `summary.csv`, `annotated_samples/`.

Scale bins to be computed later on predictions, using area in original-image pixels:

- tiny: area `< 16²`
- small: `16² … 32²`
- medium: `32² … 96²`
- large: `≥ 96²`

The 32² and 96² cuts match COCO. The extra tiny bin exists because a large part of VisDrone is smaller than COCO small.

### 4. Baseline protocol

Run name: `visdrone_yolo11n_baseline`.

Config copied at launch: [docs/reproducibility/baseline.yaml](docs/reproducibility/baseline.yaml). Arguments Ultralytics actually stored: [docs/reproducibility/trainer-args.yaml](docs/reproducibility/trainer-args.yaml).

| Parameter | Value | Why it is frozen |
|---|---|---|
| Architecture | YOLO11n, COCO pretrained | Fast control, not training from scratch |
| `imgsz` | **640** | The only input size of this run |
| Epochs | 100 | Full baseline, not the smoke test |
| Batch | 4 | First measured setting on 8 GB |
| Workers | 2 | 16 GB RAM on Windows |
| Optimizer | AdamW | `lr0=0.001`, `weight_decay=0.0005` |
| AMP | on | Ampere has Tensor Cores |
| Seed | 42, `deterministic=true` | Repeatability |
| Patience | 20 | Early stopping only after a stalled improvement |
| `max_det` | 902 | One train frame contains 902 boxes; a cap of 300 truncates validation |
| Save period | 10 | Intermediate checkpoints |

Ultralytics defaults that are part of this control and were not turned off: mosaic 1.0, RandAugment, horizontal flip 0.5, translate 0.1, scale 0.5, HSV, erasing 0.4, `close_mosaic=10`. Mixup, cutmix, and copy-paste are off. Turning mosaic off is a later experiment.

Run directory:

```
experiments/detection/visdrone_yolo11n_baseline/
```

It holds `weights/best.pt`, `weights/last.pt`, `results.csv`, `results.png`, `confusion_matrix.png`, and `args.yaml`. The copy of the figures and tables that is in git: [docs/baseline](docs/baseline/README.md). VRAM samples are in `vram_samples.csv` beside the run. An external `nvidia-smi` poll every 30 seconds wrote that file. The poll did not attach to the trainer.

The 2-epoch smoke test is finished and is not a quality score. Validation, 548 images, 38759 boxes: precision 0.294, recall 0.225, mAP50 0.187, mAP50-95 0.099. Directory: `experiments/detection/visdrone_yolo11n_smoke/`.

### 5. Result

The run is finished. `imgsz` was 640. Early stopping did not fire: the best epoch is 90, patience is 20, and 10 epochs remained.

| | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Epoch 90, `best.pt` | 0.455 | 0.334 | 0.329 | 0.185 |
| Epoch 100, `last.pt` | 0.444 | 0.335 | 0.324 | 0.182 |

`results.csv` time is 11102 s, 3 h 5 min. Peak VRAM from `nvidia-smi` is 3478 MiB of 8192, and peak GPU utilization is 63%. Curves, classes, and the confusion matrix: [docs/baseline](docs/baseline/README.md).

### 6. Why this run was not sped up

At epoch 4 GPU utilization was about 42% at ~14 iterations per second. The trainer showed 1.1–1.9 GB, while `nvidia-smi` at the same moment showed about 2.9 GB of 8 GB. By the end the poll peaked at 3478 MiB and 63% utilization. An epoch took about 110 seconds.

The limit was CPU batch construction: two workers and mosaic. Faster settings exist, and each one would have replaced the control point:

- more `workers` or `cache=disk` is a new launch even with the same optimizer
- batch 8 or 16 changes gradient noise; the card has room, and that comparison is a separate experiment
- `imgsz=960` is a different experiment, not a speedup
- `compile` is a different numeric path

The run was not restarted. The next launch can measure `workers` and disk cache with the same `imgsz`, batch, seed, and augmentations.

### 7. Reproduction

Caches and wheels go on `D:`. `C:` is nearly full.

```powershell
cd D:\work\edge-brain
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
. .\scripts\use_d_drive_cache.ps1

$py = ".\.venv\Scripts\python.exe"
$proxy = "http://127.0.0.1:10809"
& $py -m pip install --proxy $proxy --upgrade pip setuptools wheel
& $py -m pip install --proxy $proxy -r requirements-torch.txt
& $py -m pip install --proxy $proxy --upgrade-strategy only-if-needed -r requirements.txt
& $py -m pip install --proxy $proxy --upgrade-strategy only-if-needed -e .
& $py scripts\check_gpu.py
```

If CUDA is unavailable, do not download VisDrone and do not train.

```powershell
& $py -m edge_brain.data.download
& $py -m edge_brain.data.convert
& $py -m edge_brain.data.validate
& $py scripts\run_eda.py
& $py scripts\train_baseline.py --config configs\train\smoke.yaml
& $py scripts\train_baseline.py --config configs\train\baseline.yaml
```

`download` does not fetch archives. It unpacks zips already placed in `data/raw/VisDrone/` and checks the folder names `VisDrone2019-DET-train`, `VisDrone2019-DET-val`, and `VisDrone2019-DET-test-dev`.

Evaluation. The references are needed only for tests and parity: `pycocotools` from `requirements-dev.txt`, GNU Octave portable in `D:\dev-cache\octave`, and a clone of [VisDrone2018-DET-toolkit](https://github.com/VisDrone/VisDrone2018-DET-toolkit) in `D:\dev-cache\visdrone-toolkit`. Override the paths with `EDGE_BRAIN_OCTAVE` and `EDGE_BRAIN_VISDRONE_TOOLKIT`.

```powershell
& $py -m pip install --proxy $proxy --upgrade-strategy only-if-needed -r requirements-dev.txt
& $py -m pytest -q
& $py scripts\audit_val_limits.py
& $py scripts\evaluate.py
& $py scripts\input_geometry_report.py
& $py scripts\benchmark_inference.py
```

`audit_val_limits.py` writes the capture `experiments/detection/<run>/eval/val_capture.npz`. `evaluate.py` computes M1, M2, M3, parity, errors, and the bootstrap from it; on the RTX 3070 with 12 threads that takes about 40 minutes, 30 of them for the bootstrap.

### 8. Layout

```
configs/          experiment parameters, not code
data/raw/         immutable originals
data/processed/   YOLO dataset
data/reports/     EDA
src/edge_brain/   converter, validation, EDA, evaluator
scripts/          entry points
tools/            VisDrone toolkit driver for Octave
tests/            converter tests and synthetic metric cases
experiments/      run artifacts, not committed
docs/baseline/    control-point report, figures, evaluation
docs/eval/        metric specification
docs/analysis/    input geometry
docs/experiments/ experiment protocols and comparison
docs/reproducibility/   frozen environment of the control run
```
