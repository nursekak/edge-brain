# Evaluator parity

Каждая из трёх метрик сверена со своим эталоном на одном и том же наборе предсказаний. Правила метрик: [../eval/metrics-spec.md](../eval/metrics-spec.md). Числа: [eval/parity.json](eval/parity.json).

Each of the three metrics was checked against its own reference on the same predictions. Metric rules: [../eval/metrics-spec.md](../eval/metrics-spec.md). Numbers: [eval/parity.json](eval/parity.json).

---

## Русский

### Вход

Выгрузка `best.pt` на val: 548 кадров, 38759 рамок, 940965 детекций. `imgsz=640`, batch 8, fp16, `conf=0.001`, `iou=0.7`, `max_det=10000`. Выгрузку пишет `CaptureValidator` изнутри валидатора Ultralytics 8.4.223. Контрольный прогон без хуков дал те же P, R, mAP50 и mAP50-95 побитно, то есть хуки поведение не меняют.

### Результат

| Метрика | Эталон | Объём | Расхождение |
|---|---|---|---|
| M1 Ultralytics parity | матрица TP и AP самого валидатора | 548 кадров, 940965 детекций | 0 детекций с другим TP; разница AP по классам 0.0 |
| M2 COCO-style | `pycocotools` 2.0.11 | 548 кадров, 6 диапазонов, maxDets 100 и 500 | разница precision и recall 0.0; разметка «нет класса в диапазоне» совпала везде |
| M3 VisDrone | официальный тулкит, коммит `0054457`, GNU Octave 11.3 | 50 кадров val, seed 0 | максимум 4.3·10⁻¹⁴ процента по `AP_all`, AP50, AP75, AR1–AR500 |

Синтетика (`tests/eval/test_metrics.py`): 17 случаев из спецификации проходят для всех трёх метрик против вручную выведенных значений. Те же значения дают Ultralytics, `pycocotools` и тулкит под Octave (16 случаев; C10c тулкит не принимает, это отдельный тест). Всего 74 теста.

### Что подтвердили эталоны

- Тулкит VisDrone считает детекцию на объекте категории 11 («others») ложным срабатыванием (случай C4). README тулкита утверждает обратное; прав код.
- Тулкит округляет половину от нуля, как MATLAB (C2c), и удаляет рамку ровно на 50% в зоне (C2a).
- Предел тулкита — первые 500 строк файла, а не 500 лучших (C5).
- Итоговое среднее тулкита взвешено числом кадров с классом (C11): 25 вместо 50.
- Пустой файл детекций тулкит не принимает.

### Ограничения

- M3 сверен с тулкитом на 50 кадрах, а не на 548. На полном val тулкит под Octave работал бы около 1.5 часа: 523 секунды на 50 кадров. Порт на полном val считает за 14 секунд.
- Подвыборка выбрана `numpy.random.default_rng(0)`, список кадров записан в `parity.json`.

---

## English

### Input

The `best.pt` capture on val: 548 images, 38759 boxes, 940965 detections. `imgsz=640`, batch 8, fp16, `conf=0.001`, `iou=0.7`, `max_det=10000`. `CaptureValidator` writes the capture from inside the Ultralytics 8.4.223 validator. A control run without hooks gave the same P, R, mAP50, and mAP50-95 bit for bit, so the hooks do not change behaviour.

### Result

| Metric | Reference | Scope | Difference |
|---|---|---|---|
| M1 Ultralytics parity | the validator's own TP matrix and AP | 548 images, 940965 detections | 0 detections with a different TP; per-class AP difference 0.0 |
| M2 COCO-style | `pycocotools` 2.0.11 | 548 images, 6 ranges, maxDets 100 and 500 | precision and recall difference 0.0; the "no class in range" sentinel matched everywhere |
| M3 VisDrone | official toolkit, commit `0054457`, GNU Octave 11.3 | 50 val images, seed 0 | at most 4.3·10⁻¹⁴ percentage points on `AP_all`, AP50, AP75, AR1–AR500 |

Synthetic cases (`tests/eval/test_metrics.py`): the 17 cases from the spec pass for all three metrics against hand-derived values. Ultralytics, `pycocotools`, and the toolkit under Octave give the same values (16 cases; the toolkit rejects C10c, which is a separate test). 74 tests in total.

### What the references confirmed

- The VisDrone toolkit scores a detection on a category-11 ("others") object as a false positive (case C4). The toolkit README says otherwise; the code wins.
- The toolkit rounds halves away from zero, like MATLAB (C2c), and drops a box exactly 50% inside a region (C2a).
- The toolkit cap is the first 500 file rows, not the 500 best (C5).
- The toolkit's final mean is weighted by the number of images containing each class (C11): 25 instead of 50.
- The toolkit rejects an empty detection file.

### Limits

- M3 was checked against the toolkit on 50 images, not 548. On full val the toolkit under Octave would take about 1.5 hours: 523 seconds for 50 images. The port computes full val in 14 seconds.
- The subset was drawn with `numpy.random.default_rng(0)`; the image list is stored in `parity.json`.
