# Evaluation metrics specification

Three separate results are computed from one set of predictions. They follow three different standards and are never mixed.

| Id | Name | Reference implementation | Pinned version |
|---|---|---|---|
| M1 | Ultralytics parity | `ultralytics.utils.metrics` | ultralytics 8.4.223 |
| M2 | COCO-style size evaluation | `pycocotools.cocoeval.COCOeval` | pycocotools 2.0.11 |
| M3 | VisDrone toolkit evaluation | VisDrone2018-DET-toolkit, MATLAB | commit `005445782213e20cb91bc50a597db3dd949e749a` (2019-04-28) |

Русский текст идёт первым. English follows with the same section numbers. The case table in section 6 is shared.

---

## Русский

### 1. Общий вход

Все три метрики читают одну выгрузку `val_capture.npz`. Её пишет `CaptureValidator` изнутри валидатора Ultralytics, поэтому предобработка, letterbox, NMS, пороги и номера классов совпадают по построению.

Настройки выгрузки: `imgsz=640`, `batch=8`, `quantize=16`, `conf=0.001`, `iou=0.7`, `max_det=10000`, `rect=True` (validation Ultralytics), split `val`.

`max_det=10000` выше максимума кандидатов на кадр на val (6928), поэтому выход NMS не обрезается. Предел baseline, 902, обрезал 445 кадров из 548 (`docs/baseline/max_det_sensitivity.csv`). M2 и M3 применяют свои пределы сами к необрезанным предсказаниям.

Для каждого кадра выгрузка хранит:

- имя файла, `ori_shape`, форму входа сети и `ratio_pad`
- детекции в порядке выхода NMS (по убыванию уверенности): рамка во входе сети, рамка в пикселях исходного кадра (`scale_boxes`, как в `pred_to_json`), уверенность, класс 0–9
- разметку в координатах входа сети, как её построил `_prepare_batch`
- матрицу TP самого Ultralytics, `(число детекций, 10)`

test-dev не читается без флага `--final-holdout`.

### 2. M1, Ultralytics parity

Цель — побитно повторить валидатор Ultralytics на той же выгрузке.

- **Разметка:** рамки из `_prepare_batch`, то есть обработанные метки, умноженные на размер входа. Источник: `ultralytics/models/yolo/detect/val.py`, `_prepare_batch`.
- **Координаты:** вход сети после letterbox.
- **IoU:** `box_iou` в float32: `inter / (area1 + area2 - inter + 1e-7)`. При площадях больше примерно 1 пикселя слагаемое `1e-7` поглощается округлением float32. Источник: `ultralytics/utils/metrics.py`, `box_iou`.
- **Предел детекций:** уже применён в NMS (`max_det` на кадр по всем классам). M1 ничего не отсекает повторно.
- **Сопоставление:** `_match_iou`. IoU обнуляется для пар разных классов. Детекции идут в порядке NMS. На каждом пороге детекция берёт свободную рамку с максимальным IoU, при равенстве первую (`argmax`). Условие — `IoU >= порог`. Пороги: `torch.linspace(0.5, 0.95, 10)` в float32. Источник: `ultralytics/utils/metrics.py`, `_match_iou`; `validator.py`, `match_predictions`.
- **AP:** `ap_per_class` и `compute_ap`. Внутри класса детекции стабильно сортируются по убыванию уверенности сразу по всем кадрам. Recall = TP / число рамок класса, precision = TP / ранг. Огибающая справа налево, AP = среднее огибающей в 101 точке `linspace(0, 1, 101)`. Индекс точки — `1 + searchsorted(recall, x)`. Источник: `ultralytics/utils/metrics.py`, `compute_ap`, `ap_per_class`.
- **Среднее:** простое среднее по классам, у которых есть разметка.
- **Рабочая точка FP/FN:** уверенность `x[i]`, где `i = argmax(smooth(mean_по_классам(F1), 0.1))`, `x = linspace(0, 1, 1000)`. Это точка на графике `BoxF1_curve.png`.

### 3. M2, COCO-style по размерам

Точная семантика `pycocotools`, сверяемая с ним самим.

- **Разметка:** сырые аннотации VisDrone, категории 1–10, обрезанные по границе кадра тем же правилом, что в `edge_brain.data.convert`. Это те же рамки, что в обработанных метках, но в целых пикселях. `area = w · h`, `iscrowd = 0`. Категории 0 и 11 в M2 не входят.
- **Детекции:** рамки выгрузки в пикселях исходного кадра, `[x, y, w, h]`. `score` — уверенность, категория — класс + 1. Порядок внутри кадра — порядок NMS.
- **IoU:** `maskUtils.iou` для рамок, float64. `w = min(x_d + w_d, x_g + w_g) - max(x_d, x_g)`, при `w <= 0` IoU = 0; так же для `h`. Затем `i = w · h`, `u = a_d + a_g - i`.
- **Предел:** `maxDets` на кадр **и класс**, лучшие по уверенности (`mergesort`). Основной предел — 500, по конвенции VisDrone. Дополнительный — 100, умолчание COCO. Источник: `cocoeval.py`, `evaluateImg`, `dt[0:maxDet]`.
- **Диапазоны площади (пиксели исходного кадра):**

  | Метка | Диапазон |
  |---|---|
  | all | `[0, 1e10]` |
  | tiny | `[0, 16²]` |
  | small | `[16², 32²]` |
  | medium | `[32², 96²]` |
  | large | `[96², 1e10]` |
  | coco_small | `[0, 32²]` |

  Границы включительные: условие игнора `area < lo or area > hi`. Рамка площадью ровно 32² входит и в small, и в medium.
- **Сопоставление** (`evaluateImg`), отдельно на каждый порог, кадр, класс и диапазон:
  1. Рамка разметки вне диапазона получает флаг игнора.
  2. Рамки разметки сортируются: сначала обычные, потом игнорируемые (`mergesort`).
  3. Детекции идут по убыванию уверенности.
  4. Детекция перебирает рамки разметки. Уже сопоставленные пропускаются. Если найдена обычная пара и началась зона игнорируемых, перебор останавливается. Пара принимается, если `IoU >= min(t, 1 - 1e-10)`, и заменяет прежнюю при равном или большем IoU, то есть при равенстве выигрывает последняя.
  5. Детекция в паре с игнорируемой рамкой сама игнорируется.
  6. **Непарная детекция с площадью вне диапазона игнорируется.** Это строка `# set unmatched detections outside of area range to ignore` в `evaluateImg`, правило COCO.
- **AP** (`accumulate`): детекции всех кадров склеиваются в порядке `imgId` и сортируются `mergesort` по убыванию уверенности. Игнорируемые не входят ни в TP, ни в FP. `recall = TP / число обычных рамок`, `precision = TP / (TP + FP + eps)`. Огибающая, затем 101 точка `searchsorted(recall, recThrs, side='left')`; точки за последним recall равны 0. Класс без обычной разметки в диапазоне получает -1 и выпадает из среднего.
- **AR:** recall на последней детекции, среднее по порогам и классам с разметкой.
- **Ограничение семантики.** FP, которые модель поставила с площадью вне диапазона, AP этого диапазона не штрафуют. Поэтому в отчёте по каждому диапазону выводится число детекций, исключённых этим правилом на пороге 0.5.

### 4. M3, VisDrone toolkit

Перенос официального тулкита. Сверка с самим тулкитом под GNU Octave 11.3 пройдена на 16 синтетических случаях и на 50 кадрах val (`docs/baseline/evaluator_parity.md`), поэтому результат называется **эквивалентом тулкита VisDrone**. На полном val тулкит под Octave не запускался: около 10 секунд на кадр.

Порядок операций (`saveAnnoRes` → `dropObjectsInIgr` → `calcAccuracy` → `evalRes` → `VOCap`):

1. **Вход.**
   - Разметка — сырые файлы VisDrone без обрезки; меняется только формат, хвостовые запятые убираются.
   - Детекции — текст в формате VisDrone: `left, top, w, h, score, category, -1, -1`. В основном прогоне строки внутри кадра отсортированы по убыванию уверенности; тулкит сам не пересортировывает.
   - Размер кадра берётся из файла изображения.
2. **Удаление по зонам** (`dropObjectsInIgr`). Выполняется только если в кадре есть хотя бы одна зона категории 0.
   - Каждая зона `[x, y, w, h]` после `max(1, ·)` закрашивает в маске строки `y … min(H, y+h)` и столбцы `x … min(W, x+w)`, обе границы включительно, нумерация с 1. Получается `(w+1) × (h+1)` пикселей.
   - Для каждой рамки разметки категорий 1–11 и каждой детекции: `pos = max(1, round([x y w h]))`. `round` в MATLAB округляет половину от нуля.
   - Число закрашенных пикселей рамки считается по интегральному изображению как сумма по строкам `y+1 … y+h` и столбцам `x+1 … x+w`, с обрезкой индексов по кадру.
   - Рамка остаётся, только если `закрашено / (w · h) < 0.5`. Значит, рамка ровно на 50% в зоне удаляется.
   - Правило не зависит от класса и применяется до сопоставления. Зоны в сопоставлении не участвуют.
3. **Флаг игнора разметки.** `score` 0 становится флагом игнора 1. В val `score=0` встречается только у категорий 0 и 11.
4. **Предел** (`calcAccuracy`): для `maxDets ∈ {1, 10, 100, 500}` берутся первые `maxDets` строк кадра **в порядке файла** после удаления, по всем классам. Затем выбираются строки текущего класса.
5. **Классы:** 1–10. В сопоставление класса `c` попадают только рамки разметки класса `c`. **Категория 11 не попадает ни в один класс**, поэтому детекции на объектах «others» считаются FP. В README тулкита сказано обратное; спецификация следует коду, а проверяет это случай C4.
6. **Сопоставление** (`evalRes`): детекции стабильно сортируются по убыванию уверенности, разметка — по флагу игнора (обычные сначала).
   - Перекрытие (`compOas`) в непрерывных координатах: `inter / (a_d + a_g − inter)`; для игнорируемой разметки `inter / a_d`.
   - Детекция пропускает сопоставленные обычные рамки. Пара принимается при `oa >= thr` и заменяет прежнюю при равном или большем перекрытии, то есть при равенстве выигрывает последняя.
   - После любой найденной пары перебор останавливается на первой игнорируемой рамке. Пара с игнорируемой рамкой даёт детекции флаг -1.
   - Пороги — `0.5:0.05:0.95`.
7. **Накопление.** Детекции класса склеиваются по кадрам в порядке имён файлов и стабильно сортируются по убыванию уверенности.
   - `tp` — накопленная сумма меток 1, `fp` — меток 0; метка -1 не входит ни туда, ни туда.
   - `rec = tp / max(1, N)`, где `N` — все рамки разметки класса, включая игнорируемые.
   - `prec = tp / max(1, tp + fp)`.
8. **AR:** `max(rec)` на каждом `maxDets`; если детекций нет, 0.
9. **AP** (`VOCap`): интерполяция VOC по всем точкам, считается на `maxDets = 500`.
   - `mrec = [0; rec; 1]`, `mpre = [0; prec; 0]`.
   - Огибающая справа налево, затем сумма `(mrec(i) − mrec(i−1)) · mpre(i)` по точкам, где recall меняется.
10. **Среднее.** `evalClass` пополняется классом **на каждом кадре**, где класс есть после удаления. Поэтому `AP_all = mean2(AP(evalClass, :))` — среднее по классам, взвешенное числом кадров с классом. AP50, AP75 и AR считаются так же.
11. **Единицы:** проценты.

Известные ограничения тулкита:

- пустой файл детекций или разметки тулкит не принимает: Octave `load` падает с `unable to determine file format`. Это проверяет тест `test_toolkit_fails_on_empty_detection_file`; порт считает такой кадр кадром без детекций;
- ветка игнорируемой разметки классов 1–10 на val не срабатывает: таких рамок там нет.

### 5. Где документация расходится с кодом

| Утверждение в документации | Что делает код | Источник |
|---|---|---|
| Детекции на «others» не учитываются (README тулкита, FAQ) | Категория 11 не входит в разметку ни одного класса; детекции на ней — FP | `calcAccuracy.m`, `idxGtCurClass` |
| «Modified based on PASCAL VOC and MS-COCO» | AP — VOC по всем точкам; среднее взвешено числом кадров | `VOCap.m`, `calcAccuracy.m` |
| maxDets=500 | Первые 500 строк файла, не 500 лучших | `calcAccuracy.m`, `det(1:min(size(det,1),maxDets), 6)` |
| Ultralytics `max_det` | На кадр по всем классам; COCO `maxDets` — на кадр и класс | `nms.py`, `cocoeval.py` |
| Документация Ultralytics: 300 поднимается до максимума разметки | Только значение ровно 300: standalone до максимума val (317), тренер до максимума train и val (902) | `detect/val.py`, `_check_max_det` |

### 6. Синтетические случаи

См. общую таблицу ниже раздела English 6. Кадр 200×200, рамки `[left, top, w, h]` в пикселях, класс car, если не указано иное. Пара «GT2 + det2» — рамка `[120,120,40,40]` и точная детекция на ней с уверенностью 0.8; она нужна, чтобы AP был информативным.

Если ожидаемое значение, выписанное вручную, расходится с эталоном, исправляется спецификация, а не эталон.

### 7. Критерии сверки

- M1 против выгрузки Ultralytics: 0 расхождений в матрице TP по каждой детекции; AP по классам с разницей не больше 1e-6.
- M2 против `pycocotools` на той же выгрузке: AP и AR по каждому классу и диапазону с разницей не больше 1e-6.
- M3 против тулкита под Octave на тех же файлах: `AP_all`, AP50, AP75, AR1–AR500 с разницей не больше 1e-4 процента.
- Пока сверка метрики не пройдена, её числа не публикуются.

---

## English

### 1. Shared input

All three metrics read one capture, `val_capture.npz`. `CaptureValidator` writes it from inside the Ultralytics validator, so preprocessing, letterbox, NMS, thresholds, and class ids are identical by construction.

Capture settings: `imgsz=640`, `batch=8`, `quantize=16`, `conf=0.001`, `iou=0.7`, `max_det=10000`, `rect=True` (Ultralytics validation), split `val`.

`max_det=10000` is above the largest per-image candidate count on val (6928), so NMS output is never cut. The baseline cap of 902 cut 445 of 548 images (`docs/baseline/max_det_sensitivity.csv`). M2 and M3 apply their own caps to the uncut predictions.

Per image the capture stores:

- the file name, `ori_shape`, the network input shape, and `ratio_pad`
- detections in NMS output order (descending confidence): the box in input space, the box in original-image pixels (`scale_boxes`, as in `pred_to_json`), confidence, and class 0–9
- ground truth in input space, as built by `_prepare_batch`
- the Ultralytics TP matrix, `(detections, 10)`

test-dev is not read without `--final-holdout`.

### 2. M1, Ultralytics parity

Goal: reproduce the Ultralytics validator bit for bit on the same capture.

- **Ground truth:** boxes from `_prepare_batch`, which are the processed labels scaled to input size. Source: `ultralytics/models/yolo/detect/val.py`, `_prepare_batch`.
- **Coordinates:** network input after letterbox.
- **IoU:** `box_iou` in float32: `inter / (area1 + area2 - inter + 1e-7)`. Above roughly 1 pixel of area, the `1e-7` term is lost to float32 rounding. Source: `ultralytics/utils/metrics.py`, `box_iou`.
- **Detection cap:** already applied in NMS (`max_det` per image across classes). M1 applies no second cap.
- **Matching:** `_match_iou`. IoU is zeroed for different-class pairs. Detections follow NMS order. At each threshold a detection takes the free ground-truth box with the highest IoU, the first one on ties (`argmax`). The condition is `IoU >= threshold`. Thresholds are `torch.linspace(0.5, 0.95, 10)` in float32. Source: `ultralytics/utils/metrics.py`, `_match_iou`; `validator.py`, `match_predictions`.
- **AP:** `ap_per_class` and `compute_ap`. Inside a class, detections from all images are stably sorted by descending confidence. Recall = TP / class box count, precision = TP / rank. The envelope runs right to left; AP is the envelope mean at 101 points `linspace(0, 1, 101)`, indexed by `1 + searchsorted(recall, x)`. Source: `ultralytics/utils/metrics.py`, `compute_ap`, `ap_per_class`.
- **Mean:** plain mean over classes that have ground truth.
- **FP/FN operating point:** confidence `x[i]` with `i = argmax(smooth(class-mean F1, 0.1))` and `x = linspace(0, 1, 1000)`. This is the point on `BoxF1_curve.png`.

### 3. M2, COCO-style size evaluation

Exact `pycocotools` semantics, checked against `pycocotools` itself.

- **Ground truth:** raw VisDrone annotations, categories 1–10, clipped to the frame with the same rule as `edge_brain.data.convert`. These are the processed-label boxes in integer pixels. `area = w · h`, `iscrowd = 0`. Categories 0 and 11 are not part of M2.
- **Detections:** capture boxes in original-image pixels, `[x, y, w, h]`, with `score` = confidence and category = class + 1. Order within an image follows NMS.
- **IoU:** `maskUtils.iou` for boxes, float64. `w = min(x_d + w_d, x_g + w_g) - max(x_d, x_g)`; if `w <= 0` IoU is 0; same for `h`. Then `i = w · h`, `u = a_d + a_g - i`.
- **Cap:** `maxDets` per image **and per class**, best by confidence (`mergesort`). The headline cap is 500, the VisDrone convention. A second cap of 100 is the COCO default. Source: `cocoeval.py`, `evaluateImg`, `dt[0:maxDet]`.
- **Area ranges (original-image pixels):**

  | Label | Range |
  |---|---|
  | all | `[0, 1e10]` |
  | tiny | `[0, 16²]` |
  | small | `[16², 32²]` |
  | medium | `[32², 96²]` |
  | large | `[96², 1e10]` |
  | coco_small | `[0, 32²]` |

  Bounds are inclusive: the ignore test is `area < lo or area > hi`. A box of exactly 32² falls in both small and medium.
- **Matching** (`evaluateImg`), separately per threshold, image, class, and range:
  1. A ground-truth box outside the range is flagged ignore.
  2. Ground truth is sorted regular first, ignored last (`mergesort`).
  3. Detections go in descending confidence.
  4. A detection scans the ground truth. Already-matched boxes are skipped. Once a regular match is held and the ignored block begins, the scan stops. A pair is accepted if `IoU >= min(t, 1 - 1e-10)` and replaces the previous one on equal or higher IoU, so the last one wins a tie.
  5. A detection matched to an ignored box is itself ignored.
  6. **An unmatched detection whose own area is outside the range is ignored.** This is the line `# set unmatched detections outside of area range to ignore` in `evaluateImg`, the COCO rule.
- **AP** (`accumulate`): detections from all images are concatenated in `imgId` order and sorted by descending confidence with `mergesort`. Ignored detections are neither TP nor FP. `recall = TP / regular ground truth`, `precision = TP / (TP + FP + eps)`. Envelope, then 101 points `searchsorted(recall, recThrs, side='left')`; points past the last recall are 0. A class with no regular ground truth in the range gets -1 and is left out of the mean.
- **AR:** recall at the last detection, averaged over thresholds and classes that have ground truth.
- **Limit of this semantics.** False positives that the model sized outside a range do not penalize that range's AP. The report therefore prints, per range, how many detections this rule excluded at IoU 0.5.

### 4. M3, VisDrone toolkit evaluation

A port of the official toolkit. The check against the toolkit itself under GNU Octave 11.3 passed on 16 synthetic cases and on 50 val images (`docs/baseline/evaluator_parity.md`), so the result is called **VisDrone toolkit-equivalent**. The toolkit was not run on full val under Octave: it takes about 10 seconds per image.

Order of operations (`saveAnnoRes` → `dropObjectsInIgr` → `calcAccuracy` → `evalRes` → `VOCap`):

1. **Input.**
   - Ground truth: raw VisDrone files, unclipped. Only the format changes: trailing commas are stripped.
   - Detections: VisDrone text rows `left, top, w, h, score, category, -1, -1`. In the main run, rows within an image are sorted by descending confidence; the toolkit does not re-sort them.
   - Frame size comes from the image file.
2. **Region drop** (`dropObjectsInIgr`). Runs only when the image has at least one category-0 region.
   - Each region `[x, y, w, h]`, after `max(1, ·)`, fills mask rows `y … min(H, y+h)` and columns `x … min(W, x+w)`, both ends inclusive, 1-based. That is `(w+1) × (h+1)` pixels.
   - Every ground-truth box of categories 1–11 and every detection uses `pos = max(1, round([x y w h]))`. MATLAB `round` rounds half away from zero.
   - The box's filled pixel count comes from the integral image, summed over rows `y+1 … y+h` and columns `x+1 … x+w`, with indices clipped to the frame.
   - A box is kept only if `filled / (w · h) < 0.5`, so a box exactly 50% inside is dropped.
   - The rule ignores class and runs before matching. Regions never take part in matching.
3. **Ground-truth ignore flag.** `score` 0 becomes ignore flag 1. In val, `score=0` occurs only for categories 0 and 11.
4. **Cap** (`calcAccuracy`): for `maxDets ∈ {1, 10, 100, 500}`, take the first `maxDets` rows of the image **in file order** after the drop, across classes. Then select rows of the current class.
5. **Classes:** 1–10. Matching for class `c` sees only ground truth of class `c`. **Category 11 enters no class**, so detections on "others" objects are false positives. The toolkit README says the opposite; this spec follows the code, and case C4 checks it.
6. **Matching** (`evalRes`): detections are stably sorted by descending score; ground truth by ignore flag, regular first.
   - Overlap (`compOas`) in continuous coordinates: `inter / (a_d + a_g − inter)`; for ignored ground truth, `inter / a_d`.
   - A detection skips matched regular boxes. A pair is accepted at `oa >= thr` and replaces the previous one on equal or higher overlap, so the last one wins a tie.
   - After any match, the scan stops at the first ignored box. A match to an ignored box sets the detection flag to -1.
   - Thresholds are `0.5:0.05:0.95`.
7. **Accumulation.** Class detections are concatenated per image in file-name order and stably sorted by descending score.
   - `tp` is the running count of flag 1, `fp` of flag 0; flag -1 counts in neither.
   - `rec = tp / max(1, N)`, where `N` is every ground-truth box of the class, ignored ones included.
   - `prec = tp / max(1, tp + fp)`.
8. **AR:** `max(rec)` at each `maxDets`; 0 if there are no detections.
9. **AP** (`VOCap`): VOC all-point interpolation, computed at `maxDets = 500`.
   - `mrec = [0; rec; 1]`, `mpre = [0; prec; 0]`.
   - Envelope right to left, then the sum of `(mrec(i) − mrec(i−1)) · mpre(i)` where recall changes.
10. **Mean.** `evalClass` gets the class appended **for every image** that contains it after the drop. So `AP_all = mean2(AP(evalClass, :))` is a class mean weighted by the number of images containing the class. AP50, AP75, and AR follow the same rule.
11. **Units:** percent.

Known toolkit limits:

- the toolkit rejects an empty detection or annotation file: Octave `load` fails with `unable to determine file format`. Test `test_toolkit_fails_on_empty_detection_file` checks this; the port treats such an image as having no detections;
- the ignored-ground-truth branch for classes 1–10 never triggers on val: there are no such boxes.

### 5. Where documentation and code disagree

| Documentation says | Code does | Source |
|---|---|---|
| Detections on "others" are not considered (toolkit README, FAQ) | Category 11 is in no class's ground truth; detections on it are FP | `calcAccuracy.m`, `idxGtCurClass` |
| "Modified based on PASCAL VOC and MS-COCO" | AP is VOC all-point; the mean is weighted by image count | `VOCap.m`, `calcAccuracy.m` |
| maxDets=500 | The first 500 rows of the file, not the 500 best | `calcAccuracy.m`, `det(1:min(size(det,1),maxDets), 6)` |
| Ultralytics `max_det` | Per image across classes; COCO `maxDets` is per image and class | `nms.py`, `cocoeval.py` |
| Ultralytics docs: 300 is raised to the label maximum | Only the exact value 300: standalone to the val maximum (317), the trainer to the train and val maximum (902) | `detect/val.py`, `_check_max_det` |

### 6. Synthetic cases

Frame 200×200, boxes `[left, top, w, h]` in pixels, class car unless stated. "GT2 + det2" is box `[120,120,40,40]` with an exact detection at confidence 0.8. It is there so the AP is informative.

If a hand-derived expected value disagrees with a reference implementation, the spec is corrected, not the reference.

| Case | Setup | M1 AP50-95 | M2 AP | M3 AP_all, % |
|---|---|---:|---:|---:|
| C1 | GT1 `[10,10,40,40]`; region 0 `[52,10,60,60]`; det1 `[24,10,56,40]` 0.9 (IoU 0.371 to GT1, 51.8% in region); GT2 + det2 | 0.252475 | all 0.252475 | 50.0; AR1 = AR500 = 50.0 |
| C2a | as C1, region at x = 53: det1 exactly 50% in region | 0.252475 | all 0.252475 | 50.0 |
| C2b | as C1, region at x = 54: det1 48.2% in region | 0.252475 | all 0.252475 | 25.0 |
| C2c | as C2b, det1 `[24.5,10,55.5,40]`: MATLAB `round` gives `[25,10,56,40]`, exactly 50%; banker's rounding would give 48.2% | 0.252475 | all 0.252475 | 50.0 |
| C3 | GT3 `[60,20,20,20]` fully in region `[52,10,60,60]`, no detection on it; GT2 + det2 | 0.504950 | all 0.504950 | 100.0 |
| C4 | category 11 box `[120,20,30,30]` (score 0); car det on it 0.95; GT2 + det2; no regions | 0.5 | all 0.5 | 50.0 (README reading: 100.0) |
| C5 | car GT `[10,10,40,40]`; 500 pedestrian det rows `[150,150,10,10]` 0.5, then the car det `[10,10,40,40]` 0.9 as row 501; no pedestrian GT | 1.0 | all 1.0 (maxDets 500 and 100) | 0.0; AR500 = 0.0 |
| C6 | GT `[10,10,32,32]` (area exactly 32²) + exact det 0.9 | 1.0 | small 1.0, medium 1.0, coco_small 1.0, tiny -1, large -1 | 100.0 |
| C7 | tiny GT `[10,10,10,10]` + exact det 0.6; FP det `[100,100,50,50]` 0.9 (area 2500) | 0.5 | tiny 1.0 (1 det excluded by area); all 0.5; medium -1 | 50.0 |
| C8a | two identical GT `[10,10,40,40]`; one exact det 0.9 | 0.504950 | all 0.504950 | 50.0 |
| C8b | GT `[10,10,40,40]`; det A exact 0.9; det B `[12,10,40,40]` 0.8 (IoU 0.905) | 1.0 | all 1.0 | 100.0 |
| C9 | GT `[10,10,40,40]`; det `[10,10,40,20]` 0.9, IoU exactly 0.5 | AP50 1.0, AP50-95 0.1 | all: AP50 1.0, AP 0.1 | AP_50 100.0, AP_all 10.0 |
| C10a | car GT tiny `[10,10,10,10]` + det 0.9; bus GT large `[50,50,100,100]` + det 0.8 | 1.0 | tiny 1.0 (bus left out), large 1.0, all 1.0 | 100.0 |
| C10b | image P: only a category-11 box `[150,150,10,10]`, car det `[50,50,20,20]` 0.9; image Q: car GT `[10,10,40,40]` + det 0.8 | 0.5 | all 0.5 | 50.0 |
| C10c | image R: car GT `[10,10,40,40]`, no detections; image S: car GT + exact det 0.9 | 0.504950 | all 0.504950 | port 50.0; the toolkit rejects the empty file |
| C11 | image A: car GT `[10,10,40,40]` + det 0.9; images B, C, D: pedestrian GT `[50,50,10,20]`, no pedestrian det, one bus det `[150,150,20,20]` 0.3 each; no bus GT | 0.5 | all 0.5 | 25.0 (plain mean would be 50.0) |
| C12 | GT `[10,10,20,20]`, `[50,10,20,20]`, `[90,10,20,20]`; dets: on GT1 0.9, FP `[150,150,20,20]` 0.8, on GT2 0.7 | 0.554455 | all 0.554455 | 55.5556 |

Derivations of the less obvious values:

- C1 in M1 and M2: an FP at rank 1, a TP at rank 2, two ground-truth boxes. Recall is 0 then 0.5, precision 0 then 0.5. The envelope is 0.5 up to recall 0.5, so 51 of 101 points equal 0.5: AP = 25.5 / 101 = 0.252475.
- C1 in M3: det1 is dropped, the TP is the only detection, recall 0.5 at precision 1. VOC area: 0.5 · 1 = 0.5.
- C2b in M3: `mrec = [0, 0, 0.5, 1]`, envelope `[0.5, 0.5, 0.5, 0]`; recall changes at points 3 and 4: 0.5 · 0.5 = 0.25.
- C9: at threshold 0.5 the pair is a TP (`>=`); at 0.55 and above it is an FP. One TP threshold out of ten gives 0.1. In float32, `1600 + 1e-7` rounds to 1600, so Ultralytics also gets IoU exactly 0.5.
- C11 in M3: `evalClass = [pedestrian, pedestrian, pedestrian, car]`, car AP 100, pedestrian AP 0: (100 + 0 + 0 + 0) / 4 = 25.
- C12 in M2: points 0–0.33 (34 points) take 1, points 0.34–0.66 (33 points) take 2/3: (34 + 22) / 101 = 0.554455. In M3: 1/3 · 1 + 1/3 · 2/3 = 5/9.

### 7. Parity criteria

- M1 against the Ultralytics capture: 0 mismatches in the per-detection TP matrix; per-class AP within 1e-6.
- M2 against `pycocotools` on the same capture: AP and AR per class and range within 1e-6.
- M3 against the toolkit under Octave on the same files: `AP_all`, AP50, AP75, AR1–AR500 within 1e-4 percentage points.
- No number from a metric is published before that metric passes parity.
