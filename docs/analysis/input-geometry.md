# Input geometry

Размер объектов VisDrone val на входе сети при `imgsz` 640, 960 и 1280. Числа сняты с валидационного датасета Ultralytics (`scripts/input_geometry_report.py`), формула масштаба не подставлялась.

Object size of VisDrone val at the network input for `imgsz` 640, 960, and 1280. Numbers come from the Ultralytics validation dataset (`scripts/input_geometry_report.py`), not from a scale formula.

Данные / data: [input_geometry_summary.csv](input_geometry_summary.csv), [input_geometry_by_class.csv](input_geometry_by_class.csv), [input_geometry_shapes.json](input_geometry_shapes.json).

![Short side of GT boxes at the network input](input_geometry_short_side.png)

---

## Русский

### 1. Как измерено

Датасет собран так же, как его собирает валидатор: `rect=True`, `pad=0.5`, stride 32, batch 8. Для каждого кадра записаны коэффициент `ratio_pad` и форма тензора, которые вернул `__getitem__`. Размер рамки равен обрезанной рамке разметки, умноженной на этот коэффициент.

В val три размера кадра: 1360×765 (408 кадров), 960×540 (121), 1920×1080 (19). Все — 16:9.

### 2. Масштаб объектов

| `imgsz` | Медиана короткой стороны, px | Короче 4 px | Короче 8 px | Короче 16 px | Медиана площади, px² |
|---:|---:|---:|---:|---:|---:|
| 640 | 8.7 | 14.3% | 45.2% | 79.8% | 127 |
| 960 | 13.0 | 3.6% | 26.9% | 60.4% | 286 |
| 1280 | 17.3 | 1.5% | 14.3% | 45.2% | 508 |

Площадь каждого объекта при 960 ровно в 2.25 раза больше, чем при 640, а при 1280 — в 4.0 раза. Минимум и максимум отношения по всем кадрам совпали.

На 640 почти половина рамок val короче 8 px по короткой стороне. Сильнее всего это бьёт по людям:

| Класс | Короче 8 px при 640 | при 960 | при 1280 |
|---|---:|---:|---:|
| pedestrian | 73.5% | 51.9% | 30.1% |
| people | 63.0% | 39.3% | 19.5% |
| motor | 49.5% | 26.9% | 12.7% |
| bicycle | 48.6% | 26.2% | 13.7% |
| car | 26.9% | 12.6% | 6.5% |

Порог 8 px — шаг ячейки P3 у YOLO11. Это ориентир, а не граница: объект меньше ячейки может быть найден. Связь с пропусками проверяет EXP-002, а не этот расчёт.

### 3. Цена вычислений

| `imgsz` | Форма тензора val | Уникальных форм | Площадь тензора к 640 |
|---:|---|---:|---:|
| 640 | 384×672 | 1 | 1.00 |
| 960 | 576×992 | 1 | 2.21 |
| 1280 | 736×1312 | 1 | 3.74 |

Все кадры 16:9, поэтому rect-батчи дают одну форму на каждый размер. Площадь тензора растёт медленнее площади объекта, потому что относительная доля паддинга до кратного 32 уменьшается.

### 4. Где новой информации нет

При 960 кадры 960×540 идут в родном разрешении, а 1360×765 и 1920×1080 уменьшаются меньше, чем при 640. При 1280 121 кадр размером 960×540 **увеличивается** в 1.33 раза: пиксели интерполируются, деталей не добавляется. Для EXP-003 это значит, что прирост на 1280 частично проверяет масштаб признаков, а не детализацию.

### 5. Обучение — другая геометрия

Числа выше относятся к validation и инференсу. На обучении:

- кадр приводится к длинной стороне `imgsz` (`BaseDataset.load_image`);
- mosaic собирает четыре кадра на холсте `2·imgsz`;
- `RandomPerspective` масштабирует случайно в `[1 − scale, 1 + scale]` = `[0.5, 1.5]` (`augment.py`, `random.uniform(1 - self.scale, 1 + self.scale)`);
- на выходе квадрат `imgsz × imgsz`.

После `close_mosaic` случайный масштаб остаётся. Значит, на обучении объект бывает и вдвое мельче, чем на validation.

---

## English

### 1. Method

The dataset is built the way the validator builds it: `rect=True`, `pad=0.5`, stride 32, batch 8. For each image the `ratio_pad` gain and the tensor shape returned by `__getitem__` are recorded. A box size is the clipped GT box times that gain.

Val holds three frame sizes: 1360×765 (408 images), 960×540 (121), and 1920×1080 (19). All are 16:9.

### 2. Object scale

| `imgsz` | Median short side, px | Under 4 px | Under 8 px | Under 16 px | Median area, px² |
|---:|---:|---:|---:|---:|---:|
| 640 | 8.7 | 14.3% | 45.2% | 79.8% | 127 |
| 960 | 13.0 | 3.6% | 26.9% | 60.4% | 286 |
| 1280 | 17.3 | 1.5% | 14.3% | 45.2% | 508 |

Every object's area at 960 is exactly 2.25 times its area at 640, and 4.0 times at 1280. The minimum and maximum ratio over all images were equal.

At 640 almost half of the val boxes have a short side under 8 px. People are hit hardest:

| Class | Under 8 px at 640 | at 960 | at 1280 |
|---|---:|---:|---:|
| pedestrian | 73.5% | 51.9% | 30.1% |
| people | 63.0% | 39.3% | 19.5% |
| motor | 49.5% | 26.9% | 12.7% |
| bicycle | 48.6% | 26.2% | 13.7% |
| car | 26.9% | 12.6% | 6.5% |

The 8 px mark is the YOLO11 P3 cell stride. It is a reference, not a limit: an object smaller than one cell can still be found. EXP-002 tests the link to misses; this calculation does not.

### 3. Compute cost

| `imgsz` | Val tensor shape | Unique shapes | Tensor area vs 640 |
|---:|---|---:|---:|
| 640 | 384×672 | 1 | 1.00 |
| 960 | 576×992 | 1 | 2.21 |
| 1280 | 736×1312 | 1 | 3.74 |

Every frame is 16:9, so rect batching gives one shape per size. Tensor area grows more slowly than object area because the relative padding to a multiple of 32 shrinks.

### 4. Where no information is added

At 960, the 960×540 frames run at native resolution, and 1360×765 and 1920×1080 are downscaled less than at 640. At 1280, the 121 frames of 960×540 are **upscaled** by 1.33: pixels are interpolated and no detail is added. For EXP-003 this means a gain at 1280 partly tests feature scale, not detail.

### 5. Training uses a different geometry

The numbers above are for validation and inference. During training:

- each frame is resized to a long side of `imgsz` (`BaseDataset.load_image`);
- mosaic places four frames on a `2·imgsz` canvas;
- `RandomPerspective` scales randomly in `[1 − scale, 1 + scale]` = `[0.5, 1.5]` (`augment.py`, `random.uniform(1 - self.scale, 1 + self.scale)`);
- the output is a square `imgsz × imgsz`.

The random scale stays after `close_mosaic`. So during training an object is sometimes half its validation size.
