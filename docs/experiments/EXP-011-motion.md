# EXP-011: плоскость дороги и скорость

Протокол записан после EXP-010. Калибровки для роликов VID нет, поэтому метры и км/ч не публикуются.

The protocol is written after EXP-010. The VID recordings have no calibration, so metres and km/h are not published.

---

## Русский

### 1. Основание

EXP-010 дал историю идентификаторов на семи роликах VisDrone2019-VID-val: HOTA 0.2062, IDF1 0.4514, MOTA 0.2161. В разметке VID нет часов и нет соответствий плоскости дороги. Столбец `time` равен номеру кадра.

### 2. Вопрос

Как из истории \((x, y, t)\) получить сглаженную скорость, не объявляя её в км/ч без калибровки камеры.

### 3. Что фиксируется

Опорная точка объекта — середина нижнего ребра рамки. Гомография строится не менее чем по четырём парам «точка кадра — точка плоскости». Она применяется только если эти пары измерены для этой камеры.

Сглаживание — фильтр Калмана с постоянной скоростью. Состояние \((x, y, v_x, v_y)\). Шаг по времени берётся из разности меток. Скорость по двум соседним сырым детекциям не используется.

### 4. Что не публикуется

На VisDrone2019-VID-val измеренных соответствий нет. Скорость в км/ч для этих роликов не вычисляется. Прогноз траектории в этот протокол не входит.

### 5. Результат

Функции гомографии и фильтра записаны. Прогона в метрах нет.

---

## English

### 1. Basis

EXP-010 produced an identity history on the seven VisDrone2019-VID-val recordings: HOTA 0.2062, IDF1 0.4514, MOTA 0.2161. The VID labels have no clock and no road-plane correspondences. The `time` column is the frame index.

### 2. Question

How to obtain a smoothed speed from a history \((x, y, t)\) without publishing it in km/h when the camera is not calibrated.

### 3. What is fixed

The object anchor is the midpoint of the bottom edge of the box. A homography is built from at least four image-to-plane pairs. It is applied only when those pairs were measured for that camera.

Smoothing is a constant-velocity Kalman filter. The state is \((x, y, v_x, v_y)\). The time step is the difference of the timestamps. Speed is not taken from two neighbouring raw detections.

### 4. What is not published

VisDrone2019-VID-val has no measured correspondences. A speed in km/h is not computed for these recordings. Trajectory forecasting is not part of this protocol.

### 5. Result

The homography and the filter are recorded. There is no run in metres.
