# EDGE BRAIN: прогноз движения с неподвижной камеры

Направление продукта. Детектор, который уже измерен, остаётся первым уровнем. Этот файл не меняет очередь detection и не создаёт каталоги кода.

Product direction. The detector that is already measured stays the first layer. This file does not change the detection queue and does not create code directories.

Машина записи: RTX 3070, 8 ГБ. Числа TensorRT с этой карты на другое железо не переносятся.

Recording machine: RTX 3070, 8 GB. TensorRT numbers from this card do not transfer to other hardware.

---

## Русский

### 1. Что система должна делать

Неподвижная камера смотрит на один участок дороги. Система обнаруживает транспорт, сохраняет идентичность между кадрами, восстанавливает движение и предсказывает положение на горизонте до 3 секунд. Предупреждение о конфликте траекторий строится только после того, как прогноз проверен на отложенных последовательностях.

На первом этапе нет движущейся камеры, нескольких камер, 3D, управления автомобилем и обучения с подкреплением.

### 2. Четыре слоя

Слой можно заменить, не переписывая остальные.

| Слой | Вопрос | Первая реализация | Метрики |
|---|---|---|---|
| Perception | Что на кадре | YOLO11n, уже измерен на VisDrone2019-DET | mAP50-95, AP tiny, AP small |
| Tracking | Какой это объект | ByteTrack, свой менеджер треков | HOTA, IDF1, MOTA |
| Motion | Как он двигался | Kalman, скорость и ускорение по времени кадра | сверка с разметкой, если она в метрах |
| Forecasting | Куда он может сместиться | Constant Velocity, затем Constant Acceleration | ADE, FDE на 1, 2 и 3 с |

LSTM или GRU — отдельный фактор после математического baseline. Transformer, несколько гипотез траектории и учёт соседей идут ещё позже. Прогноз и обнаружение конфликта — разные задачи.

### 3. Две системы координат

Детекция и трекинг живут в пикселях. Скорость в км/ч и прогноз в метрах живут на плоскости дороги.

Опорная точка машины — середина нижнего ребра рамки. Перевод в метры — гомография по калибровке этой камеры. Плоскость дороги должна быть приблизительно плоской. Без измеренных точек калибровки прогноз остаётся в пикселях, и скорость в км/ч не публикуется.

### 4. Данные

VisDrone2019-DET остаётся датасетом детектора. Кадры DET не становятся последовательностями.

Для трекинга и прогноза нужны видео с идентификаторами и будущими координатами. Кандидаты, которые ещё не скачаны и чьи лицензии не проверены: UA-DETRAC для дорожной камеры, highD для первого прогноза на траекториях, inD для перекрёстков. В одну обучающую выборку они не смешиваются. Разбиение train/validation/test идёт по целым записям и местам съёмки.

Первый новый экспериментальный блок после очереди detection — tracking baseline, не нейросетевой прогноз. Качество истории движения ограничивает всё, что считается после неё.

### 5. Что остаётся впереди у детектора

Пока не закрыты [EXP-006-second-seed.md](../experiments/EXP-006-second-seed.md) и выбранная им ветка `scale`, конфигурации detection не меняются ради трекинга или прогноза. Orange Pi и INT8 не являются критерием качества траектории.

Прогноз не используется для управления реальным транспортом.

---

## English

### 1. What the system does

A fixed camera watches one road segment. The system detects vehicles, keeps identity across frames, recovers motion, and predicts position out to 3 seconds. A trajectory-conflict warning is built only after the forecast has been checked on held-out sequences.

The first stage has no moving camera, no camera rig, no 3D, no vehicle control, and no reinforcement learning.

### 2. Four layers

A layer can be replaced without rewriting the others.

| Layer | Question | First implementation | Metrics |
|---|---|---|---|
| Perception | What is in the frame | YOLO11n, already measured on VisDrone2019-DET | mAP50-95, AP tiny, AP small |
| Tracking | Which object it is | ByteTrack, our own track manager | HOTA, IDF1, MOTA |
| Motion | How it moved | Kalman, velocity and acceleration from frame time | check against labels when those labels are in metres |
| Forecasting | Where it may move | Constant Velocity, then Constant Acceleration | ADE, FDE at 1, 2, and 3 s |

LSTM or GRU is a separate factor after the mathematical baseline. A transformer, multiple trajectory hypotheses, and neighbour interaction come later. Forecasting and conflict detection are different tasks.

### 3. Two coordinate systems

Detection and tracking live in pixels. Speed in km/h and a forecast in metres live on the road plane.

The vehicle anchor is the midpoint of the bottom edge of the box. The conversion to metres is a homography from that camera's calibration. The road has to be approximately flat. Without measured calibration points the forecast stays in pixels, and a speed in km/h is not published.

### 4. Data

VisDrone2019-DET stays the detector dataset. DET frames do not become sequences.

Tracking and forecasting need video with identities and future coordinates. Candidates that are not downloaded yet, and whose licenses are not checked: UA-DETRAC for a road camera, highD for the first trajectory forecast, inD for intersections. They are not mixed into one training set. The train/validation/test split is by whole recordings and sites.

The first new experiment block after the detection queue is a tracking baseline, not a neural forecast. The quality of the motion history limits everything computed after it.

### 5. What the detector still has in front of it

Until [EXP-006-second-seed.md](../experiments/EXP-006-second-seed.md) and the `scale` branch it selects are closed, detection configs are not changed to serve tracking or forecasting. The Orange Pi and INT8 are not a trajectory-quality criterion.

A forecast is not used to control real traffic.
