# Заметки по китайским статьям

Это не протокол и не повод менять уже прочитанные прогоны. Следующий фактор записывается отдельно и до запуска.

These are not a protocol and they do not change runs that are already read. The next factor is written separately and before it is launched.

---

## Русский

### Детекция мелких объектов

Цифры ниже сняты с Faster R-CNN и DetectoRS, не с YOLO11n. Между статьями их не складывают.

Ближайшие однофакторные кандидаты после EXP-008:

- NWD, Уханьский университет, arXiv:2206.13996. Боксы сравнивают как двумерные гауссианы. На VisDrone у DetectoRS прирост сидит в диапазоне tiny. На YOLO11n это был бы один член лосса или одно сходство в назначении, не готовый патч.
- Similarity Distance, Национальный университет оборонных технологий, arXiv:2407.02394. В назначении меток IoU заменяют на сходство центров и формы. Мерили на якорном RPN.

RFLA (Ухань, arXiv:2208.08738) тоже меняет назначение, но привязано к рецептивным полям уровней пирамиды.

Не следующий однофакторный прогон: SR-TOD (Тяньцзинь, arXiv:2405.11276) добавляет голову реконструкции. YOLC (Бэйхан, arXiv:2404.06180) меняет backbone, голову и тестовые кропы. ESOD (Чжэцзян и Alibaba, arXiv:2407.16424) режет кадр и считает голову только по оставшимся центрам.

Кандидат был записан протоколом EXP-009. На прогоне imgsz 960 при \(C = 12.7\) сработал пункт 1: замена CIoU на NWD стоит tiny-объектов.

### Прогноз траекторий

Полезная таблица для будущего сравнения с постоянной скоростью: Тянь и соавторы, Тунцзи, Sensors 2022, DOI 10.3390/s22114295. На highD за 5 с ADE постоянной скорости 1,49 м, LSTM 1,43 м. На прямой магистрали выигрыш маленький. Горизонты и выборки разных статей не складываются.

Transformer и графовое внимание откладываются, пока нет своего constant velocity и constant acceleration. Это совпадает с [../forecasting/ROADMAP.md](../forecasting/ROADMAP.md). Трекинг по-прежнему не стартует на VisDrone2019-DET.

---

## English

### Small-object detection

The numbers below are from Faster R-CNN and DetectoRS, not from YOLO11n. They are not added across papers.

The nearest one-factor candidates after EXP-008:

- NWD, Wuhan University, arXiv:2206.13996. Boxes are compared as 2D Gaussians. On VisDrone the DetectoRS gain sits in the tiny range. On YOLO11n that would be one loss term or one assignment similarity, not a ready-made patch.
- Similarity Distance, National University of Defense Technology, arXiv:2407.02394. Label assignment replaces IoU with a similarity of centers and shape. It was measured on an anchor RPN.

RFLA (Wuhan, arXiv:2208.08738) also changes assignment, and it is tied to the receptive fields of the pyramid levels.

Not a next one-factor run: SR-TOD (Tianjin, arXiv:2405.11276) adds a reconstruction head. YOLC (Beihang, arXiv:2404.06180) changes the backbone, the head, and test-time crops. ESOD (Zhejiang and Alibaba, arXiv:2407.16424) cuts the frame and runs the head only on the centers that remain.

That candidate was registered as EXP-009. On the imgsz-960 run at \(C = 12.7\), rule 1 fired: replacing CIoU with NWD costs tiny objects.

### Trajectory forecasting

The useful table for a later comparison with constant velocity is Tian and coauthors, Tongji, Sensors 2022, DOI 10.3390/s22114295. On highD over 5 s, constant-velocity ADE is 1.49 m and LSTM ADE is 1.43 m. On a straight highway the gain is small. Horizons and splits from different papers are not added together.

A transformer and graph attention wait until this project has its own constant velocity and constant acceleration. That matches [../forecasting/ROADMAP.md](../forecasting/ROADMAP.md). Tracking still does not start on VisDrone2019-DET.
