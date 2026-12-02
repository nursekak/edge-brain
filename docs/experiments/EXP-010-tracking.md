# EXP-010: ByteTrack на VisDrone2019-VID

Протокол записан до загрузки и до прогона. Прогон выполнен на VisDrone2019-VID-val.

The protocol is written before download and before the run. The run was made on VisDrone2019-VID-val.

---

## Русский

### 1. Основание

Детектор зафиксирован на `experiments/detection/visdrone_yolo11n_imgsz960-2`. EXP-007, EXP-008 и EXP-009 при imgsz 960 дали падение AP tiny. Этот прогон не меняет детектор.

UA-DETRAC (Wen et al., Computer Vision and Image Understanding, 2020, doi:10.1016/j.cviu.2020.102907) описывает 8250 транспортных средств и 1,21 млн рамок, то есть идентификатор относится к объекту на протяжении ролика. Сайт распространения, указанный в статье (`detrac-db.rit.albany.edu`), на 2026-12-03 не отдаёт ни текста соглашения, ни файлов. Страница лаборатории CVML Университета Олбани описывает набор и не публикует условия загрузки. Стороннее указание CC BY 3.0 на странице издателя не найдено. Свежая копия без читаемого разрешения издателя не берётся.

VisDrone2019-VID распространяется AISKYEYE, Тяньцзиньский университет, на условиях CC BY-NC-SA 3.0: некоммерческое использование, указание авторства, производные под той же лицензией (https://aiskyeye.com/data-protection/). Строка разметки VID: `frame, target_id, x, y, w, h, score, category, truncation, occlusion`. `target_id` сохраняется внутри одного ролика. VisDrone2019-DET в этот прогон не входит.

### 2. Вопрос

Сохраняет ли ByteTrack идентификатор объекта между кадрами на отложенных роликах VisDrone2019-VID-val, если детекции даёт замороженный YOLO11n imgsz 960.

### 3. Что меняется

Один фактор: трекер ByteTrack из Ultralytics, файл `bytetrack.yaml`, без изменения порогов. Свой код хранит идентификаторы, пишет CSV и считает метрики. Вторая реализация ассоциации не пишется.

Загружается только valset VID. Ссылка Google Drive из репозитория VisDrone/VisDrone-Dataset 2026-12-03 вернула отказ по квоте. Файл `VisDrone2019-VID-val.zip` берётся из копии этого val-архива на Hugging Face, `AndriiDemk/visDrone_copy`. Train, test-dev и testset-challenge не загружаются. UA-DETRAC не загружается.

### 4. Что не меняется

Веса детектора, imgsz 960, seed тех весов 42, mosaic 1.0, `scale` 0.5, CIoU. Детектор не дообучается. Ролики не режутся на кадры train и val: оценка идёт по целым роликам официального val.

### 5. Метрики

На разметке со `score = 1` и категорией вне \{0, 11\}. Сопоставление — венгерский алгоритм, IoU 0.5, без учёта класса.

- HOTA: среднее по порогам локализации 0.05, 0.10, …, 0.95 от \(\sqrt{\mathrm{DetA}\cdot\mathrm{AssA}}\).
- IDF1: идентичность траекторий.
- MOTA: \(1 - (\mathrm{FP}+\mathrm{FN}+\mathrm{IDSW})/\mathrm{GT}\).

Числовой порог до прогона не назначается. В разметке VID нет метки времени. Столбец `time` в CSV равен номеру кадра, не секундам.

CSV: `track_id, frame, time, class_id, x, y, w, h`.

### 6. Правила

Отчёт публикуется, если посчитаны все три метрики на всех роликах val и CSV записан. Сравнение с другим трекером в этот протокол не входит.

### 7. Результат

Valset: 7 роликов, 2846 кадров. Веса `experiments/detection/visdrone_yolo11n_imgsz960-2/weights/best.pt`. Детектор не дообучался. Пороги ByteTrack оставлены как в поставке `bytetrack.yaml`; детекции передаются с `conf=0.1`, это `track_low_thresh` того файла.

На всех роликах val, идентификаторы роликов разведены при сводке:

- HOTA 0.2062
- IDF1 0.4514
- MOTA 0.2161

GT 114132, FP 39178, FN 47657, IDSW 2628. Числовой порог не назначался. CSV `experiments/tracking/visdrone2019_vid_val/tracks.csv`. Столбец `time` равен номеру кадра. Отчёт: [exp010/summary.json](exp010/summary.json).

---

## English

### 1. Basis

The detector is fixed at `experiments/detection/visdrone_yolo11n_imgsz960-2`. EXP-007, EXP-008, and EXP-009 at imgsz 960 recorded a drop in AP tiny. This run does not change the detector.

UA-DETRAC (Wen et al., Computer Vision and Image Understanding, 2020, doi:10.1016/j.cviu.2020.102907) describes 8,250 vehicles and 1.21 million boxes, so an identifier refers to an object across a recording. The distribution site named in the paper (`detrac-db.rit.albany.edu`) served neither an agreement nor the files on 2026-12-03. The CVML laboratory page at the University at Albany describes the set and does not publish download terms. A third-party CC BY 3.0 mark was not found on the publisher's page. A fresh copy without a readable grant from the publisher is not taken.

VisDrone2019-VID is distributed by AISKYEYE, Tianjin University, under CC BY-NC-SA 3.0: non-commercial use, attribution, and derivatives under the same license (https://aiskyeye.com/data-protection/). A VID row is `frame, target_id, x, y, w, h, score, category, truncation, occlusion`. `target_id` persists inside one recording. VisDrone2019-DET is not part of this run.

### 2. Question

Whether ByteTrack keeps an object identity across frames on the held-out VisDrone2019-VID-val recordings when the boxes come from the frozen YOLO11n imgsz 960 weights.

### 3. What changes

One factor: the Ultralytics ByteTrack tracker, file `bytetrack.yaml`, with its thresholds left as shipped. Our code stores identities, writes the CSV, and computes the metrics. A second association implementation is not written.

Only the VID val set is downloaded. The Google Drive link in the VisDrone/VisDrone-Dataset repository returned a quota error on 2026-12-03. The file `VisDrone2019-VID-val.zip` is taken from the Hugging Face copy of that val archive, `AndriiDemk/visDrone_copy`. Train, test-dev, and the challenge test set are not downloaded. UA-DETRAC is not downloaded.

### 4. What does not change

The detector weights, imgsz 960, the seed of those weights (42), mosaic 1.0, `scale` 0.5, CIoU. The detector is not fine-tuned. Recordings are not split into train and val frames: evaluation uses whole recordings of the official val set.

### 5. Metrics

Ground truth rows with `score = 1` and category outside \{0, 11\}. Matching is the Hungarian algorithm at IoU 0.5, without using class.

- HOTA: the mean over localization thresholds 0.05, 0.10, …, 0.95 of \(\sqrt{\mathrm{DetA}\cdot\mathrm{AssA}}\).
- IDF1: trajectory identity.
- MOTA: \(1 - (\mathrm{FP}+\mathrm{FN}+\mathrm{IDSW})/\mathrm{GT}\).

No numeric target is set before the run. The VID files carry no clock. The CSV `time` column is the frame index, not seconds.

CSV columns: `track_id, frame, time, class_id, x, y, w, h`.

### 6. Rules

The report is published when all three metrics are computed on every val recording and the CSV is written. A comparison with another tracker is not part of this protocol.

### 7. Result

Val set: 7 recordings, 2846 frames. Weights `experiments/detection/visdrone_yolo11n_imgsz960-2/weights/best.pt`. The detector was not fine-tuned. ByteTrack thresholds are the ones shipped in `bytetrack.yaml`; detections are passed at `conf=0.1`, which is `track_low_thresh` in that file.

On every val recording, with identities kept distinct across recordings in the pool:

- HOTA 0.2062
- IDF1 0.4514
- MOTA 0.2161

GT 114132, FP 39178, FN 47657, IDSW 2628. No numeric target was set. CSV `experiments/tracking/visdrone2019_vid_val/tracks.csv`. The `time` column is the frame index. Report: [exp010/summary.json](exp010/summary.json).
