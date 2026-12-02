# Дорожная карта после детектора

Порядок блоков. Каталоги кода появляются вместе с реализацией, не этим файлом. Направление: [../architecture/PREDICTIVE-TRAFFIC-INTELLIGENCE.md](../architecture/PREDICTIVE-TRAFFIC-INTELLIGENCE.md).

The order of blocks. Code directories appear with the implementation, not with this file. Direction: [../architecture/PREDICTIVE-TRAFFIC-INTELLIGENCE.md](../architecture/PREDICTIVE-TRAFFIC-INTELLIGENCE.md).

---

## Русский

Один блок меняет один фактор. Численные пороги назначаются после baseline, до следующего обучения, а не задним числом.

| Блок | Состояние | Что закрывает блок |
|---|---|---|
| Detection: EXP-006, затем ветка `scale` | EXP-007, EXP-008 и EXP-009 прочитаны при 960. У NWD сработал пункт 1 | Повтор или неповтор правила EXP-002 на втором seed и один прогон `scale` |
| Tracking baseline | Прочитан на VisDrone2019-VID-val: HOTA 0.2062, IDF1 0.4514, MOTA 0.2161 | ByteTrack на видео с ID, экспорт истории, HOTA и IDF1. VisDrone2019-DET для этого не используется |
| Геометрия и движение | Протокол записан. На VID калибровки нет, км/ч не публикуется | Гомография на контрольных точках, Kalman, скорость по метке времени. км/ч только при калибровке |
| Датасет прогноза | Не начат | Окна истории и будущего из одного источника, разбиение по целым записям. Лицензия проверяется до загрузки |
| Математический прогноз | Протокол записан. highD не загружался: доступ по заявке | Constant Velocity и Constant Acceleration, ADE и FDE на 1, 2 и 3 с, на отложенных записях |
| Нейросетевой прогноз | Не начат | LSTM одним фактором против математического baseline. GRU — следующий отдельный фактор |
| Взаимодействие | Не начат | Соседи и несколько гипотез. Свой протокол |
| Конфликт траекторий | Не начат | TTC и PET после проверенного прогноза. Это не допуск к управлению транспортом |

MVP до любой нейросети прогноза: детектор, ByteTrack, Kalman и Constant Velocity на одном дорожном видео. История движения при этом уже измерена трекерными метриками.

---

## English

One block changes one factor. Numeric targets are set after a baseline and before the next training run, not after the fact.

| Block | State | What closes the block |
|---|---|---|
| Detection: EXP-006, then the `scale` branch | EXP-007, EXP-008, and EXP-009 are read at 960. NWD fired rule 1 | Whether the EXP-002 rule repeats on the second seed, and one `scale` run |
| Tracking baseline | Read on VisDrone2019-VID-val: HOTA 0.2062, IDF1 0.4514, MOTA 0.2161 | ByteTrack on video with IDs, an exported history, HOTA and IDF1. VisDrone2019-DET is not used for this |
| Geometry and motion | Protocol written. VID has no calibration, so km/h is not published | Homography on control points, Kalman, speed from the frame timestamp. km/h only with a calibration |
| Forecast dataset | Not started | History and future windows from one source, split by whole recordings. The license is checked before download |
| Mathematical forecast | Protocol written. highD was not downloaded: access is by application | Constant Velocity and Constant Acceleration, ADE and FDE at 1, 2, and 3 s, on held-out recordings |
| Neural forecast | Not started | LSTM as one factor against the mathematical baseline. GRU is the next separate factor |
| Interaction | Not started | Neighbours and multiple hypotheses. Its own protocol |
| Trajectory conflict | Not started | TTC and PET after a checked forecast. This is not a clearance to control traffic |

The milestone before any neural forecaster is the detector, ByteTrack, Kalman, and Constant Velocity on one road video. The motion history is already measured with tracking metrics by then.
