# EXP-012: постоянная скорость и постоянное ускорение

Протокол записан до загрузки highD. Прогон не начат.

The protocol is written before a highD download. The run has not started.

---

## Русский

### 1. Основание

Прогноз считается по готовым траекториям в метрах, не по роликам EXP-010. Кандидат — highD (Институт автомобильной техники RWTH Aachen). На странице издателя набор бесплатен для некоммерческого академического использования и выдаётся после ручной заявки на levelxdata.com. Заявка не подавалась. Файлы не загружались. inD в этот протокол не входит.

Внешняя таблица, не замена своего прогона: Tian et al., Sensors, 2022, doi:10.3390/s22114295. На highD за горизонт 5 с ADE постоянной скорости 1,49 м, LSTM 1,43 м.

### 2. Вопрос

Каковы ADE и FDE постоянной скорости на отложенных записях highD, и меняет ли их один переход к постоянному ускорению.

### 3. Что меняется, по порядку

Сначала только постоянная скорость: положение в конце истории плюс средняя скорость истории, умноженная на время вперёд.

Следующий фактор, отдельным чтением: постоянное ускорение, полином второй степени по той же истории. LSTM, GRU и Transformer не обучаются, пока оба чтения не записаны.

История 2 с. Горизонт 3 с. ADE и FDE считаются отдельно на 1, 2 и 3 с.

### 4. Что не меняется

Разбиение по целым записям и местам съёмки. Детектор и ByteTrack в этот протокол не входят.

### 5. Результат

Загрузка и прогон не начаты.

---

## English

### 1. Basis

The forecast is computed on prepared trajectories in metres, not on the EXP-010 recordings. The candidate is highD (Institute for Automotive Engineering, RWTH Aachen). On the publisher's page the set is free for non-commercial academic use and is released after a manual application at levelxdata.com. The application was not submitted. The files were not downloaded. inD is not part of this protocol.

An external table, not a substitute for our own run: Tian et al., Sensors, 2022, doi:10.3390/s22114295. On highD over a 5 s horizon the constant-velocity ADE is 1.49 m and the LSTM ADE is 1.43 m.

### 2. Question

What ADE and FDE constant velocity reaches on held-out highD recordings, and whether one change to constant acceleration moves those errors.

### 3. What changes, in order

First, constant velocity only: the position at the end of the history plus the mean velocity of the history times the lead time.

The next factor, as its own reading: constant acceleration, a degree-2 polynomial on the same history. LSTM, GRU, and Transformer are not trained until both readings are written.

History is 2 s. The horizon is 3 s. ADE and FDE are computed separately at 1, 2, and 3 s.

### 4. What does not change

The split is by whole recordings and sites. The detector and ByteTrack are not part of this protocol.

### 5. Result

Download and the run have not started.
