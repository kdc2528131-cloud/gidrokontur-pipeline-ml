# ГидроКонтур-МЛ — Интеллектуальная система прогнозирования аварийности и акустической диагностики трубопроводов с замкнутым циклом MLOps

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![PostgreSQL 16](https://img.shields.io/badge/PostgreSQL-16-336791.svg)](https://www.postgresql.org/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-orange.svg)](LICENSE)

Выпускная квалификационная работа по программе **«Инженер-архитектор в сфере искусственного интеллекта»** (АНО ВО «Университет Иннополис»).

Интерактивный демонстрационный стенд проекта: **https://иванайский.рф**

---

## 1. Назначение системы и нормативно-физическая база

Операторы городских тепловых сетей и водоканалов эксплуатируют протяжённые подземные трубопроводы в условиях сезонного промерзания грунта, увлажнения минераловатной изоляции в непроходных каналах и внутренней коррозии (**СП 124.13330.2012 «Тепловые сети»**, **СП 31.13330.2021 «Водоснабжение»**, **ГОСТ 32388-2013**, Правила технической эксплуатации тепловых энергоустановок). Годовая ремонтная квота охватывает около `100–200` участков из `6 000`, поэтому критически важны точное ранжирование очереди планового ремонта и мгновенная реакция на результаты полевой диагностики.

Платформа **«ГидроКонтур-МЛ»** объединяет 5 взаимосвязанных контуров в замкнутый цикл MLOps:

| Контур | Физическая природа и метод | Рабочий диапазон | Назначение в системе |
|---|---|---|---|
| **Контактный УЗТ (`UT_A`, `UT_B`)** | Пьезоэлектрическая толщинометрия стенки в камерах и шурфах | **2–5 МГц** | Прямые опорные измерения толщины стенки (мм) для калибровки `Diagnose` |
| **QA Gatekeeper** | Входной DSP-контроль + `IsolationForest` + `RandomForest` + `SHA-256` | **50 Гц – 8 кГц** | Отбраковка клиппинга АЦП, тишины, повторов, декогерентности и гармонического спуфинга |
| **Locate (`1D/2D-CNN` + ТДОА)** | Гидроакустические волны утечки в столбе воды и стенке (`c_K`) | **50 Гц – 10 кГц** (`200–4 000 Гц`) | Классификация состояния (`N = 135` OOF) и координата утечки по гидроупругой скорости Кортевега–Жуковского |
| **Diagnose (ГОСТ 32388 + RUL)** | Дисперсионные изгибные волны стенки + прочностной расчёт ГОСТ 32388 | **200–4 500 Гц** + опоры УЗТ | Реконструкция минимальной толщины стенки, отбраковочного предела `h_crit` и остаточного ресурса `RUL` |
| **Monitor & Predict** | Потоковый ночной шум логгеров (`Kafka`) + калиброванные ансамбли и `LSTM` | Горизонты **3 мес.** и **12 мес.** | Экстренная диспетчеризация активных свищей (`Ранг #1`) и плановый рейтинг капремонта (`Top-100 / Top-200`) |

---

## 2. Архитектура платформы и 4 логических слоя данных

![Архитектура ГидроКонтур-МЛ](docs/architecture.png)

1. **PostgreSQL 16 (4 логических слоя + MLOps Registry)** — [`sql/schema.sql`](sql/schema.sql), [`sql/layers.sql`](sql/layers.sql), [`sql/queries.sql`](sql/queries.sql), [`src/etl_pipeline.py`](src/etl_pipeline.py):
   - **Layer 1 (`RAW`):** `raw_pipes`, `raw_events`, `raw_repairs`, `raw_inspections`, `raw_climate` (результат **WebScraping** HTML-метеоархива по 6 гидрогеологическим зонам с подмешиванием реальных наблюдений открытого API **Open-Meteo ERA5 за 2024 г.** [`open_meteo_real_2024.html`](data/samples/open_meteo_real_2024.html) / [`open_meteo_real_capture_2024.json`](data/samples/open_meteo_real_capture_2024.json) напрямую в столбцы `era5_temp_mean_c`, `era5_freeze_thaw_days` и `era5_source_url` — [`src/data/weather_scraper.py`](src/data/weather_scraper.py)), `raw_wav_registry`.
   - **Layer 2 (`CLEANED`):** `clean_pipes`, `clean_events`, `clean_repairs`, `clean_inspections` (импутация пропусков, фильтрация выбросов, дедупликация, двойной фильтр времени `measured_at <= as_of_date AND recorded_at <= as_of_date`).
   - **Layer 3 (`ENRICHED`):** `enriched_pipe_sections` (отбраковочная толщина по ГОСТ 32388-2013, кольцевые мембранные напряжения, гидроупругая скорость Кортевега–Жуковского `c_K`, остаточный ресурс `RUL`, годовая сумма реальных дней перехода 0 °C ERA5 `era5_freeze_thaw_days_2024`).
   - **Layer 4 (`FEATURES` — Offline Feature Store):** `feat_predict_dataset` (`PK: sys_id, as_of_date`, хранимая функция `build_features_as_of()`), протаскивающая реальный признак `era5_freeze_thaw_days_12m` без утечки из будущего.
2. **Redis 7 Online Feature Store (`< 50 мс`)** — [`src/feature_store/online_store.py`](src/feature_store/online_store.py): оперативное хранение векторов `gk:section:{sys_id}` и реестра `gk:pcm_registry` (с автоматическим локальным fallback для автономных unit-тестов).
3. **Apache Kafka 3.8 (KRaft)** — [`streaming/producer.py`](streaming/producer.py), [`streaming/consumer.py`](streaming/consumer.py): топик `gidrokontur.monitor.telemetry`, `enable_auto_commit=False`, ручной `commit()`, хронологический контроль по `observed_at` (устаревшие/повторные пакеты не перетирают более свежие показания в Redis) и идемпотентное восстановление Redis после сбоя.
4. **FastAPI + Русскоязычная веб-панель + PyJWT RBAC + Docker Compose** — [`api/main.py`](api/main.py), [`api/static/index.html`](api/static/index.html), [`deployment/docker-compose.yml`](deployment/docker-compose.yml). В ответах API жёстко разделены модели по горизонтам: `risk_score_3m` всегда рассчитывается обученной `DualBranchLSTM` (3 мес.), `risk_score_12m` — выбранной годовой моделью (`CatBoost v2` / `LogReg v1` / `LSTM-12m`), а оперативное решение срочного выезда отдаётся отдельным флагом `urgent_dispatch`.

> **Независимое синтетическое происхождение данных и карт (полное право открытой публикации):** все численные метрики моделей (`N = 6 000`) и обе геовизуализации веб-стенда созданы соавторами ВКР полностью независимо на синтетической основе и свободны от NDA или ограничений КИИ: (1) граф сети 165,4 км (`api/static/heat_network_data.json`) представляет собой авторскую синтетическую геометрию, вручную проложенную вдоль открытых контуров застройки (`© OpenStreetMap contributors, ODbL`) с процедурно синтезированными диаметрами, событиями и скорами (без выгрузок эксплуатационных БД); (2) секторальная сетка 250 × 250 м (`api/static/astana_water_map.html`) построена поверх открытой подложки `© OpenStreetMap contributors (ODbL)` с синтезированными модельными рангами без использования закрытых схем трубопроводов и колодцев.

---

## 3. Результаты экспериментов, калибровка вероятностей и кросс-валидация

### 3.1. Акустические и расчётные модули (4-fold `StratifiedGroupKFold` / `GroupKFold` Out-of-Fold)

| Модуль / Модель | Методика валидации | Фактические метрики |
|---|---|---|
| **QA Gatekeeper** (`IsolationForest + RF`) | 4-fold OOF (`N = 160` WAV, без текстовых тегов) | `OOF Accuracy = 1.0000`, `OOF F1-macro = 1.0000` |
| **Locate `1D-CNN + BiLSTM`** | 4-fold OOF (`N = 135` физических WAV, 33 группы) | `OOF Accuracy = 0.9926`, `OOF F1-macro = 0.9926` |
| **Locate `2D-CNN`** (`STFT + когерентность`) | 4-fold OOF (`N = 135` физических WAV, 33 группы) | `OOF Accuracy = 1.0000`, `OOF F1-macro = 1.0000` |
| **Locate Мягкий ансамбль + ТДОА** | 4-fold OOF (`N = 135`) + `45` активных утечек | `OOF Accuracy = 1.0000`, медиана ошибки ТДОА = **`0.66 м`** |
| **Diagnose `Ridge` + ГОСТ 32388** | Абляция 4-fold OOF (`N = 135`): без УЗТ vs с УЗТ | Наивная: `0.806 мм` → Только акустика: `0.526 мм` → С УЗТ: **`0.252 мм`** |

### 3.2. Таблица А — Выбор модели и Optuna HPO строго на `Validation 2024-01-01` (исходы 2024 г.)

Все модели обёрнуты в `CalibratedClassifierCV` (`Sigmoid` / `Isotonic`), обеспечивая `Brier Score` строго ниже константы (`Brier Skill Score > 0`):

| Алгоритм | Конфигурация | Precision@100 | Recall@200 | ROC-AUC | PR-AUC | Brier | Brier Skill |
|---|---|---|---|---|---|---|---|
| `logreg` | Default (`passport_only`) | `0.96` | `0.169` | `0.8900` | `0.7680` | `0.0808` | `+47.8%` |
| `logreg` | Default (`+field`) | `0.96` | `0.170` | `0.8956` | `0.7802` | `0.0787` | `+49.1%` |
| `logreg` | Optuna + Calibrated | `0.96` | `0.171` | `0.8968` | `0.7801` | `0.0786` | `+49.2%` |
| `rf` | Default (`passport_only`) | `0.93` | `0.161` | `0.8921` | `0.7494` | `0.0833` | `+46.1%` |
| `rf` | Default (`+field`) | `0.97` | `0.167` | `0.9023` | `0.7834` | `0.0760` | `+50.8%` |
| `rf` | Optuna + Calibrated | `0.96` | `0.166` | `0.9028` | `0.7857` | `0.0753` | `+51.3%` |
| `catboost` | Default (`passport_only`) | `0.97` | `0.167` | `0.9032` | `0.7797` | `0.0768` | `+50.3%` |
| `catboost` | Default (`+field`) | `0.96` | `0.169` | `0.9053` | `0.7946` | `0.0739` | `+52.2%` |
| `catboost` | **Optuna + Calibrated** * | `0.98` | `0.168` | `0.9090` | `0.7990` | `0.0731` | `+52.7%` |
| `lightgbm` | Default (`passport_only`) | `0.97` | `0.167` | `0.9007` | `0.7760` | `0.0785` | `+49.2%` |
| `lightgbm` | Default (`+field`) | `1.00` | `0.169` | `0.9046` | `0.7940` | `0.0751` | `+51.4%` |
| `lightgbm` | Optuna + Calibrated | `0.98` | `0.168` | `0.9089` | `0.7972` | `0.0743` | `+52.0%` |

### 3.3. Таблица Б — Итоговая слепая оценка зафиксированных моделей (`Blind Holdout 2024-12-31`, исходы 2025 г., синтетический стенд `N = 6 000`)

| Модель | Горизонт | Precision@100 | Recall@200 | Lift@100 | ROC-AUC | PR-AUC | Brier | Brier Skill |
|---|---|---|---|---|---|---|---|---|
| `constant_climatology` (базовая частота) | 12 мес. | `0.14` | `0.025` | `0.76x` | `0.5000` | `0.1847` | `0.1507` | `-0.11%` |
| `gost_physics_heuristic` (ГОСТ 32388) | 12 мес. | `0.90` | `0.164` | `4.87x` | `0.8486` | `0.6647` | `0.1294` | `+14.1%` |
| `predict_v1_2023` (`LogReg Calibrated`) | 12 мес. | `0.96` | `0.172` | `5.2x` | `0.8917` | `0.7608` | `0.0795` | `+47.2%` |
| **`predict_v2_2024_closed_loop` (`catboost` locked)** | **12 мес.** | **`0.97`** | **`0.175`** | **`5.25x`** | **`0.9082`** | **`0.7957`** | **`0.0727`** | **`+51.7%`** |
| `predict_lstm_v2` (`DualBranchLSTM`, 4 среза) | **3 мес.** | `0.36` | `0.145` | `4.9x` | `0.8294` | `0.2824` | `0.0577` | `+15.3%` |
| `predict_lstm_v2` (`DualBranchLSTM`, 4 среза) | 12 мес. | `0.92` | `0.170` | `4.98x` | `0.8782` | `0.7427` | `0.0819` | `+45.6%` |

На синтетической контрольной выборке средний прирост ROC-AUC модели `v2` относительно переобученной на том же окне `LogReg` составил `+0.0153`. Парный блочный бутстрэп дал 95%-й доверительный интервал от `0.0104` до `0.0205`.

---

## 4. Демонстрация замкнутого цикла на участке `GK-SYS-001417`

Воспроизводится скриптом [`scripts/demo_single_section_loop.py`](scripts/demo_single_section_loop.py) и интерактивной кнопкой в веб-панели ([`data/processed/closed_loop_demo_report.json`](data/processed/closed_loop_demo_report.json)):

| Этап и дата | Операция | Результат по участку `GK-SYS-001417` (`92.81 м`, `D=250 мм`, сталь) |
|---|---|---|
| **1. `2024-09-01`** | Базовый рейтинг (`12м: v1`, `3м: LSTM`) | `risk_3m = 0.2484`, `risk_12m = 0.8148`, `urgent_dispatch = False`, **Ранг `#574 / 6000`**; `engineer` -> `HTTP 403` |
| **2. `2024-09-05`** | Полевая диагностика (`QA` + `Locate` + `Diagnose` + `Kafka`) | WAV: `PASS` (`3859.38 Гц`); `Locate`: `active_leak`, ТДОА `33.73 м` (истина `34.5 м`); `Diagnose`: `3.74 мм` (`ГОСТ h_crit = 2.692 мм`); логгер: `+8.1 дБ` |
| **3. `2024-09-06`** | **Действие A — Мгновенный Online Re-Scoring (без переобучения)** | Флаг **`urgent_dispatch = True` (`АВАРИЙНЫЙ ВЫЕЗД`)**, чистые вероятности: `risk_3m = 0.3979`, `risk_12m = 0.8315`, участок выведен на **`#1 место из 6000`**! |
| **4. `2024-09-11`** | Капитальная замена участка (`12 м`, стенка `7.0 мм`) + Re-Score | Аварийный статус снят, `risk_3m` снизился до **`0.0157`**, **Ранг снизился до `#4434`** |
| **5. `2025-01-01`** | **Действие B — Пакетное переобучение и активация `v2`** | Роль `manager` -> `HTTP 403`; `admin` переключил реестр на `predict_v2_2024_closed_loop` (`catboost_optuna_calibrated`) |

---

## 5. Быстрый запуск и воспроизводимость

```bash
# 1. Установка зависимостей
python -m pip install -r requirements.txt

# 2. (Опционально) Перегенерация эталонного бенчмарка и переобучение всех моделей с нуля
python -m scripts.generate_benchmark_data
python -m src.models.train_demo_models

# 3. Прогон 5-этапного сценария замкнутого цикла и автотестов (покрытие > 75%)
python -m scripts.demo_single_section_loop
python -m pytest --cov=src --cov=api --cov=streaming -v

# 4. Локальный запуск веб-панели и OpenAPI (http://127.0.0.1:8000)
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# 5. Запуск полного 5-контейнерного стека (PostgreSQL 16 + Redis 7 + Kafka 3.8 + API + Consumer)
docker compose -f deployment/docker-compose.yml up -d --build
```

---

## 6. Отчёт, презентация и исследовательские ноутбуки

- [`docs/report.pdf`](docs/report.pdf) — выпускной технический отчёт (7 обязательных разделов по регламенту Иннополиса).
- [`docs/presentation.pdf`](docs/presentation.pdf) — презентация защиты (12 слайдов 16:9).
- [`docs/architecture.png`](docs/architecture.png) — архитектурная схема 4 слоёв данных, Feature Store, Kafka и ML-контуров.
- [`notebooks/01_data_preparation.ipynb`](notebooks/01_data_preparation.ipynb) — EDA, очистка пропусков/выбросов/дубликатов, WebScraping климата и проверка WAV QA.
- [`notebooks/02_baseline_model.ipynb`](notebooks/02_baseline_model.ipynb) — климатологическая константа, эвристика ГОСТ 32388, калиброванный `LogReg v1` и ошибка ТДОА.
- [`notebooks/03_model_experiments.ipynb`](notebooks/03_model_experiments.ipynb) — гипотезы H1–H4, 4 алгоритма + Optuna HPO на `Validation 2024-01-01`, OOF CNN и дизайн A/B-теста.
- [`notebooks/04_final_model.ipynb`](notebooks/04_final_model.ipynb) — слепой тест `Holdout 2025`, кривые калибровки, абляция синтетики, анализ ошибок и траектория `GK-SYS-001417`.

---

## 7. Авторы и распределение работ

| Участник | Роль и выполненные задачи |
|---|---|
| **Иванайский Александр Александрович** (`1@8131.ru`) | Архитектура 4 слоёв PostgreSQL 16 (SQL + ETL), модуль WebScraping метеоархива, Offline/Online Feature Store (`Redis 7`), потоковый контур `Apache Kafka` (ручной commit), сервис `FastAPI` с `PyJWT RBAC`, русскоязычная веб-панель, `Docker Compose` и `GitHub Actions CI`. |
| **Иванайский Евгений Анатольевич** (`8131@list.ru`) | Физико-математическая постановка диагностики (СП 124.13330, ГОСТ 32388-2013, скорость Кортевега–Жуковского), входной шлюз `QA Gatekeeper`, модели `Locate` (`1D-CNN+BiLSTM`, `2D-CNN`, ТДОА) и `Diagnose`, калиброванные модели `Predict` (`Optuna HPO`, `DualBranchLSTM`), EDA и анализ ошибок. |
