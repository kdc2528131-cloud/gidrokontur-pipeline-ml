"""
Генератор и автоматический исполнитель 4 аналитических ноутбуков проекта «ГидроКонтур-МЛ»:
  - notebooks/01_data_preparation.ipynb (EDA, очистка пропусков/выбросов/дубликатов, корреляции, WebScraping, WAV QA)
  - notebooks/02_baseline_model.ipynb (климатологическая константа, эвристика ГОСТ 32388, калиброванный LogReg v1, ТДОА)
  - notebooks/03_model_experiments.ipynb (гипотезы H1–H4, 4 алгоритма + Optuna HPO на Validation 2024, OOF CNN, A/B дизайн)
  - notebooks/04_final_model.ipynb (слепой Holdout 2025, кривая калибровки Brier, абляция синтетики, анализ ошибок, цикл #1)
Все ноутбуки исполняются через nbclient с сохранением реальных таблиц и графиков.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nbformat
from nbclient import NotebookClient

from src.config import BASE_DIR

NOTEBOOKS_DIR = BASE_DIR / "notebooks"


def _md(text: str):
    return nbformat.v4.new_markdown_cell(text.strip())


def _code(src: str):
    return nbformat.v4.new_code_cell(src.strip())


def create_notebook_specs() -> dict[str, list]:
    nb01 = [
        _md(
            """
# 01. Разведочный анализ данных (EDA), WebScraping климата и 4 логических слоя хранилища

В ноутбуке выполняется проверка качества данных и структуры 4 слоёв СУБД (**Raw → Cleaned → Enriched → Features**) для сети тепло- и водоснабжения (`6 000` участков, `2019–2025` гг., нормативы **СП 124.13330.2012**, **СП 31.13330.2021**, **ГОСТ 32388-2013**):
1. Аудит сырого слоя (`raw_pipes`): выявление пропусков, дубликатов загрузки и аномальных выбросов с проверкой их устранения в `clean_pipes`.
2. Верификация модуля **WebScraping** регионального метеоархива по 6 гидрогеологическим зонам (`raw_climate`).
3. Статистический и корреляционный анализ признаков витрины `feat_predict_dataset`, проверка отсутствия утечки из будущего (`recorded_at >= measured_at`).
4. Проверка полосы межканальной когерентности и отбраковки брака в `QA Gatekeeper` на корпусе из `160` WAV-файлов.
"""
        ),
        _code(
            """
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import SAMPLES_DIR, WAV_SAMPLES_DIR, MODELS_DIR
from src.etl_pipeline import get_db_engine
from src.qa_gatekeeper.waveform_qa import evaluate_wav_gatekeeper

engine = get_db_engine()
raw_pipes_csv = pd.read_csv(SAMPLES_DIR / "pipes_raw.csv")
tables = [
    "raw_pipes", "clean_pipes", "raw_events", "clean_events",
    "raw_repairs", "clean_repairs", "raw_inspections", "clean_inspections",
    "raw_climate", "enriched_pipe_sections", "feat_predict_dataset",
]
counts = {t: int(pd.read_sql(f"SELECT COUNT(*) AS n FROM {t}", engine).iloc[0, 0]) for t in tables}
print(f"Строк в сыром файле pipes_raw.csv (до дедупликации): {len(raw_pipes_csv)}")
pd.Series(counts, name="row_count").to_frame()
"""
        ),
        _code(
            """
# 1. Отчёт по очистке данных (Блок 2.1: пропуски, дубликаты, выбросы)
clean_pipes = pd.read_sql_table("clean_pipes", engine)
dq_report = pd.DataFrame({
    "Показатель качества данных": [
        "Дубликаты element_id / sys_id",
        "Пропуски длины участка (route_length_m)",
        "Пропуски обратного диаметра (return_diameter_mm)",
        "Пропуски года постройки (construction_year)",
        "Выбросы длины (> 1500 м)",
        "Выбросы года постройки (< 1955 г.)",
    ],
    "До очистки (pipes_raw.csv)": [
        int(raw_pipes_csv["element_id"].duplicated().sum()),
        int(raw_pipes_csv["route_length_m"].isna().sum()),
        int(raw_pipes_csv["return_diameter_mm"].isna().sum()),
        int(raw_pipes_csv["construction_year"].isna().sum()),
        int((raw_pipes_csv["route_length_m"] > 1500).sum()),
        int((raw_pipes_csv["construction_year"] < 1955).sum()),
    ],
    "После очистки (clean_pipes)": [
        int(clean_pipes["sys_id"].duplicated().sum()),
        int(clean_pipes["route_length_m"].isna().sum()),
        int(clean_pipes["return_diameter_mm"].isna().sum()),
        int(clean_pipes["construction_year"].isna().sum()),
        int((clean_pipes["route_length_m"] > 1500).sum()),
        int((clean_pipes["construction_year"] < 1955).sum()),
    ],
})
dq_report
"""
        ),
        _code(
            """
# 2. Статистический анализ числовых и категориальных признаков + корреляции с целевой переменной
feat_2025 = pd.read_sql("SELECT * FROM feat_predict_dataset WHERE as_of_date = '2024-12-31'", engine)
insp_df = pd.read_sql_table("clean_inspections", engine)
violations = int((pd.to_datetime(insp_df["recorded_at"]) < pd.to_datetime(insp_df["measured_at"])).sum())
print(f"Нарушений хронологии инспекций (recorded_at < measured_at): {violations}")
print(f"Доля аварийных участков за 12 мес. (Holdout 2025): {feat_2025['target_12m'].mean():.4f} ({int(feat_2025['target_12m'].sum())} из {len(feat_2025)})")
print(f"Пространственное ст. отклонение циклов замерзания по зонам: {feat_2025['zone_freeze_cycles_12m'].std():.2f}")

num_cols = [
    "pipe_age_years", "route_length_m", "diameter_mm", "hoop_stress_mpa",
    "is_wet_mineral_wool", "events_prev_36m", "clamp_repairs_hist",
    "residual_margin_ratio", "zone_freeze_cycles_12m",
]
corrs = feat_2025[num_cols].corrwith(feat_2025["target_12m"]).sort_values(ascending=False)
print("\\nТоп корреляций Пирсона с годовой аварийностью target_12m:")
print(corrs.round(4).to_string())
"""
        ),
        _code(
            """
# 3. Визуализация: распределение материалов/изоляции, динамика отказов по годам и QA акустического корпуса (160 WAV)
events_df = pd.read_sql_table("clean_events", engine)
events_df["year"] = pd.to_datetime(events_df["event_date"]).dt.year
manifest = pd.read_csv(SAMPLES_DIR / "wav_manifest.csv")

qa_rows = []
for r in manifest.itertuples():
    q = evaluate_wav_gatekeeper(WAV_SAMPLES_DIR / r.file_name, gatekeeper_model_path=MODELS_DIR / "qa_gatekeeper.joblib")
    qa_rows.append({"origin": r.signal_origin, "qa_status": q["qa_status"], "bw_hz": q["coherence_bandwidth_hz"]})
qa_df = pd.DataFrame(qa_rows)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
clean_pipes["material"].value_counts().plot(kind="bar", ax=axes[0], color="#0284c7")
axes[0].set_title("Материалы участков сети (N = 6 000)")
axes[0].set_ylabel("Число участков")

events_df["year"].value_counts().sort_index().plot(kind="bar", ax=axes[1], color="#ea580c")
axes[1].set_title("Динамика зафиксированных отказов (2019–2025)")
axes[1].set_ylabel("Событий в год")

qa_df["qa_status"].value_counts().plot(kind="bar", ax=axes[2], color="#16a34a")
axes[2].set_title("Статусы входного контроля QA (160 WAV)")
axes[2].set_ylabel("Файлов")
plt.tight_layout()
plt.show()
"""
        ),
    ]

    nb02 = [
        _md(
            """
# 02. Базовые модели (Baseline): климатологическая константа, механика ГОСТ 32388, LogReg v1 и ТДОА

Сравнение стартовых ориентиров на отложенном слепом срезе `2024-12-31` (исходы `2025` г., `N = 6 000` участков) и оценка точности субдискретной кросс-корреляционной локализации утечек по гидроупругой скорости Кортевега–Жуковского $c_K$.
"""
        ),
        _code(
            """
from pathlib import Path
import sys
import json
import pandas as pd

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MODELS_DIR, PROCESSED_DIR

holdout_df = pd.read_csv(PROCESSED_DIR / "predict_final_holdout_2025.csv")
base_sub = holdout_df[holdout_df["model_name"].isin([
    "constant_climatology",
    "gost_physics_heuristic",
    "predict_v1_2023 (logreg_calibrated)",
])][["model_name", "precision_at_100", "precision_at_200", "recall_at_200", "lift_at_100", "roc_auc", "pr_auc", "brier_score", "brier_skill_score"]]
base_sub
"""
        ),
        _code(
            """
# Оценка точности локализации утечки методом полосовой кросс-корреляции ТДОА (45 записей активных утечек)
reg = json.loads((MODELS_DIR / "model_registry.json").read_text(encoding="utf-8"))
loc_m = reg["models"]["locate_ensemble"]
print(f"Выборка активных утечек: {loc_m['tdoa_leak_samples']} WAV")
print(f"Медианная абсолютная ошибка координаты ТДОА: {loc_m['tdoa_median_error_m']} м (MAE = {loc_m['tdoa_mae_m']} м)")
print("Калиброванная базовая LogReg v1 уже улучшает Brier Score относительно климатологической константы (BSS > 0).")
"""
        ),
    ]

    nb03 = [
        _md(
            """
# 03. Эксперименты с алгоритмами, подбор гиперпараметров Optuna, гипотезы H1–H4 и дизайн A/B-теста

Отбор модели и подбор гиперпараметров выполняются **строго на валидационном срезе `2024-01-01` (исходы 2024 г.)** без малейшего контакта со слепым тестом 2025 года. Все 4 алгоритма обёрнуты в кросс-валидационный калибратор вероятностей (`CalibratedClassifierCV`).
"""
        ),
        _code(
            """
from pathlib import Path
import sys
import json
import pandas as pd

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MODELS_DIR, PROCESSED_DIR

sel_df = pd.read_csv(PROCESSED_DIR / "predict_model_selection_val_2024.csv")
sel_df[["algorithm", "variant", "feature_set", "selected_as_winner", "precision_at_100", "recall_at_200", "roc_auc", "pr_auc", "brier_score", "brier_skill_score"]]
"""
        ),
        _code(
            """
# OOF-метрики нейросетевых акустических моделей (StratifiedGroupKFold, 4 фолда, N = 135..160)
reg = json.loads((MODELS_DIR / "model_registry.json").read_text(encoding="utf-8"))
ac_summary = pd.DataFrame([
    {"Контур": "QA Gatekeeper (IsoForest + RF)", **reg["models"]["qa_gatekeeper"]},
    {"Контур": "Locate 1D-CNN + BiLSTM (GroupNorm + FFT align)", **reg["models"]["acoustic_1d"]},
    {"Контур": "Locate 2D-CNN (STFT + Coherence Map)", **reg["models"]["acoustic_2d"]},
    {"Контур": "Locate Soft-Voting Ensemble", **reg["models"]["locate_ensemble"]},
])[["Контур", "oof_samples", "oof_accuracy", "oof_f1_macro"]]
ac_summary
"""
        ),
        _md(
            """
### Методология онлайн A/B-тестирования (Champion vs Challenger)
* **Единица рандомизации:** кластерная рандомизация по независимым тепловым магистралям (`segment_id`, 300 сегментов, разбиение `50% / 50%`), исключающая интерференцию соседних участков одной ветки.
* **Контроль (Champion):** `predict_v1_2023` (`LogReg calibrated`) с пакетным расписанием обходов.
* **Тест (Challenger):** зафиксированный победитель `predict_v2_2024_closed_loop` + оперативное обновление признаков через `Redis Online Feature Store` и `Kafka`.
* **Целевая бизнес-метрика:** доля подтверждённых критических дефектов/утонений по актам вскрытия в квоте `Top-100` плановых выездов (`Precision@100`) при уровне значимости $\\alpha = 0.05$ и мощности $1 - \\beta = 0.80$.
* **Защитные метрики (Guardrails):** латентность API `< 50 мс`, `Brier Skill Score > 0`, 100% приоритетный выезд по подтверждённым активным свищам (`Tier 1`).
"""
        ),
    ]

    nb04 = [
        _md(
            """
# 04. Финальная модель: слепой тест 2025, калибровка вероятностей, абляция синтетики и замкнутый цикл

Однократная оценка замороженных моделей на слепом срезе `2024-12-31` (исходы `2025-01-01 .. 2025-12-31`, `N = 6 000`), парный блочный бутстрэп значимости прироста ансамбля над линейной регрессией, проверка устойчивости без синтетических триггеров и траектория участка `GK-SYS-001417`.
"""
        ),
        _code(
            """
from pathlib import Path
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MODELS_DIR, PROCESSED_DIR
from src.etl_pipeline import get_db_engine

holdout_df = pd.read_csv(PROCESSED_DIR / "predict_final_holdout_2025.csv")
reg = json.loads((MODELS_DIR / "model_registry.json").read_text(encoding="utf-8"))
paired = reg["models"]["predict"]["predict_v2_best"]["paired_test_vs_logreg_2024"]
ablation_pred = reg["models"]["predict"]["predict_v2_best"]["ablation_without_inspection_flag"]
diag_ablation = reg["models"]["diagnose_reg"]

print("Парный блочный бутстрэп (v2 Ансамбль минус переобученная на тех же данных LogReg 2024):", paired)
print("Абляция Predict v2 БЕЗ флага факта инспекции (ROC-AUC / PR-AUC / Brier):",
      {k: ablation_pred[k] for k in ("roc_auc", "pr_auc", "brier_score", "brier_skill_score")})
print("Абляция Diagnose MAE (мм) — Наивная / Только изгибная акустика / Акустика + УЗТ:",
      {k: diag_ablation[k] for k in ("ablation_naive_nominal_mae_mm", "ablation_acoustic_only_mae_mm", "calibrated_with_ut_mae_mm")})
holdout_df[["model_name", "horizon", "precision_at_100", "recall_at_200", "lift_at_100", "roc_auc", "pr_auc", "brier_score", "brier_skill_score"]]
"""
        ),
        _code(
            """
# Кривая калибровки вероятностей на слепом тесте 2025 и траектория замкнутого цикла GK-SYS-001417
engine = get_db_engine()
df_2025 = pd.read_sql("SELECT * FROM feat_predict_dataset WHERE as_of_date = '2024-12-31'", engine)
v1_b = joblib.load(MODELS_DIR / "predict_v1_2023.joblib")
v2_b = joblib.load(MODELS_DIR / "predict_v2_2024_closed_loop.joblib")

y_true = df_2025["target_12m"].astype(int).to_numpy()
p_v1 = v1_b["model"].predict_proba(df_2025[v1_b["features"]].to_numpy(dtype=float))[:, 1]
p_v2 = v2_b["model"].predict_proba(df_2025[v2_b["features"]].to_numpy(dtype=float))[:, 1]

f_v1, m_v1 = calibration_curve(y_true, p_v1, n_bins=8, strategy="quantile")
f_v2, m_v2 = calibration_curve(y_true, p_v2, n_bins=8, strategy="quantile")

loop_rep = json.loads((PROCESSED_DIR / "closed_loop_demo_report.json").read_text(encoding="utf-8"))

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
axes[0].plot([0, 0.75], [0, 0.75], "--", color="#64748b", label="Идеальная калибровка")
axes[0].plot(m_v1, f_v1, "s-", color="#ea580c", label=f"v1 LogReg (Brier={reg['models']['predict']['final_holdout_2024_12_31_outcomes_2025']['predict_v1_2023']['brier_score']})")
axes[0].plot(m_v2, f_v2, "o-", color="#0284c7", label=f"v2 Ensemble (Brier={reg['models']['predict']['final_holdout_2024_12_31_outcomes_2025']['predict_v2_2024_closed_loop']['brier_score']})")
axes[0].axhline(y_true.mean(), linestyle=":", color="#94a3b8", label=f"Базовая частота ({y_true.mean():.3f})")
axes[0].set_title("Калибровка вероятностей на слепом тесте 2025")
axes[0].set_xlabel("Предсказанная вероятность отказа")
axes[0].set_ylabel("Фактическая доля отказов")
axes[0].legend(fontsize=8.5)
axes[0].grid(alpha=0.25)

stages = ["1. До выезда\\n(01.09)", "3. Активная течь\\n(Ранг #1!)", "4. После замены\\nпатрубка", "5. Модель v2\\n(2025)"]
r3 = [
    loop_rep["stage_1_baseline_2024_09_01"]["risk_score_3m"],
    loop_rep["stage_3_online_rescore_after_leak_2024_09_06"]["risk_score_3m"],
    loop_rep["stage_4_online_rescore_after_repair_2024_09_11"]["risk_score_3m"],
    loop_rep["stage_5_deferred_batch_retraining_2025_01_01"]["v2_2025_risk_3m"],
]
r12 = [
    loop_rep["stage_1_baseline_2024_09_01"]["risk_score_12m"],
    loop_rep["stage_3_online_rescore_after_leak_2024_09_06"]["risk_score_12m"],
    loop_rep["stage_4_online_rescore_after_repair_2024_09_11"]["risk_score_12m"],
    loop_rep["stage_5_deferred_batch_retraining_2025_01_01"]["v2_2025_risk_12m"],
]
ranks = [
    f"#{loop_rep['stage_1_baseline_2024_09_01']['rank_of_section']}",
    f"#{loop_rep['stage_3_online_rescore_after_leak_2024_09_06']['rank_of_section']} (АВАРИЯ)",
    f"#{loop_rep['stage_4_online_rescore_after_repair_2024_09_11']['rank_of_section']}",
    "Штатно",
]
x = np.arange(len(stages))
axes[1].bar(x - 0.17, r3, width=0.32, color="#f97316", label="Риск 3 мес.")
axes[1].bar(x + 0.17, r12, width=0.32, color="#0284c7", label="Риск 12 мес.")
for xi, rk, top_v in zip(x, ranks, np.maximum(r3, r12)):
    axes[1].text(xi, min(1.03, top_v + 0.04), rk, ha="center", fontsize=8.5, fontweight="bold")
axes[1].set_xticks(x)
axes[1].set_xticklabels(stages, fontsize=8.5)
axes[1].set_ylim(0, 1.14)
axes[1].set_title("Замкнутый цикл на участке GK-SYS-001417")
axes[1].set_ylabel("Калиброванная вероятность")
axes[1].legend(fontsize=8.5)
axes[1].grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.show()
"""
        ),
        _code(
            """
# Анализ ошибок финальной модели v2 на слепом тесте 2025 (False Negatives vs False Positives в квоте Top-200)
df_err = df_2025.copy()
df_err["prob_v2"] = p_v2
df_err = df_err.sort_values("prob_v2", ascending=False).reset_index(drop=True)
df_err["in_top_200"] = df_err.index < 200

fn_df = df_err[(~df_err["in_top_200"]) & (df_err["target_12m"] == 1)]
fp_df = df_err[(df_err["in_top_200"]) & (df_err["target_12m"] == 0)]
tp_df = df_err[(df_err["in_top_200"]) & (df_err["target_12m"] == 1)]

err_summary = pd.DataFrame({
    "Группа участков (Holdout 2025)": [
        f"True Positives в Top-200 (n={len(tp_df)})",
        f"False Positives в Top-200 (n={len(fp_df)})",
        f"False Negatives вне Top-200 (n={len(fn_df)})",
    ],
    "Средний возраст, лет": [tp_df["pipe_age_years"].mean(), fp_df["pipe_age_years"].mean(), fn_df["pipe_age_years"].mean()],
    "Доля с обследованием УЗТ": [tp_df["has_field_inspection"].mean(), fp_df["has_field_inspection"].mean(), fn_df["has_field_inspection"].mean()],
    "Средний запас стенки ГОСТ": [tp_df["residual_margin_ratio"].mean(), fp_df["residual_margin_ratio"].mean(), fn_df["residual_margin_ratio"].mean()],
    "Аварий за 36 мес.": [tp_df["events_prev_36m"].mean(), fp_df["events_prev_36m"].mean(), fn_df["events_prev_36m"].mean()],
}).round(3)
err_summary
"""
        ),
    ]

    return {
        "01_data_preparation.ipynb": nb01,
        "02_baseline_model.ipynb": nb02,
        "03_model_experiments.ipynb": nb03,
        "04_final_model.ipynb": nb04,
    }


def build_and_execute_all_notebooks() -> list[str]:
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    specs = create_notebook_specs()
    executed: list[str] = []
    for fname, cells in specs.items():
        nb = nbformat.v4.new_notebook(cells=cells)
        nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
        client = NotebookClient(nb, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(NOTEBOOKS_DIR)}})
        client.execute()
        out_path = NOTEBOOKS_DIR / fname
        nbformat.write(nb, out_path)
        executed.append(fname)
    return executed


if __name__ == "__main__":
    done = build_and_execute_all_notebooks()
    print("Executed notebooks:", done)
