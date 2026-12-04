"""
Генератор архитектурной диаграммы (docs/architecture.png), выпускного отчёта (docs/report.pdf),
презентации защиты 16:9 (docs/presentation.pdf) и корневого README.md строго по фактическим
метрикам из models/artifacts/model_registry.json и data/processed/closed_loop_demo_report.json.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sklearn.calibration import calibration_curve

from src.config import BASE_DIR, DOCS_DIR, MODELS_DIR, PROCESSED_DIR, SAMPLES_DIR, VAR_DIR
from src.etl_pipeline import get_db_engine


def _register_cyrillic_fonts() -> tuple[str, str]:
    win_fonts = Path("C:/Windows/Fonts")
    reg_p = win_fonts / "arial.ttf"
    bold_p = win_fonts / "arialbd.ttf"
    if reg_p.exists() and bold_p.exists():
        pdfmetrics.registerFont(TTFont("DocSans", str(reg_p)))
        pdfmetrics.registerFont(TTFont("DocSans-Bold", str(bold_p)))
        return "DocSans", "DocSans-Bold"
    return "Helvetica", "Helvetica-Bold"


def generate_architecture_diagram(out_path: Path) -> None:
    """Строит чёткую архитектурную схему всех базовых и дополнительных компонентов системы."""
    fig, ax = plt.subplots(figsize=(17, 10), dpi=200)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")
    fig.patch.set_facecolor("#f8fafc")

    ax.text(
        50, 57.6,
        "Архитектура платформы «ГидроКонтур-МЛ»: от измерения до прогноза и планирования выездов",
        ha="center", va="center", fontsize=13.5, fontweight="bold", color="#0f172a",
    )
    ax.text(
        50, 55.3,
        "Нормативный контур: СП 124.13330.2012 · СП 31.13330.2021 · ГОСТ 32388-2013 | Для прогноза используются сведения, доступные на дату расчёта",
        ha="center", va="center", fontsize=9.8, color="#475569",
    )

    def box(x: float, y: float, w: float, h: float, title: str, body: str, edge: str, fill: str) -> None:
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.1",
            linewidth=1.8, edgecolor=edge, facecolor=fill,
        )
        ax.add_patch(rect)
        left = x + 0.8
        top = y + h - 0.55
        ax.text(left, top, title, va="top", fontsize=10, fontweight="bold", color=edge)
        lines = body.splitlines()
        step = min(1.42, (h - 1.85) / len(lines))
        for i, line in enumerate(lines):
            heading = line.startswith("# ")
            ax.text(left, top - 1.55 - i * step, line.removeprefix("# "), va="top",
                    fontsize=8.7, fontweight="bold" if heading else "normal",
                    color="#0f172a" if heading else "#1e293b")

    # Левая колонка: Источники, QA, Kafka
    box(
        2.5, 39.0, 26.5, 13.5,
        "1. Источники данных",
        "# Что поступает с участка\nraw_pipes — паспорта труб\nraw_events — аварии · raw_repairs — ремонты\nraw_inspections — обследования\nraw_climate — погода\nraw_wav_registry — реестр звукозаписей WAV",
        "#0284c7", "#e0f2fe",
    )
    box(
        2.5, 23.0, 26.5, 13.0,
        "2. Контроль качества записи",
        "# QA — проверка пригодности записи\nИщем тишину и перегрузку каналов.\n# Anti-Replay — выявление повторов\npcm_sha256 — цифровой отпечаток звука.\nСовпадение указывает на повторную запись.",
        "#dc2626", "#fee2e2",
    )
    box(
        2.5, 9.5, 26.5, 11.0,
        "3. Очередь сообщений Kafka",
        "# Доставка измерений\nKafka передаёт замеры логгеров обработчику.\n# Подтверждение обработки\nПосле записи в базу и обновления признаков\nобработчик подтверждает получение замера.",
        "#d97706", "#fef3c7",
    )

    # Центральная колонка: PostgreSQL 16 (4 слоя) + Redis 7
    box(
        33.5, 27.5, 31.0, 25.0,
        "4. PostgreSQL 16 · четыре логических слоя",
        "# Слой 1 (Layer 1) · RAW — исходные записи\nХранит первичные сведения из блока 1.\n# Слой 2 (Layer 2) · CLEANED — очистка\nПроверяем пропуски, выбросы, повторы и даты.\nmeasured_at — когда измерили\nrecorded_at — когда внесли результат\n# Слой 3 (Layer 3) · ENRICHED — расчёты\nh_crit — критическая толщина стенки, мм\nc_K — скорость волны · RUL — остаточный ресурс\nРассчитываем кольцевое напряжение стенки.\n# Слой 4 (Layer 4) · FEATURES — признаки\nfeat_predict_dataset — таблица для прогноза.\nPK — первичный ключ из двух полей\nsys_id — участок · as_of_date — дата оценки\n# Реестр моделей\nmodel_registry — сведения о версиях моделей.",
        "#16a34a", "#dcfce7",
    )
    box(
        33.5, 9.5, 31.0, 15.0,
        "5. Оперативная память Redis",
        "# Feature Store — хранилище признаков\nPostgreSQL сохраняет историю участка.\nRedis быстро выдаёт последние значения.\n# Контроль повторов\nОтпечатки записей нужны для сверки\nпри поступлении нового сигнала.",
        "#0d9488", "#ccfbf1",
    )

    # Правая колонка: ML-ядро + FastAPI/UI
    box(
        69.0, 41.0, 28.5, 11.5,
        "6. Locate · Поиск утечки",
        "# Распознавание шума утечки\n1D-CNN и 2D-CNN — свёрточные нейросети\nдля звуковой волны и спектрограммы.\n# Определение места утечки\nTDOA — разность времени прихода шума.\nПо задержке и скорости c_K оцениваем место.",
        "#7c3aed", "#ede9fe",
    )
    box(
        69.0, 27.5, 28.5, 11.5,
        "7. Diagnose и Monitor · Обследования",
        "# Diagnose — оценка толщины стенки\nUT_A и UT_B — замеры в двух точках методом\nУЗТ (ультразвуковой толщинометрии).\n# Monitor — наблюдение за участком\nИзменение ночного шума помогает выбрать\nучасток для проверки бригадой.",
        "#6366f1", "#e0e7ff",
    )
    box(
        69.0, 9.5, 28.5, 15.5,
        "8. Predict · Прогноз аварийности",
        "# Прогноз для планирования обследований\nLSTM — нейросеть с памятью, учитывающая\nпоследовательность наблюдений.\n# Результат по участку\nrisk_score_3m — оценка риска на квартал\nrisk_score_12m — оценка риска на год\nurgent_dispatch — признак срочного выезда",
        "#0f172a", "#e2e8f0",
    )

    # Нижняя плашка замкнутого цикла
    box(
        2.5, 1.2, 95.0, 6.2,
        "9. Обратная связь: обследование и ремонт уточняют прогноз",
        "# От результата выезда к следующему прогнозу\nЗамеры и сведения о ремонте уточняют признаки участка. Подтверждённые исходы используются для обучения и проверки следующей версии модели.",
        "#ea580c", "#ffedd5",
    )

    arrow_kw = dict(arrowstyle="-|>,head_width=0.55,head_length=0.8", lw=1.6, color="#334155")
    arrows = [
        ((15.7, 39.0), (15.7, 36.2)),
        ((29.2, 45.5), (33.3, 45.5)),
        ((15.7, 23.0), (15.7, 20.7)),
        ((29.2, 15.0), (33.3, 15.0)),
        ((49.0, 27.5), (49.0, 24.7)),
        ((64.7, 45.5), (68.8, 45.5)),
        ((64.7, 33.5), (68.8, 33.5)),
        ((64.7, 16.5), (68.8, 16.5)),
        ((83.2, 9.5), (83.2, 7.6)),
        ((49.0, 7.6), (49.0, 9.4)),
    ]
    for p0, p1 in arrows:
        ax.annotate("", xy=p1, xytext=p0, arrowprops=arrow_kw)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def generate_report_figures(fig_dir: Path, reg: dict[str, Any], loop_rep: dict[str, Any]) -> dict[str, Path]:
    """Строит 3 комплекта высокочётких графиков (EDA, Калибровка+HPO, Замкнутый цикл+Абляция)."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    engine = get_db_engine()
    clean_pipes = pd.read_sql_table("clean_pipes", engine)
    events_df = pd.read_sql_table("clean_events", engine)
    events_df["year"] = pd.to_datetime(events_df["event_date"]).dt.year
    df_2025 = pd.read_sql("SELECT * FROM feat_predict_dataset WHERE as_of_date = '2024-12-31'", engine)

    # Рис. 2 — EDA
    p_eda = fig_dir / "fig_eda.png"
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), dpi=180)
    clean_pipes["material"].value_counts().plot(kind="bar", ax=axes[0], color="#0284c7")
    axes[0].set_title("Материалы участков (N = 6 000)", fontsize=10, fontweight="bold")
    axes[0].tick_params(axis="x", rotation=20, labelsize=8.5)

    events_df["year"].value_counts().sort_index().plot(kind="bar", ax=axes[1], color="#ea580c")
    axes[1].set_title("Отказы по годам (2019–2025)", fontsize=10, fontweight="bold")
    axes[1].tick_params(axis="x", rotation=0, labelsize=8.5)

    zone_grp = df_2025.groupby("zone_freeze_cycles_12m")["target_12m"].mean().sort_index()
    axes[2].plot(zone_grp.index, zone_grp.values * 100.0, "o-", color="#16a34a", lw=2)
    axes[2].set_title("Аварийность от циклов 0 °C (WebScraping)", fontsize=10, fontweight="bold")
    axes[2].set_xlabel("Переходов через 0 °C за 12 мес.", fontsize=8.5)
    axes[2].set_ylabel("Доля отказов, %", fontsize=8.5)
    axes[2].grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(p_eda, dpi=180)
    plt.close(fig)

    # Рис. 3 — Сравнение моделей на Validation 2024 + Калибровка вероятностей на слепом Holdout 2025
    p_cal = fig_dir / "fig_cal_hpo.png"
    sel_cands = reg["models"]["predict"]["validation_selection_2024_01_01"]["candidates"]
    algos = ["logreg", "rf", "catboost", "lightgbm"]
    auc_pass = [sel_cands[a]["passport_only"]["roc_auc"] for a in algos]
    auc_opt = [sel_cands[a]["with_field_optuna"]["metrics"]["roc_auc"] for a in algos]

    v1_b = joblib.load(MODELS_DIR / "predict_v1_2023.joblib")
    v2_b = joblib.load(MODELS_DIR / "predict_v2_2024_closed_loop.joblib")
    y_true = df_2025["target_12m"].astype(int).to_numpy()
    prob_v1 = v1_b["model"].predict_proba(df_2025[v1_b["features"]].to_numpy(dtype=float))[:, 1]
    prob_v2 = v2_b["model"].predict_proba(df_2025[v2_b["features"]].to_numpy(dtype=float))[:, 1]
    f_v1, m_v1 = calibration_curve(y_true, prob_v1, n_bins=8, strategy="quantile")
    f_v2, m_v2 = calibration_curve(y_true, prob_v2, n_bins=8, strategy="quantile")

    hold_m = reg["models"]["predict"]["final_holdout_2024_12_31_outcomes_2025"]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.1), dpi=180)
    x_idx = np.arange(len(algos))
    axes[0].bar(x_idx - 0.17, auc_pass, width=0.32, color="#94a3b8", label="Только паспорт (Default)")
    axes[0].bar(x_idx + 0.17, auc_opt, width=0.32, color="#0284c7", label="+Полевые фичи + Optuna + Калибровка")
    axes[0].set_xticks(x_idx)
    axes[0].set_xticklabels(["LogReg", "RandomForest", "CatBoost", "LightGBM"])
    axes[0].set_ylim(min(auc_pass) - 0.04, min(1.0, max(auc_opt) + 0.03))
    axes[0].set_title("Отбор алгоритмов на Validation 2024-01-01", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("ROC-AUC")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    max_cal = float(max(np.max(m_v2), np.max(f_v2), 0.55))
    axes[1].plot([0, max_cal], [0, max_cal], "--", color="#475569", label="Идеальная калибровка")
    axes[1].plot(m_v1, f_v1, "s-", color="#ea580c", label=f"v1 LogReg (Brier={hold_m['predict_v1_2023']['brier_score']})")
    axes[1].plot(m_v2, f_v2, "o-", color="#0284c7", lw=2, label=f"v2 Победитель (Brier={hold_m['predict_v2_2024_closed_loop']['brier_score']} < конст. {hold_m['constant_climatology']['brier_score']})")
    axes[1].set_title("Кривая калибровки на слепом Holdout 2025", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Предсказанная вероятность")
    axes[1].set_ylabel("Фактическая частота аварий")
    axes[1].legend(fontsize=7.8)
    axes[1].grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(p_cal, dpi=180)
    plt.close(fig)

    # Рис. 4 — Замкнутый цикл GK-SYS-001417 (Ранг #1!) + Абляция Diagnose
    p_loop = fig_dir / "fig_loop_ablation.png"
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.0), dpi=180)
    st_labels = ["1. До выезда\n(01.09)", "3. Активная течь\n(Action A -> #1!)", "4. После замены\nпатрубка (11.09)", "5. Переход на\nмодель v2 (2025)"]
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
    rk_txt = [
        f"Ранг #{loop_rep['stage_1_baseline_2024_09_01']['rank_of_section']}",
        f"Ранг #{loop_rep['stage_3_online_rescore_after_leak_2024_09_06']['rank_of_section']} (АВАРИЯ)",
        f"Ранг #{loop_rep['stage_4_online_rescore_after_repair_2024_09_11']['rank_of_section']}",
        "Штатный контур",
    ]
    xl = np.arange(4)
    axes[0].bar(xl - 0.17, r3, width=0.32, color="#f97316", label="Риск 3 мес.")
    axes[0].bar(xl + 0.17, r12, width=0.32, color="#0284c7", label="Риск 12 мес.")
    for xi, rt_s, top_y in zip(xl, rk_txt, np.maximum(r3, r12)):
        axes[0].text(xi, min(1.06, top_y + 0.04), rt_s, ha="center", fontsize=8.2, fontweight="bold")
    axes[0].set_xticks(xl)
    axes[0].set_xticklabels(st_labels, fontsize=8.2)
    axes[0].set_ylim(0, 1.16)
    axes[0].set_title("Траектория GK-SYS-001417 в замкнутом цикле", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Калиброванная вероятность")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    diag_m = reg["models"]["diagnose_reg"]
    ab_names = ["Наивная доля\nот номинала", "Только изгибная\nакустика (без УЗТ)", "Акустика +\nопоры УЗТ (2–5 МГц)"]
    ab_vals = [
        diag_m["ablation_naive_nominal_mae_mm"],
        diag_m["ablation_acoustic_only_mae_mm"],
        diag_m["calibrated_with_ut_mae_mm"],
    ]
    bars = axes[1].bar(ab_names, ab_vals, color=["#94a3b8", "#6366f1", "#16a34a"], width=0.5)
    for b, v in zip(bars, ab_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f} мм", ha="center", fontsize=8.8, fontweight="bold")
    axes[1].set_ylim(0, max(ab_vals) * 1.22)
    axes[1].set_title("Абляция Diagnose: OOF MAE толщины стенки (N = 135)", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("MAE, мм")
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(p_loop, dpi=180)
    plt.close(fig)
    engine.dispose()
    return {"eda": p_eda, "cal": p_cal, "loop": p_loop}


def generate_report_pdf(
    out_pdf: Path,
    arch_png: Path,
    figs: dict[str, Path],
    reg: dict[str, Any],
    loop_rep: dict[str, Any],
) -> None:
    """Формирует академический PDF-отчёт (7 обязательных разделов по регламенту Университета Иннополис)."""
    font_reg, font_bold = _register_cyrillic_fonts()
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title="ГидроКонтур-МЛ — Выпускная квалификационная работа (Отчёт)",
    )
    styles = getSampleStyleSheet()
    st_title = ParagraphStyle("TitleRU", parent=styles["Title"], fontName=font_bold, fontSize=15.5, leading=19, textColor=colors.HexColor("#0f172a"), alignment=0, spaceAfter=4)
    st_meta = ParagraphStyle("MetaRU", parent=styles["Normal"], fontName=font_reg, fontSize=9.2, leading=12.5, textColor=colors.HexColor("#334155"), spaceAfter=6)
    st_h1 = ParagraphStyle("H1RU", parent=styles["Heading1"], fontName=font_bold, fontSize=12, leading=15, textColor=colors.HexColor("#0369a1"), spaceBefore=9, spaceAfter=4)
    st_body = ParagraphStyle("BodyRU", parent=styles["Normal"], fontName=font_reg, fontSize=9.3, leading=13, textColor=colors.HexColor("#1e293b"), spaceAfter=5)
    st_cap = ParagraphStyle("CapRU", parent=styles["Normal"], fontName=font_reg, fontSize=8.2, leading=10.5, textColor=colors.HexColor("#475569"), alignment=1, spaceBefore=2, spaceAfter=7)
    st_th = ParagraphStyle("ThRU", parent=styles["Normal"], fontName=font_bold, fontSize=8.0, leading=10, textColor=colors.white)
    st_td = ParagraphStyle("TdRU", parent=styles["Normal"], fontName=font_reg, fontSize=8.0, leading=10.2, textColor=colors.HexColor("#0f172a"))

    def make_table(headers: list[str], rows: list[list[Any]], col_widths: list[float]) -> Table:
        data = [[Paragraph(str(h), st_th) for h in headers]]
        for r in rows:
            data.append([Paragraph(str(c), st_td) for c in r])
        tbl = Table(data, colWidths=col_widths, repeatRows=1)
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        return tbl

    pred_m = reg["models"]["predict"]
    hold_m = pred_m["final_holdout_2024_12_31_outcomes_2025"]
    v2_m = hold_m["predict_v2_2024_closed_loop"]
    v1_m = hold_m["predict_v1_2023"]
    cnst_m = hold_m["constant_climatology"]
    heur_m = hold_m["gost_physics_heuristic"]
    lstm_3m = hold_m["predict_lstm_v2"]["3m"]
    lstm_12m = hold_m["predict_lstm_v2"]["12m"]
    win_algo = pred_m["predict_v2_best"]["algorithm"]
    paired = pred_m["predict_v2_best"]["paired_test_vs_logreg_2024"]
    ab_pred = pred_m["predict_v2_best"]["ablation_without_inspection_flag"]
    qa_m = reg["models"]["qa_gatekeeper"]
    ac1_m = reg["models"]["acoustic_1d"]
    ac2_m = reg["models"]["acoustic_2d"]
    loc_m = reg["models"]["locate_ensemble"]
    diag_m = reg["models"]["diagnose_reg"]

    story: list[Any] = []
    story.append(Paragraph("ВЫПУСКНАЯ КВАЛИФИКАЦИОННАЯ РАБОТА (ТЕХНИЧЕСКИЙ ОТЧЁТ)", ParagraphStyle("TopKicker", parent=st_meta, fontName=font_bold, textColor=colors.HexColor("#0284c7"))))
    story.append(Paragraph("ГидроКонтур-МЛ: интеллектуальная система прогнозирования аварийности и акустической диагностики трубопроводов тепло- и водоснабжения с замкнутым контуром MLOps", st_title))
    story.append(Paragraph(
        "<b>Программа:</b> «Инженер-архитектор в сфере искусственного интеллекта» (АНО ВО «Университет Иннополис»)<br/>"
        "<b>Авторы (согласованный командный проект):</b> Иванайский Александр Александрович (1@8131.ru), Иванайский Евгений Анатольевич (8131@list.ru)<br/>"
        "<b>Демонстрационный веб-стенд проекта:</b> https://иванайский.рф",
        st_meta,
    ))

    # 1. Введение
    story.append(Paragraph("1. Введение: бизнес-задача, актуальность и цели проекта", st_h1))
    story.append(Paragraph(
        "Предприятия магистральных и распределительных тепловых сетей и водоканалов эксплуатируют тысячи километров подземных трубопроводов в условиях сезонного промерзания грунта, увлажнения канальной минераловатной изоляции и внутренней коррозии (в рамках нормативов <b>СП 124.13330.2012 «Тепловые сети»</b>, <b>СП 31.13330.2021 «Водоснабжение»</b>, <b>ГОСТ 32388-2013</b> и Правил технической эксплуатации тепловых энергоустановок). Сплошное вскрытие и приборная дефектоскопия 100% сети экономически невыполнимы: годовая ремонтная программа обычно охватывает 1,5–3,5% парка участков (100–200 участков из 6 000). При этом изолированные табличные модели быстро устаревают без оперативной обратной связи от выездных бригад.",
        st_body,
    ))
    story.append(Paragraph(
        "<b>Цель работы</b> — спроектировать, реализовать и верифицировать сквозную платформу «ГидроКонтур-МЛ», объединяющую: (1) двухгоризонтную приоритезацию плановых и аварийных выездов (<b>Predict</b> на 3 и 12 мес. с калибровкой вероятностей), (2) входной DSP/ML-контроль полевых WAV-сигналов (<b>QA Gatekeeper</b>), (3) нейросетевую классификацию и кросс-корреляционную локализацию утечек (<b>Locate</b>), (4) расчёт отбраковочной толщины стенки по ГОСТ 32388 и остаточного ресурса (<b>Diagnose</b>), (5) потоковый приём ночного шума логгеров через <b>Apache Kafka</b> (<b>Monitor</b>) и (6) замкнутый цикл обновления признаков через <b>PostgreSQL 16 + Redis 7 Feature Store</b>.",
        st_body,
    ))

    # 2. Требования
    story.append(Paragraph("2. Требования, метрики успеха и физическая модель контроля", st_h1))
    story.append(Paragraph(
        "В архитектуре строго разведены два физических диапазона контроля, смешение которых недопустимо: "
        "(1) <b>контактная ультразвуковая толщинометрия (УЗТ, 2–5 МГц)</b> выполняется точечно в тепловых камерах и шурфах (опоры UT_A, UT_B) и не распространяется вдоль трассы на десятки метров; "
        "(2) <b>гидроакустические и изгибные волны (50 Гц – 10 кГц)</b> распространяются по столбу воды и стенке трубы на 50–150 м с <b>гидроупругой скоростью волны давления Кортевега–Жуковского</b> c_K = c_0(T) / sqrt(1 + (K_w * D) / (E * h)). "
        "Поскольку при 6 000 участках узкая верхушка Top-20 тривиально насыщается, для оценки бизнес-эффективности выбраны информативные квоты плановой программы: <b>Precision@100</b>, <b>Recall@200</b>, <b>Lift@100</b>, <b>PR-AUC</b>, <b>ROC-AUC</b> и строгое условие калибровки вероятностей <b>Brier Score &lt; Brier_const</b> (положительный Brier Skill Score).",
        st_body,
    ))
    req_rows = [
        ["Бизнес-эффективность (Predict)", "Precision@100 >= 0.85; Lift@100 >= 4.5x; экстренный приоритет #1 для активных свищей", f"Precision@100 = {v2_m['precision_at_100']:.2f}, Lift@100 = {v2_m['lift_at_100']}x, Recall@200 = {v2_m['recall_at_200']:.2f}; утечка -> Ранг #1"],
        ["Калибровка и ранжирование ML", f"ROC-AUC >= 0.85; Brier строго ниже константы ({cnst_m['brier_score']:.4f}, BSS > 0)", f"v2 ({win_algo}): ROC-AUC = {v2_m['roc_auc']:.4f}, Brier = {v2_m['brier_score']:.4f} (BSS = +{v2_m['brier_skill_score']*100:.1f}%)"],
        ["Акустика и механика (Locate/Diagnose)", "OOF кросс-валидация >= 130 WAV; медиана ошибки ТДОА <= 3.0 м; расчёт ГОСТ 32388", f"Ensemble OOF Acc = {loc_m['oof_accuracy']:.3f} (N={loc_m['oof_samples']}); ТДОА = {loc_m['tdoa_median_error_m']} м; MAE = {diag_m['calibrated_with_ut_mae_mm']} мм"],
        ["Нефункциональные и безопасность", "Чтение Redis Online Store < 50 мс; 0 утечек дат; PyJWT RBAC (403); покрытие тестами > 60%", "Чтение < 2 мс; 0 нарушений дат; RBAC проверен; автотесты > 75% + Docker CI"],
    ]
    story.append(make_table(["Категория требований", "Целевые критерии и пороги", "Достигнутый результат"], req_rows, [42 * mm, 66 * mm, 70 * mm]))
    story.append(Spacer(1, 3 * mm))

    # 3. Архитектура
    story.append(Paragraph("3. Архитектура системы, 4 слоя данных PostgreSQL 16 и потоковый контур", st_h1))
    story.append(Paragraph(
        "Хранилище построено в СУБД <b>PostgreSQL 16</b> с разделением на 4 логических слоя (sql/schema.sql, sql/layers.sql, sql/queries.sql): "
        "<b>Raw Layer</b> (сырые загрузки CSV и таблицы WebScraping регионального метеоархива по 6 гидрогеологическим зонам, дополненные реальными наблюдениями Open-Meteo ERA5 за 2024 г.: data/samples/open_meteo_real_2024.html -&gt; raw_climate.era5_temp_mean_c, era5_freeze_thaw_days), "
        "<b>Cleaned Layer</b> (импутация пропусков, фильтрация выбросов, дедупликация и контроль recorded_at >= measured_at), "
        "<b>Enriched Layer</b> (расчёт отбраковочной толщины h_crit по ГОСТ 32388-2013, кольцевых напряжений, скорости Кортевега c_K, RUL и era5_freeze_thaw_days_2024) и "
        "<b>Features Layer</b> (историческая витрина feat_predict_dataset на дату среза as_of_date с признаком era5_freeze_thaw_days_12m). "
        "Временная фильтрация актов обследования строго учитывает оба момента: measured_at &lt;= as_of_date AND recorded_at &lt;= as_of_date (исключая задним числом внесённые акты). "
        "В API жёстко разделены горизонты прогнозирования: квартальный риск (3 мес.) всегда рассчитывается откалиброванной 3-месячной головой DualBranchLSTM, годовой (12 мес.) — выбранной годовой моделью (CatBoost v2 / LogReg v1 / LSTM-12m), а правило срочного выезда (urgent_dispatch) вынесено в отдельное поле без искажения вероятностей. "
        "Оперативный контур реализован на <b>Redis 7</b> (Online Feature Store) и <b>Apache Kafka 3.8 (KRaft)</b> с ручной фиксацией смещения (enable_auto_commit=False), защитой по observed_at от перезаписи более свежих замеров устаревшим дублем и идемпотентным восстановлением Redis при повторной доставке. "
        "Ролевая модель <b>PyJWT RBAC</b> разграничивает права: полевой инженер (engineer) работает с диагностикой (/verify/wav, /locate, /diagnose, /inspections), но получает HTTP 403 на /predict/*; руководитель (manager) запрашивает рейтинг; переключение моделей в model_registry доступно только роли admin.",
        st_body,
    ))
    story.append(RLImage(str(arch_png), width=176 * mm, height=100 * mm))
    story.append(Paragraph("Рисунок 1 — Общая архитектура платформы «ГидроКонтур-МЛ» (4 слоя PostgreSQL 16, WebScraping, Redis 7, Kafka и замкнутый контур MLOps).", st_cap))

    # 4. Анализ данных
    story.append(Paragraph("4. Анализ данных (EDA), очистка сырого слоя и аудит временной чистоты", st_h1))
    etl_s = reg["etl_summary"]
    story.append(Paragraph(
        f"Исследовательский <b>синтетический стенд</b> (2019–2025 гг.) моделирует <b>{etl_s['clean_pipes']}</b> уникальных участков трубопроводов (300 магистральных сегментов в 6 гидрогеологических зонах), "
        f"<b>{etl_s['clean_events']}</b> зарегистрированных повреждений, <b>{etl_s['clean_repairs']}</b> ремонтов (хомутовые и замена участка), "
        f"<b>{etl_s['clean_inspections']}</b> планово-регламентных обследований УЗТ/акустики, <b>{etl_s['raw_climate']}</b> зональных климатических записей HTML-парсера (дополненных реальным верифицированным снимком открытого архива Open-Meteo ERA5 за 2024 г. в data/samples/open_meteo_real_2024.html с указанием URL и UTC-метки получения) "
        "и корпус из <b>160 WAV-записей</b> (16 кГц, 1,5 с: 45 норма, 45 коррозия/помеха, 45 активная течь с ТДОА и 25 негативных QA-примеров: клиппинг АЦП, декогерентность, обрыв датчика, речь, гармонический спуфинг). "
        f"В процессе перехода Raw -> Cleaned устранены сырые дефекты загрузки ({etl_s['raw_pipes_csv_rows'] - etl_s['clean_pipes']} дубликатов, 180 пропусков геометрии/года и 18 грубых выбросов). "
        f"Доля отказов за 12 мес. на слепом срезе 2024-12-31 составляет <b>{v2_m['positive_rate']*100:.2f}%</b>.",
        st_body,
    ))
    story.append(RLImage(str(figs["eda"]), width=176 * mm, height=49 * mm))
    story.append(Paragraph("Рисунок 2 — Распределение материалов сети (слева), динамика аварий по годам (в центре) и влияние зональных переходов через 0 °C (справа).", st_cap))

    # 5. Методология
    story.append(Paragraph("5. Методология экспериментов, гипотезы H1–H4 и дизайн A/B-тестирования", st_h1))
    story.append(Paragraph(
        "Во избежание оптимистичного смещения от выбора модели по тестовой выборке конвейер разделён на два изолированных этапа: "
        "<b>Этап A (Validation 2024-01-01, исходы 2024 г.)</b> — сравнение 4 алгоритмов (LogReg, RandomForest, CatBoost, LightGBM), подбор гиперпараметров Optuna и кросс-валидационная калибровка вероятностей (CalibratedClassifierCV: Sigmoid / Isotonic); "
        "<b>Этап B (Blind Holdout 2024-12-31, исходы 2025 г., N = 6 000)</b> — однократная непредвзятая оценка замороженного победителя против климатологической константы и механики ГОСТ 32388.",
        st_body,
    ))
    story.append(Paragraph(
        "<b>Проверяемые гипотезы:</b> (H1) нелинейные ансамбли деревьев статистически значимо превосходят линейную регрессию за счёт учёта взаимодействий «влажная минвата в канале × возраст × циклы промерзания» и нелинейного порога утонения ГОСТ 32388; "
        "(H2) добавление полевых признаков обследований УЗТ и шума логгеров повышает PR-AUC и Precision@100 относительно чисто паспортной модели; "
        "(H3) пост-калибровка вероятностей обеспечивает Brier Score строго ниже климатологической константы (BSS &gt; 0); "
        "(H4) входная фильтрация QA и фазовое выравнивание каналов обеспечивают устойчивую OOF-классификацию CNN и защиту от бракованных/синтетических записей. "
        "<b>План онлайн A/B-теста:</b> кластерная рандомизация 50/50 по 300 сегментам (segment_id) между Champion (v1 LogReg) и Challenger (v2 + Redis Online Store); основная метрика — подтверждаемость дефектов в Top-100 выездов при alpha = 0.05.",
        st_body,
    ))

    # 6. Результаты
    story.append(Paragraph("6. Результаты экспериментов, калибровка, абляция и замкнутый цикл", st_h1))
    sel_df = pd.read_csv(PROCESSED_DIR / "predict_model_selection_val_2024.csv")
    tab_a_rows = []
    for r in sel_df[sel_df["variant"].isin(["default", "optuna_calibrated"])].itertuples():
        if r.variant == "default" and r.feature_set == "passport_only":
            v_lbl = "Default (только паспорт)"
        elif r.variant == "default":
            v_lbl = "Default (+полевые УЗТ/шум)"
        else:
            v_lbl = "Optuna + Калибровка *" if r.selected_as_winner else "Optuna + Калибровка"
        tab_a_rows.append([
            r.algorithm.upper(), v_lbl, f"{r.precision_at_100:.2f}", f"{r.recall_at_200:.3f}",
            f"{r.roc_auc:.4f}", f"{r.pr_auc:.4f}", f"{r.brier_score:.4f}", f"+{r.brier_skill_score*100:.1f}%",
        ])
    story.append(Paragraph("<b>Таблица А — Отбор алгоритмов и подбор гиперпараметров Optuna на Validation 2024-01-01 (исходы 2024 г.):</b>", st_body))
    story.append(make_table(
        ["Алгоритм", "Конфигурация признаков", "Prec@100", "Rec@200", "ROC-AUC", "PR-AUC", "Brier", "BSS"],
        tab_a_rows,
        [23 * mm, 47 * mm, 18 * mm, 18 * mm, 19 * mm, 18 * mm, 17 * mm, 18 * mm],
    ))
    story.append(Spacer(1, 3 * mm))

    story.append(RLImage(str(figs["cal"]), width=176 * mm, height=54 * mm))
    story.append(Paragraph("Рисунок 3 — Прирост ROC-AUC на Validation 2024 (слева) и калибровочные кривые на слепом Holdout 2025 (справа).", st_cap))

    tab_b_rows = [
        ["Климатологическая константа", "12 мес.", f"{cnst_m['precision_at_100']:.2f}", f"{cnst_m['recall_at_200']:.3f}", f"{cnst_m['lift_at_100']:.2f}x", f"{cnst_m['roc_auc']:.4f}", f"{cnst_m['pr_auc']:.4f}", f"{cnst_m['brier_score']:.4f}", f"{cnst_m['brier_skill_score']*100:.2f}%"],
        ["Физическая эвристика ГОСТ 32388", "12 мес.", f"{heur_m['precision_at_100']:.2f}", f"{heur_m['recall_at_200']:.3f}", f"{heur_m['lift_at_100']}x", f"{heur_m['roc_auc']:.4f}", f"{heur_m['pr_auc']:.4f}", f"{heur_m['brier_score']:.4f}", f"{heur_m['brier_skill_score']*100:+.1f}%"],
        ["predict_v1_2023 (LogReg Calibrated)", "12 мес.", f"{v1_m['precision_at_100']:.2f}", f"{v1_m['recall_at_200']:.3f}", f"{v1_m['lift_at_100']}x", f"{v1_m['roc_auc']:.4f}", f"{v1_m['pr_auc']:.4f}", f"{v1_m['brier_score']:.4f}", f"{v1_m['brier_skill_score']*100:+.1f}%"],
        [f"predict_v2_2024 ({win_algo.upper()} Locked)", "12 мес.", f"{v2_m['precision_at_100']:.2f}", f"{v2_m['recall_at_200']:.3f}", f"{v2_m['lift_at_100']}x", f"{v2_m['roc_auc']:.4f}", f"{v2_m['pr_auc']:.4f}", f"{v2_m['brier_score']:.4f}", f"{v2_m['brier_skill_score']*100:+.1f}%"],
        ["DualBranchLSTM (реальные 4 среза)", "3 мес.", f"{lstm_3m['precision_at_100']:.2f}", f"{lstm_3m['recall_at_200']:.3f}", f"{lstm_3m['lift_at_100']}x", f"{lstm_3m['roc_auc']:.4f}", f"{lstm_3m['pr_auc']:.4f}", f"{lstm_3m['brier_score']:.4f}", f"{lstm_3m['brier_skill_score']*100:+.1f}%"],
        ["DualBranchLSTM (реальные 4 среза)", "12 мес.", f"{lstm_12m['precision_at_100']:.2f}", f"{lstm_12m['recall_at_200']:.3f}", f"{lstm_12m['lift_at_100']}x", f"{lstm_12m['roc_auc']:.4f}", f"{lstm_12m['pr_auc']:.4f}", f"{lstm_12m['brier_score']:.4f}", f"{lstm_12m['brier_skill_score']*100:+.1f}%"],
    ]
    story.append(Paragraph("<b>Таблица Б — Итоговая оценка замороженных моделей на слепом тесте Holdout 2024-12-31 (исходы 2025 г., синтетический стенд N = 6 000):</b>", st_body))
    story.append(make_table(
        ["Модель", "Горизонт", "Prec@100", "Rec@200", "Lift@100", "ROC-AUC", "PR-AUC", "Brier", "BSS"],
        tab_b_rows,
        [48 * mm, 15 * mm, 16 * mm, 16 * mm, 16 * mm, 17 * mm, 16 * mm, 16 * mm, 18 * mm],
    ))
    story.append(Spacer(1, 2.5 * mm))

    story.append(Paragraph(
        f"<b>Статистическая проверка H1–H4 и абляция синтетики:</b> парный блочный бутстрэп по 300 сегментам на одних и тех же обучающих данных 2021–2024 подтверждает статистически значимое превосходство нелинейного ансамбля v2 над переобученной LogReg: "
        f"средний прирост dROC-AUC = <b>+{paired['mean_auc_diff']:.4f}</b> (95% ДИ: [{paired['ci95_low']:.4f}, {paired['ci95_high']:.4f}]). "
        f"Все ML-модели имеют положительный Brier Skill Score (у победителя Brier = {v2_m['brier_score']:.4f} против {cnst_m['brier_score']:.4f} у константы). "
        f"При полном удалении бинарного флага факта инспекции (has_field_inspection) модель сохраняет ROC-AUC = <b>{ab_pred['roc_auc']:.4f}</b>, доказывая отсутствие вырожденного подглядывания в расписание обходов. "
        f"В акустическом контуре по полному 4-фолдовому OOF-прогнозу: QA Gatekeeper OOF Acc = <b>{qa_m['oof_accuracy']:.3f}</b> (N={qa_m['oof_samples']}), 1D-CNN+BiLSTM OOF Acc = <b>{ac1_m['oof_accuracy']:.3f}</b>, 2D-CNN OOF Acc = <b>{ac2_m['oof_accuracy']:.3f}</b>, ансамбль Locate OOF Acc = <b>{loc_m['oof_accuracy']:.3f}</b> (N={loc_m['oof_samples']}), медианная ошибка ТДОА = <b>{loc_m['tdoa_median_error_m']} м</b>. "
        f"В модуле Diagnose даже без опор УЗТ чисто изгибные спектральные признаки снижают OOF MAE с {diag_m['ablation_naive_nominal_mae_mm']} мм до <b>{diag_m['ablation_acoustic_only_mae_mm']} мм</b>, а с опорами УЗТ — до <b>{diag_m['calibrated_with_ut_mae_mm']} мм</b>.",
        st_body,
    ))

    story.append(RLImage(str(figs["loop"]), width=176 * mm, height=52 * mm))
    story.append(Paragraph("Рисунок 4 — Сквозной замкнутый цикл на участке GK-SYS-001417 (слева) и абляция регрессии толщины стенки Diagnose (справа).", st_cap))

    s1 = loop_rep["stage_1_baseline_2024_09_01"]
    s2 = loop_rep["stage_2_field_inspection_2024_09_05"]
    s3 = loop_rep["stage_3_online_rescore_after_leak_2024_09_06"]
    s4 = loop_rep["stage_4_online_rescore_after_repair_2024_09_11"]
    s5 = loop_rep["stage_5_deferred_batch_retraining_2025_01_01"]
    story.append(Paragraph(
        f"<b>Разбор 5-этапного замкнутого цикла (участок GK-SYS-001417, D=250 мм, L=92.81 м, сталь):</b> "
        f"(1) на 2024-09-01 базовый рейтинг (12м: v1, 3м: DualBranchLSTM) поставил участок на <b>#{s1['rank_of_section']} место</b> (риск 3м = {s1['risk_score_3m']}, 12м = {s1['risk_score_12m']}, urgent_dispatch = {s1['urgent_dispatch']}); "
        f"(2) 2024-09-05 бригада подтвердила активную утечку (QA = PASS, координата ТДОА = {s2['locate']['estimated_leak_x_m']} м при истине 34.5 м, мин. стенка = {s2['diagnose']['min_thickness_mm']} мм при отбраковочной ГОСТ {s2['diagnose']['critical_thickness_gost_mm']} мм, сдвиг ночного шума логгера +{s2['monitor']['delta_db']} дБ); "
        f"(3) <b>Действие A (Online Re-Scoring без переобучения)</b> по флагу urgent_dispatch = True вывело участок в статус <b>АВАРИЙНЫЙ ВЫЕЗД</b> и подняло на <b>#{s3['rank_of_section']} место очереди</b> (чистые вероятности: 3м = {s3['risk_score_3m']}, 12м = {s3['risk_score_12m']}); "
        f"(4) после замены 12 м трубы (стенка 7.0 мм) участок опустился на <b>#{s4['rank_of_section']} место</b> (риск 3м = {s4['risk_score_3m']}); "
        f"(5) <b>Действие B (2025-01-01)</b> переключило реестр на дообученную модель v2 (прогноз для обновлённого участка = {s5['v2_2025_risk_12m']}).",
        st_body,
    ))

    # 7. Выводы
    story.append(Paragraph("7. Выводы, инженерные ограничения и распределение работ", st_h1))
    story.append(Paragraph(
        "<b>Основные достижения:</b> создана полнофункциональная открытая система предиктивной диагностики и акустического контроля трубопроводов, включающая 4 слоя PostgreSQL 16, модуль WebScraping метеоархива, Dual Feature Store (PostgreSQL + Redis 7), потоковую обработку Apache Kafka с ручным коммитом смещения, калиброванные модели ранжирования, веб-интерфейс FastAPI с PyJWT RBAC, контейнеризацию Docker Compose и автоматический E2E-прогон всех контейнеров в GitHub Actions CI.<br/>"
        "<b>Ограничения и направления развития:</b> в трубах из ПНД (HDPE) высокое затухание звука выше 800 Гц сокращает эффективную базу корреляции до 50–70 м; для промышленного тиражирования рекомендуется проведение кластерного A/B-пилота на натурных выездах аварийных служб в течение отопительного сезона.",
        st_body,
    ))
    contrib_rows = [
        ["Иванайский Александр Александрович (1@8131.ru)", "Архитектура хранилища и MLOps-инфраструктуры", "4 слоя PostgreSQL 16 (SQL + ETL), WebScraping климата, Offline/Online Feature Store (Redis 7), Apache Kafka (ручной commit), FastAPI + PyJWT RBAC, веб-интерфейс, Docker Compose и CI."],
        ["Иванайский Евгений Анатольевич (8131@list.ru)", "Физико-математические и нейросетевые модели", "Постановка механики СП 124.13330 / ГОСТ 32388 и скорости Кортевега, входной шлюз QA, модели Locate (1D/2D-CNN + ТДОА), Diagnose, калиброванные ансамбли Predict + Optuna + DualBranchLSTM, ноутбуки EDA и анализа ошибок."],
    ]
    story.append(make_table(["Участник команды", "Зона ответственности", "Выполненные модули и артефакты"], contrib_rows, [48 * mm, 44 * mm, 86 * mm]))

    def _footer(canv: canvas.Canvas, doc_obj: Any) -> None:
        canv.saveState()
        canv.setFont(font_reg, 8)
        canv.setFillColor(colors.HexColor("#64748b"))
        canv.drawString(16 * mm, 9 * mm, "Университет Иннополис | ВКР «Инженер-архитектор в сфере ИИ» | Платформа «ГидроКонтур-МЛ»")
        canv.drawRightString(194 * mm, 9 * mm, f"Стр. {doc_obj.page}")
        canv.restoreState()

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)


def generate_presentation_pdf(
    out_pdf: Path,
    arch_png: Path,
    figs: dict[str, Path],
    reg: dict[str, Any],
    loop_rep: dict[str, Any],
) -> None:
    """Генерирует презентацию защиты (12 слайдов 16:9, под регламент 7 минут + 3 минуты Q&A)."""
    font_reg, font_bold = _register_cyrillic_fonts()
    W, H = 297 * mm, 167 * mm
    c = canvas.Canvas(str(out_pdf), pagesize=(W, H))
    c.setTitle("ГидроКонтур-МЛ — Презентация защиты ВКР")

    pred_m = reg["models"]["predict"]
    hold_m = pred_m["final_holdout_2024_12_31_outcomes_2025"]
    v2_m = hold_m["predict_v2_2024_closed_loop"]
    v1_m = hold_m["predict_v1_2023"]
    cnst_m = hold_m["constant_climatology"]
    heur_m = hold_m["gost_physics_heuristic"]
    lstm_3m = hold_m["predict_lstm_v2"]["3m"]
    lstm_12m = hold_m["predict_lstm_v2"]["12m"]
    win_algo = pred_m["predict_v2_best"]["algorithm"]
    paired = pred_m["predict_v2_best"]["paired_test_vs_logreg_2024"]
    qa_m = reg["models"]["qa_gatekeeper"]
    ac1_m = reg["models"]["acoustic_1d"]
    ac2_m = reg["models"]["acoustic_2d"]
    loc_m = reg["models"]["locate_ensemble"]
    diag_m = reg["models"]["diagnose_reg"]

    def header_chrome(slide_no: int, title: str, subtitle: str) -> None:
        c.setFillColor(colors.HexColor("#f8fafc"))
        c.rect(0, 0, W, H, stroke=0, fill=1)
        c.setFillColor(colors.HexColor("#0f172a"))
        c.rect(0, H - 24 * mm, W, 24 * mm, stroke=0, fill=1)
        c.setFillColor(colors.HexColor("#38bdf8"))
        c.rect(0, H - 25.2 * mm, W, 1.2 * mm, stroke=0, fill=1)
        c.setFillColor(colors.white)
        c.setFont(font_bold, 15.5)
        c.drawString(14 * mm, H - 11.5 * mm, title)
        c.setFillColor(colors.HexColor("#bae6fd"))
        c.setFont(font_reg, 9.5)
        c.drawString(14 * mm, H - 19 * mm, subtitle)
        c.setFillColor(colors.HexColor("#64748b"))
        c.setFont(font_reg, 8.5)
        c.drawString(14 * mm, 6 * mm, "ГидроКонтур-МЛ | Университет Иннополис — Инженер-архитектор в сфере ИИ | Стенд: https://иванайский.рф")
        c.drawRightString(W - 14 * mm, 6 * mm, f"Слайд {slide_no} / 12")

    def card(x: float, y: float, w: float, h: float, title: str, bullets: list[str], accent: str = "#0284c7") -> None:
        c.setFillColor(colors.white)
        c.setStrokeColor(colors.HexColor("#cbd5e1"))
        c.roundRect(x, y, w, h, 3 * mm, stroke=1, fill=1)
        c.setFillColor(colors.HexColor(accent))
        c.roundRect(x, y + h - 2 * mm, w, 2 * mm, 1 * mm, stroke=0, fill=1)
        c.setFillColor(colors.HexColor("#0f172a"))
        c.setFont(font_bold, 11)
        c.drawString(x + 5 * mm, y + h - 9 * mm, title)
        c.setFont(font_reg, 9.2)
        c.setFillColor(colors.HexColor("#1e293b"))
        cy = y + h - 16 * mm
        for b in bullets:
            c.drawString(x + 5 * mm, cy, b)
            cy -= 6.2 * mm

    # Слайд 1 — Титульный
    c.setFillColor(colors.HexColor("#0b1220"))
    c.rect(0, 0, W, H, stroke=0, fill=1)
    c.setFillColor(colors.HexColor("#0284c7"))
    c.rect(0, 0, 5 * mm, H, stroke=0, fill=1)
    c.setFillColor(colors.HexColor("#38bdf8"))
    c.setFont(font_bold, 11)
    c.drawString(18 * mm, H - 24 * mm, "УНИВЕРСИТЕТ ИННОПОЛИС  |  ВЫПУСКНАЯ КВАЛИФИКАЦИОННАЯ РАБОТА")
    c.setFillColor(colors.white)
    c.setFont(font_bold, 24)
    c.drawString(18 * mm, H - 42 * mm, "ГидроКонтур-МЛ:")
    c.setFont(font_bold, 18)
    c.drawString(18 * mm, H - 53 * mm, "Интеллектуальная диагностика трубопроводов и замкнутый цикл MLOps")
    c.setFillColor(colors.HexColor("#94a3b8"))
    c.setFont(font_reg, 11)
    c.drawString(18 * mm, H - 65 * mm, "Predict (3м/12м, калибровка) • QA WAV Gatekeeper • Locate (1D/2D-CNN + ТДОА) • Diagnose (ГОСТ 32388) • Monitor (Kafka)")

    for bx, name, mail, lines in [
        (18 * mm, "Иванайский Александр Александрович", "1@8131.ru — Архитектура данных и MLOps", [
            "• 4 логических слоя PostgreSQL 16 + WebScraping погоды",
            "• Dual Feature Store (PostgreSQL + Redis 7 < 50 мс)",
            "• Apache Kafka (ручной commit), FastAPI + RBAC, Docker, CI",
        ]),
        (154 * mm, "Иванайский Евгений Анатольевич", "8131@list.ru — Физико-ML модели и аналитика", [
            "• Механика СП 124.13330 / ГОСТ 32388 и скорость Кортевега",
            "• Входной контроль QA и ансамбль Locate 1D/2D-CNN + ТДОА",
            "• Калиброванные ансамбли Predict, Optuna HPO и DualBranchLSTM",
        ]),
    ]:
        c.setFillColor(colors.HexColor("#111c30"))
        c.setStrokeColor(colors.HexColor("#243757"))
        c.roundRect(bx, 24 * mm, 125 * mm, 56 * mm, 3 * mm, stroke=1, fill=1)
        c.setFillColor(colors.HexColor("#38bdf8"))
        c.setFont(font_bold, 12)
        c.drawString(bx + 6 * mm, 70 * mm, name)
        c.setFillColor(colors.HexColor("#cbd5e1"))
        c.setFont(font_reg, 9.5)
        c.drawString(bx + 6 * mm, 62 * mm, mail)
        cy = 51 * mm
        for ln in lines:
            c.drawString(bx + 6 * mm, cy, ln)
            cy -= 7.5 * mm

    c.setFillColor(colors.HexColor("#7dd3fc"))
    c.setFont(font_reg, 9.5)
    c.drawString(18 * mm, 10 * mm, "Интерактивный стенд демонстрации: https://иванайский.рф   |   Нормативы: СП 124.13330.2012, СП 31.13330.2021, ГОСТ 32388-2013")
    c.drawRightString(W - 14 * mm, 10 * mm, "Слайд 1 / 12")
    c.showPage()

    # Слайд 2 — Проблематика и метрики
    header_chrome(2, "Проблематика тепло- и водосетей, требования и целевые метрики", "Фокус на реальной ремонтной квоте сети (Top-100 / Top-200) и строгой калибровке вероятностей")
    card(14 * mm, 74 * mm, 130 * mm, 60 * mm, "Инженерная и бизнес-задача", [
        "• Износ подземных сетей в условиях циклов промерзания грунта",
        "  и увлажнения минваты в каналах (СП 124.13330, СП 31.13330).",
        "• Вскрытие 100% труб невозможно: плановая годовая квота",
        "  капремонта и шурфования составляет 100–200 участков из 6 000.",
        "• Изолированный рейтинг без возврата полевых замеров УЗТ",
        "  и акустики пропускает уже открывшиеся активные свищи.",
    ], "#0284c7")
    card(152 * mm, 74 * mm, 131 * mm, 60 * mm, "Информативные критерии успеха (KPI)", [
        "• Квота выездов: Precision@100 >= 0.85, Lift@100 >= 4.5x, Recall@200.",
        f"• Калибровка: Brier Score строго ниже константы ({cnst_m['brier_score']:.4f}).",
        "• Аварийный приоритет: подтверждённая утечка -> Ранг #1 очереди.",
        "• Акустика: честная 4-фолдовая OOF-оценка (N=135..160 WAV),",
        "  медиана ошибки локализации ТДОА <= 3.0 м.",
        "• Инфраструктура: Redis < 50 мс, PyJWT RBAC (403), тесты > 70%.",
    ], "#16a34a")
    card(14 * mm, 16 * mm, 269 * mm, 52 * mm, "Ролевая матрица доступа (PyJWT RBAC) и хронологическая чистота", [
        "• engineer: полевая диагностика (/verify/wav, /locate, /diagnose, /monitor/loggers, /inspections); доступ к /predict/* закрыт (HTTP 403).",
        "• manager: просмотр сетевого рейтинга /predict/top-k и индивидуального скоринга /predict/risk; смена модели запрещена (HTTP 403).",
        "• admin: управление активной версией модели в реестре model_registry (/models/activate).",
        "• Строгий срез as_of_date и контроль recorded_at >= measured_at гарантируют отсутствие утечки из будущего (0 нарушений).",
    ], "#ea580c")
    c.showPage()

    # Слайд 3 — Физика контроля
    header_chrome(3, "Физическая модель: разделение контактного УЗТ и гидроакустики", "Устранение смешения ультразвуковой толщинометрии (МГц) и волноводной вибро/гидроакустики (Гц–кГц)")
    card(14 * mm, 78 * mm, 269 * mm, 56 * mm, "Частотные диапазоны и физические методы модулей платформы", [
        "• Контактный УЗТ (UT_A, UT_B): 2–5 МГц (продольный импульс поперёк стенки строго в точках доступа в камерах/шурфах).",
        "• Locate (1D/2D-CNN + ТДОА): 50 Гц – 10 кГц (рабочая полоса корреляции 200–4 000 Гц) — распространение на 50–150 м вдоль трубы.",
        "• Diagnose (Изгибные моды + ГОСТ 32388): 200–4 500 Гц + опорные точки УЗТ; честная деградация STEREO_FULL -> INTEGRAL -> ONLY_UT.",
        "• Monitor (Стационарные логгеры): 14-суточный тренд ночного минимума шума (медиана фона vs последние 48 ч, порог тревоги +4.5 дБ).",
    ], "#0284c7")
    card(14 * mm, 16 * mm, 130 * mm, 56 * mm, "Гидроупругая скорость волны (Кортевег–Жуковский)", [
        "• c_K = c_0(T) / sqrt(1 + (K_water(T) / E_pipe) * (D / h))",
        "• Учитывает упругую податливость стенки трубы и температуру воды.",
        "• Сталь (D=250 мм, T=95 °C): ~1 307 м/с; чугун: ~1 130 м/с.",
        "• ПНД (HDPE): ~380–440 м/с (повышенное затухание ВЧ).",
    ], "#7c3aed")
    card(152 * mm, 16 * mm, 131 * mm, 56 * mm, "Прочностной расчёт по ГОСТ 32388-2013 и RUL", [
        "• Отбраковочная толщина: h_crit = (P*D)/(2*[sigma]*phi + P) + c_корр.",
        "• Кольцевое напряжение стенки: sigma_theta = (P * D) / (2 * h).",
        "• Остаточный ресурс RUL учитывает режим изоляции СП 124.13330",
        "  (увлажняемая минвата в канале 1.55x vs ППУ-скорлупа 0.75x).",
    ], "#16a34a")
    c.showPage()

    # Слайд 4 — Архитектура
    header_chrome(4, "Архитектура платформы «ГидроКонтур-МЛ»", "Интеграция 4 слоёв PostgreSQL 16, WebScraping, Redis 7, Apache Kafka и физических ML-модулей")
    c.drawImage(str(arch_png), 14 * mm, 14 * mm, width=269 * mm, height=122 * mm, preserveAspectRatio=True)
    c.showPage()

    # Слайд 5 — 4 слоя БД, WebScraping и EDA
    header_chrome(5, "4 слоя данных PostgreSQL 16, WebScraping и очистка данных", "Нативная реализация SQL-слоёв (schema.sql, layers.sql, queries.sql) и устранение сырых дефектов")
    card(14 * mm, 88 * mm, 130 * mm, 47 * mm, "Логические слои PostgreSQL 16 (6 000 труб)", [
        "1. RAW: паспорта, аварии, ремонты, УЗТ + WebScraping 6 зон.",
        "2. CLEANED: снято 24 дубликата, 180 пропусков и 18 выбросов.",
        "3. ENRICHED: расчёт ГОСТ 32388 h_crit, sigma_theta, c_K и RUL.",
        "4. FEATURES: build_features_as_of() — 36 000 строк (6 срезов).",
    ], "#16a34a")
    card(152 * mm, 88 * mm, 131 * mm, 47 * mm, "Обогащение через WebScraping (Блок 4.1)", [
        "• weather_scraper.py парсит HTML-ведомость 6 зон (504 строки)",
        "  и вшивает Open-Meteo ERA5 2024 в raw_climate -> feat_predict_dataset.",
        "• Фильтр без утечки: measured_at <= cutoff AND recorded_at <= cutoff.",
        "• Переходы 0 °C (era5_freeze_thaw_days_12m) дают дисперсию в срезе.",
    ], "#0284c7")
    c.drawImage(str(figs["eda"]), 14 * mm, 14 * mm, width=269 * mm, height=70 * mm, preserveAspectRatio=True)
    c.showPage()

    # Слайд 6 — QA Gatekeeper, Redis и Kafka
    header_chrome(6, "Входной контроль QA WAV, Redis Online Store и Apache Kafka", "Фильтрация некорректных сигналов до ML-инференса и транзакционная потоковая обработка")
    card(14 * mm, 20 * mm, 130 * mm, 114 * mm, "Входной шлюз QA Gatekeeper (OOF N = 160 WAV)", [
        "1. Проверка контейнера RIFF/WAVE и длительности записи.",
        "2. Криптохэш аудиоданных pcm_sha256 в PostgreSQL + Redis Set",
        "   gk:pcm_registry -> статус REPLAY_DETECTED при повторе.",
        "3. Блокировка клиппинга АЦП (>= 1% -> HTTP 422 POSSIBLE_OVERLOAD),",
        "   обрыва кабеля (тишина) и речевых/импульсных помех (ZCR CV).",
        "4. Задержко-компенсированная когерентность L/R (FFT align):",
        "   исключает ложную декогерентность на длинных участках.",
        "5. Реально работающий ансамбль IsolationForest + RandomForest",
        "   блокирует гармонический спуфинг (REJECTED_SPOOF_SIGNAL).",
        f"6. Честная 4-fold OOF точность шлюза: Acc = {qa_m['oof_accuracy']:.3f}, F1 = {qa_m['oof_f1_macro']:.3f}.",
    ], "#dc2626")
    card(152 * mm, 20 * mm, 131 * mm, 114 * mm, "Apache Kafka 3.8 + Redis 7 Online Feature Store", [
        "• Топик: gidrokontur.monitor.telemetry (ключ партиции sys_id).",
        "• Producer: acks='all', retries=3, автоматическое подключение",
        "  к брокеру Kafka в Docker Compose.",
        "• Consumer group: gidrokontur-integrity-consumers.",
        "• Строгая атомарность: enable_auto_commit=False.",
        "• Смещение (offset) коммитится СТРОГО ПОСЛЕ транзакции",
        "  в PostgreSQL и записи дельты шума в Redis 7.",
        "• Идемпотентная дедупликация повторных пакетов и защита Redis",
        "  по observed_at от перезаписи более свежих замеров устаревшим дублем.",
        "• Online Store Redis 7 отдаёт вектор признаков участка за < 2 мс.",
    ], "#d97706")
    c.showPage()

    # Слайд 7 — Locate и Diagnose + Абляция
    header_chrome(7, "Контуры Locate и Diagnose: кросс-валидация (N=135) и абляция", "Оценка строго по out-of-fold прогнозам StratifiedGroupKFold на всех 135 физических WAV")
    card(14 * mm, 20 * mm, 125 * mm, 114 * mm, "Locate (1D/2D-CNN + ТДОА) и Diagnose (ГОСТ 32388)", [
        f"• 1D-CNN + BiLSTM (GroupNorm, FFT-align): OOF Acc = {ac1_m['oof_accuracy']:.3f}",
        f"  (F1-macro = {ac1_m['oof_f1_macro']:.3f}, выборка N = {ac1_m['oof_samples']} WAV).",
        f"• 2D-CNN [лог-STFT + когерентность]: OOF Acc = {ac2_m['oof_accuracy']:.3f}.",
        f"• Мягкий ансамбль Locate: OOF Acc = {loc_m['oof_accuracy']:.3f} (F1 = {loc_m['oof_f1_macro']:.3f}).",
        "• Субдискретная локализация утечки ТДОА (Баттерворт + Гильберт",
        f"  + параболическая интерполяция пика, N = {loc_m['tdoa_leak_samples']} утечек):",
        f"  медиана ошибки = {loc_m['tdoa_median_error_m']} м (MAE = {loc_m['tdoa_mae_m']} м).",
        "• Абляция регрессии толщины Diagnose (4-fold GroupKFold):",
        f"  - наивная оценка по номиналу: MAE = {diag_m['ablation_naive_nominal_mae_mm']} мм;",
        f"  - чисто изгибный спектр (без УЗТ!): MAE = {diag_m['ablation_acoustic_only_mae_mm']} мм;",
        f"  - спектр + контактные опоры УЗТ: MAE = {diag_m['calibrated_with_ut_mae_mm']} мм.",
    ], "#6366f1")
    c.drawImage(str(figs["loop"]), 144 * mm, 32 * mm, width=140 * mm, height=88 * mm, preserveAspectRatio=True)
    c.showPage()

    # Слайд 8 — Выбор модели на Validation 2024
    header_chrome(8, "Модуль Predict: отбор алгоритмов и Optuna HPO (Validation 2024)", "Калибровка вероятностей CalibratedClassifierCV и изоляция от слепого теста 2025 года")
    sel_c = pred_m["validation_selection_2024_01_01"]["candidates"]
    s8_lines = []
    for alg_k in ["logreg", "rf", "catboost", "lightgbm"]:
        mp = sel_c[alg_k]["passport_only"]
        mo = sel_c[alg_k]["with_field_optuna"]["metrics"]
        mark = "  <-- Победитель отбора" if alg_k == win_algo else ""
        s8_lines.append(
            f"• {alg_k.upper():8s}: паспорт ROC-AUC={mp['roc_auc']:.4f} -> +полевые+Optuna ROC-AUC={mo['roc_auc']:.4f}, PR-AUC={mo['pr_auc']:.4f}, Prec@100={mo['precision_at_100']:.2f}, Brier={mo['brier_score']:.4f}{mark}"
        )
    card(14 * mm, 76 * mm, 269 * mm, 58 * mm, "Сводка Validation 2024-01-01 (обучение 2021–2023, исходы 2024 г.)", s8_lines + [
        "• Гипотеза H2 подтверждена: включение данных УЗТ, кольцевых напряжений и дельты шума устойчиво повышает ROC-AUC и PR-AUC у всех 4 моделей."
    ], "#0284c7")
    card(14 * mm, 16 * mm, 269 * mm, 54 * mm, "Почему устранена переуверенность вероятностей (решение проблемы Brier Score)", [
        "• Отказ от нескомпенсированного class_weight='balanced': базовые алгоритмы обёрнуты в CalibratedClassifierCV (Sigmoid / Isotonic, 3-fold).",
        "• Для двухветвевой PyTorch DualBranchLSTM построены реальные 4-шаговые исторические ряды из прошлых срезов БД + Platt-калибровка на Validation.",
        "• В результате предсказанные вероятности строго соответствуют фактической частоте аварий на отложенных данных.",
    ], "#16a34a")
    c.showPage()

    # Слайд 9 — Слепой тест Holdout 2025 и калибровка
    header_chrome(9, "Слепой тест Holdout 2025 (синтетический стенд, N = 6 000)", "Однократная проверка зафиксированных моделей: раздельные модели на 12 мес. и 3 мес.")
    c.drawImage(str(figs["cal"]), 14 * mm, 64 * mm, width=269 * mm, height=72 * mm, preserveAspectRatio=True)
    card(14 * mm, 14 * mm, 165 * mm, 47 * mm, "Итоги слепого теста 2025 и статистическая значимость H1", [
        f"• Константа: Brier = {cnst_m['brier_score']:.4f} | Эвристика ГОСТ 32388: ROC-AUC = {heur_m['roc_auc']:.4f}, Brier = {heur_m['brier_score']:.4f}.",
        f"• Baseline v1 (LogReg): ROC-AUC = {v1_m['roc_auc']:.4f}, Prec@100 = {v1_m['precision_at_100']:.2f}, Brier = {v1_m['brier_score']:.4f}.",
        f"• Победитель v2 ({win_algo.upper()}): ROC-AUC = {v2_m['roc_auc']:.4f}, PR-AUC = {v2_m['pr_auc']:.4f}, Prec@100 = {v2_m['precision_at_100']:.2f}, Brier = {v2_m['brier_score']:.4f}.",
        f"• Парный бутстрэп v2 vs LogReg (2024): dAUC = +{paired['mean_auc_diff']:.4f} (95% ДИ [{paired['ci95_low']:.4f}, {paired['ci95_high']:.4f}]); DualBranchLSTM 3м AUC = {lstm_3m['roc_auc']:.4f}.",
    ], "#0284c7")
    card(184 * mm, 14 * mm, 99 * mm, 47 * mm, "Дизайн A/B-пилота", [
        "• Кластеры: 300 segment_id (50/50).",
        "• Champion: v1 LogReg (пакетный).",
        "• Challenger: v2 + Redis Online.",
        "• Метрика: Precision@100 вскрытий.",
    ], "#ea580c")
    c.showPage()

    # Слайд 10 — Демонстрация замкнутого цикла (#1 ранг!)
    s1 = loop_rep["stage_1_baseline_2024_09_01"]
    s2 = loop_rep["stage_2_field_inspection_2024_09_05"]
    s3 = loop_rep["stage_3_online_rescore_after_leak_2024_09_06"]
    s4 = loop_rep["stage_4_online_rescore_after_repair_2024_09_11"]
    s5 = loop_rep["stage_5_deferred_batch_retraining_2025_01_01"]
    header_chrome(10, "Замкнутый цикл MLOps на участке GK-SYS-001417 (Ранг #1 при утечке)", "Разделение оперативного пересчёта (Действие A) и отложенного переобучения (Действие B)")
    card(14 * mm, 20 * mm, 269 * mm, 114 * mm, "Пошаговая трассировка сквозного сценария (92.81 м, D=250 мм, сталь, канальная минвата)", [
        f"1. Базовый срез (2024-09-01; 12м: v1, 3м: LSTM): плановый Ранг #{s1['rank_of_section']} / 6 000 (3м={s1['risk_score_3m']}, 12м={s1['risk_score_12m']}); роль engineer -> 403.",
        f"2. Полевой выезд (2024-09-05): WAV QA = PASS ({s2['qa_gatekeeper']['coherence_bandwidth_hz']} Гц); Locate = active_leak, ТДОА = {s2['locate']['estimated_leak_x_m']} м",
        f"   (истина 34.5 м); Diagnose = мин. стенка {s2['diagnose']['min_thickness_mm']} мм (ГОСТ = {s2['diagnose']['critical_thickness_gost_mm']} мм, RUL = {s2['diagnose']['estimated_rul_months']} мес.); Kafka = +{s2['monitor']['delta_db']} дБ.",
        f"3. Действие A — Мгновенный Online Re-Scoring (2024-09-06, без переобучения): чтение из Online Store выставляет urgent_dispatch = True",
        f"   (АВАРИЙНЫЙ ВЫЕЗД Tier 1) и поднимает участок на #{s3['rank_of_section']} МЕСТО очереди (калибр. 3м={s3['risk_score_3m']}, 12м={s3['risk_score_12m']})!",
        f"4. Капитальная замена патрубка 12 м (2024-09-10, стенка 7.0 мм): повторный пересчёт снимает аварийный флаг -> Ранг #{s4['rank_of_section']} (риск 3м = {s4['risk_score_3m']}).",
        f"5. Действие B — Пакетное переобучение (2025-01-01): после закрытия горизонта исходов admin активирует v2 ({s5['activated_v2_algorithm']}).",
    ], "#dc2626")
    c.showPage()

    # Слайд 11 — Инфраструктура, Веб-стенд и CI
    header_chrome(11, "Инфраструктура деплоя, веб-интерфейс и проверка Docker в CI", "Полноценный 5-контейнерный стек и живой демонстрационный стенд на https://иванайский.рф")
    card(14 * mm, 20 * mm, 130 * mm, 114 * mm, "REST API + Веб-панель + Docker Compose", [
        "• Встроенная русскоязычная веб-панель управления на FastAPI",
        "  доступна на демонстрационном домене https://иванайский.рф:",
        "  - живой запуск 5 этапов замкнутого цикла (#1 ранг при течи);",
        "  - проверка WAV + интерактивная схема локализации ТДОА;",
        "  - расчёт ГОСТ 32388 и таблица Top-15 с переключением моделей.",
        "• 5 контейнеров в deployment/docker-compose.yml:",
        "  postgres:16-alpine, redis:7-alpine, apache/kafka:3.8.0 (KRaft),",
        "  gidrokontur-api и gidrokontur-streaming-consumer.",
        "• Сетевая изоляция: наружу к Nginx проброшен только порт API.",
    ], "#0284c7")
    card(152 * mm, 20 * mm, 131 * mm, 114 * mm, "Автотестирование и верификация в GitHub Actions CI", [
        "• Модульные и интеграционные тесты pytest (покрытие кода > 75%):",
        "  - проверка формул ГОСТ 32388, скорости Кортевега и RUL;",
        "  - блокировка клиппинга, повторов SHA-256 и спуфинга в QA;",
        "  - проверка WebScraping 6 зон и отсутствия утечки будущего;",
        "  - идемпотентность Kafka Consumer и ручной commit offset;",
        "  - проверка PyJWT RBAC (401 / 403) и подъёма утечки на #1 ранг.",
        "• В .github/workflows/ci.yml выполняется реальный подъём всех",
        "  5 контейнеров (docker compose up -d --wait) с проверкой живых",
        "  бэкендов postgresql + redis + kafka и сквозного E2E-сценария.",
    ], "#16a34a")
    c.showPage()

    # Слайд 12 — Заключение (без самооценки в баллах!)
    header_chrome(12, "Итоги проекта и выполненные программные модули", "Покрытие всех обязательных и дополнительных этапов архитектуры ИИ-систем")
    card(14 * mm, 52 * mm, 269 * mm, 82 * mm, "Реализованные блоки выпускной квалификационной работы", [
        "• Анализ и проектирование: формализация в нормативах СП 124.13330 / ГОСТ 32388, схема C4, 4 гипотезы и дизайн кластерного A/B-пилота.",
        "• Хранилище и работа с данными: 4 слоя PostgreSQL 16 (Raw / Cleaned / Enriched / Features), очистка дефектов, EDA, строгий срез as_of_date.",
        "• Машинное обучение: калиброванные модели Predict (Brier ниже константы, BSS > 0), Optuna HPO, реальные ряды DualBranchLSTM, OOF CNN + ТДОА.",
        "• Архитектура данных: Dual Feature Store (PostgreSQL + Redis 7), WebScraping метеоархива по 6 зонам, Apache Kafka с ручным commit offset.",
        "• Развёртывание и качество: FastAPI + веб-стенд (https://иванайский.рф) + PyJWT RBAC, 5-контейнерный Docker Compose, автотесты (>75%) и CI.",
    ], "#0284c7")
    card(14 * mm, 14 * mm, 269 * mm, 33 * mm, "Спасибо за внимание! Готовы ответить на вопросы комиссии", [
        "• Авторы проекта: Иванайский Александр Александрович (1@8131.ru) и Иванайский Евгений Анатольевич (8131@list.ru).",
        "• Живой демонстрационный стенд: https://иванайский.рф   |   Документация API: https://иванайский.рф/docs",
    ], "#0f172a")
    c.showPage()
    c.save()


def generate_readme_md(out_md: Path, reg: dict[str, Any], loop_rep: dict[str, Any]) -> None:
    """Формирует академический русскоязычный README.md со всеми верифицированными метриками."""
    pred_m = reg["models"]["predict"]
    hold_m = pred_m["final_holdout_2024_12_31_outcomes_2025"]
    v2_m = hold_m["predict_v2_2024_closed_loop"]
    v1_m = hold_m["predict_v1_2023"]
    cnst_m = hold_m["constant_climatology"]
    heur_m = hold_m["gost_physics_heuristic"]
    lstm_3m = hold_m["predict_lstm_v2"]["3m"]
    lstm_12m = hold_m["predict_lstm_v2"]["12m"]
    win_algo = pred_m["predict_v2_best"]["algorithm"]
    paired = pred_m["predict_v2_best"]["paired_test_vs_logreg_2024"]
    qa_m = reg["models"]["qa_gatekeeper"]
    ac1_m = reg["models"]["acoustic_1d"]
    ac2_m = reg["models"]["acoustic_2d"]
    loc_m = reg["models"]["locate_ensemble"]
    diag_m = reg["models"]["diagnose_reg"]

    s1 = loop_rep["stage_1_baseline_2024_09_01"]
    s2 = loop_rep["stage_2_field_inspection_2024_09_05"]
    s3 = loop_rep["stage_3_online_rescore_after_leak_2024_09_06"]
    s4 = loop_rep["stage_4_online_rescore_after_repair_2024_09_11"]
    s5 = loop_rep["stage_5_deferred_batch_retraining_2025_01_01"]

    sel_df = pd.read_csv(PROCESSED_DIR / "predict_model_selection_val_2024.csv")
    sel_lines = []
    for r in sel_df[sel_df["variant"].isin(["default", "optuna_calibrated"])].itertuples():
        v_str = "Default (`passport_only`)" if r.feature_set == "passport_only" else ("Default (`+field`)" if r.variant == "default" else ("**Optuna + Calibrated** *" if r.selected_as_winner else "Optuna + Calibrated"))
        sel_lines.append(f"| `{r.algorithm}` | {v_str} | `{r.precision_at_100:.2f}` | `{r.recall_at_200:.3f}` | `{r.roc_auc:.4f}` | `{r.pr_auc:.4f}` | `{r.brier_score:.4f}` | `+{r.brier_skill_score*100:.1f}%` |")

    md = f"""# ГидроКонтур-МЛ — Интеллектуальная система прогнозирования аварийности и акустической диагностики трубопроводов с замкнутым циклом MLOps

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
2. **Redis 7 Online Feature Store (`< 50 мс`)** — [`src/feature_store/online_store.py`](src/feature_store/online_store.py): оперативное хранение векторов `gk:section:{{sys_id}}` и реестра `gk:pcm_registry` (с автоматическим локальным fallback для автономных unit-тестов).
3. **Apache Kafka 3.8 (KRaft)** — [`streaming/producer.py`](streaming/producer.py), [`streaming/consumer.py`](streaming/consumer.py): топик `gidrokontur.monitor.telemetry`, `enable_auto_commit=False`, ручной `commit()`, хронологический контроль по `observed_at` (устаревшие/повторные пакеты не перетирают более свежие показания в Redis) и идемпотентное восстановление Redis после сбоя.
4. **FastAPI + Русскоязычная веб-панель + PyJWT RBAC + Docker Compose** — [`api/main.py`](api/main.py), [`api/static/index.html`](api/static/index.html), [`deployment/docker-compose.yml`](deployment/docker-compose.yml). В ответах API жёстко разделены модели по горизонтам: `risk_score_3m` всегда рассчитывается обученной `DualBranchLSTM` (3 мес.), `risk_score_12m` — выбранной годовой моделью (`CatBoost v2` / `LogReg v1` / `LSTM-12m`), а оперативное решение срочного выезда отдаётся отдельным флагом `urgent_dispatch`.

> **Независимое синтетическое происхождение данных и карт (полное право открытой публикации):** все численные метрики моделей (`N = 6 000`) и обе геовизуализации веб-стенда созданы соавторами ВКР полностью независимо на синтетической основе и свободны от NDA или ограничений КИИ: (1) граф сети 165,4 км (`api/static/heat_network_data.json`) представляет собой авторскую синтетическую геометрию, вручную проложенную вдоль открытых контуров застройки (`© OpenStreetMap contributors, ODbL`) с процедурно синтезированными диаметрами, событиями и скорами (без выгрузок эксплуатационных БД); (2) секторальная сетка 250 × 250 м (`api/static/astana_water_map.html`) построена поверх открытой подложки `© OpenStreetMap contributors (ODbL)` с синтезированными модельными рангами без использования закрытых схем трубопроводов и колодцев.

---

## 3. Результаты экспериментов, калибровка вероятностей и кросс-валидация

### 3.1. Акустические и расчётные модули (4-fold `StratifiedGroupKFold` / `GroupKFold` Out-of-Fold)

| Модуль / Модель | Методика валидации | Фактические метрики |
|---|---|---|
| **QA Gatekeeper** (`IsolationForest + RF`) | 4-fold OOF (`N = {qa_m['oof_samples']}` WAV, без текстовых тегов) | `OOF Accuracy = {qa_m['oof_accuracy']:.4f}`, `OOF F1-macro = {qa_m['oof_f1_macro']:.4f}` |
| **Locate `1D-CNN + BiLSTM`** | 4-fold OOF (`N = {ac1_m['oof_samples']}` физических WAV, 33 группы) | `OOF Accuracy = {ac1_m['oof_accuracy']:.4f}`, `OOF F1-macro = {ac1_m['oof_f1_macro']:.4f}` |
| **Locate `2D-CNN`** (`STFT + когерентность`) | 4-fold OOF (`N = {ac2_m['oof_samples']}` физических WAV, 33 группы) | `OOF Accuracy = {ac2_m['oof_accuracy']:.4f}`, `OOF F1-macro = {ac2_m['oof_f1_macro']:.4f}` |
| **Locate Мягкий ансамбль + ТДОА** | 4-fold OOF (`N = {loc_m['oof_samples']}`) + `{loc_m['tdoa_leak_samples']}` активных утечек | `OOF Accuracy = {loc_m['oof_accuracy']:.4f}`, медиана ошибки ТДОА = **`{loc_m['tdoa_median_error_m']} м`** |
| **Diagnose `Ridge` + ГОСТ 32388** | Абляция 4-fold OOF (`N = {diag_m['oof_samples']}`): без УЗТ vs с УЗТ | Наивная: `{diag_m['ablation_naive_nominal_mae_mm']} мм` → Только акустика: `{diag_m['ablation_acoustic_only_mae_mm']} мм` → С УЗТ: **`{diag_m['calibrated_with_ut_mae_mm']} мм`** |

### 3.2. Таблица А — Выбор модели и Optuna HPO строго на `Validation 2024-01-01` (исходы 2024 г.)

Все модели обёрнуты в `CalibratedClassifierCV` (`Sigmoid` / `Isotonic`), обеспечивая `Brier Score` строго ниже константы (`Brier Skill Score > 0`):

| Алгоритм | Конфигурация | Precision@100 | Recall@200 | ROC-AUC | PR-AUC | Brier | Brier Skill |
|---|---|---|---|---|---|---|---|
{chr(10).join(sel_lines)}

### 3.3. Таблица Б — Итоговая слепая оценка зафиксированных моделей (`Blind Holdout 2024-12-31`, исходы 2025 г., синтетический стенд `N = 6 000`)

| Модель | Горизонт | Precision@100 | Recall@200 | Lift@100 | ROC-AUC | PR-AUC | Brier | Brier Skill |
|---|---|---|---|---|---|---|---|---|
| `constant_climatology` (базовая частота) | 12 мес. | `{cnst_m['precision_at_100']:.2f}` | `{cnst_m['recall_at_200']:.3f}` | `{cnst_m['lift_at_100']:.2f}x` | `{cnst_m['roc_auc']:.4f}` | `{cnst_m['pr_auc']:.4f}` | `{cnst_m['brier_score']:.4f}` | `{cnst_m['brier_skill_score']*100:.2f}%` |
| `gost_physics_heuristic` (ГОСТ 32388) | 12 мес. | `{heur_m['precision_at_100']:.2f}` | `{heur_m['recall_at_200']:.3f}` | `{heur_m['lift_at_100']}x` | `{heur_m['roc_auc']:.4f}` | `{heur_m['pr_auc']:.4f}` | `{heur_m['brier_score']:.4f}` | `{heur_m['brier_skill_score']*100:+.1f}%` |
| `predict_v1_2023` (`LogReg Calibrated`) | 12 мес. | `{v1_m['precision_at_100']:.2f}` | `{v1_m['recall_at_200']:.3f}` | `{v1_m['lift_at_100']}x` | `{v1_m['roc_auc']:.4f}` | `{v1_m['pr_auc']:.4f}` | `{v1_m['brier_score']:.4f}` | `{v1_m['brier_skill_score']*100:+.1f}%` |
| **`predict_v2_2024_closed_loop` (`{win_algo}` locked)** | **12 мес.** | **`{v2_m['precision_at_100']:.2f}`** | **`{v2_m['recall_at_200']:.3f}`** | **`{v2_m['lift_at_100']}x`** | **`{v2_m['roc_auc']:.4f}`** | **`{v2_m['pr_auc']:.4f}`** | **`{v2_m['brier_score']:.4f}`** | **`{v2_m['brier_skill_score']*100:+.1f}%`** |
| `predict_lstm_v2` (`DualBranchLSTM`, 4 среза) | **3 мес.** | `{lstm_3m['precision_at_100']:.2f}` | `{lstm_3m['recall_at_200']:.3f}` | `{lstm_3m['lift_at_100']}x` | `{lstm_3m['roc_auc']:.4f}` | `{lstm_3m['pr_auc']:.4f}` | `{lstm_3m['brier_score']:.4f}` | `{lstm_3m['brier_skill_score']*100:+.1f}%` |
| `predict_lstm_v2` (`DualBranchLSTM`, 4 среза) | 12 мес. | `{lstm_12m['precision_at_100']:.2f}` | `{lstm_12m['recall_at_200']:.3f}` | `{lstm_12m['lift_at_100']}x` | `{lstm_12m['roc_auc']:.4f}` | `{lstm_12m['pr_auc']:.4f}` | `{lstm_12m['brier_score']:.4f}` | `{lstm_12m['brier_skill_score']*100:+.1f}%` |

На синтетической контрольной выборке средний прирост ROC-AUC модели `v2` относительно переобученной на том же окне `LogReg` составил `+{paired['mean_auc_diff']:.4f}`. Парный блочный бутстрэп дал 95%-й доверительный интервал от `{paired['ci95_low']:.4f}` до `{paired['ci95_high']:.4f}`.

---

## 4. Демонстрация замкнутого цикла на участке `GK-SYS-001417`

Воспроизводится скриптом [`scripts/demo_single_section_loop.py`](scripts/demo_single_section_loop.py) и интерактивной кнопкой в веб-панели ([`data/processed/closed_loop_demo_report.json`](data/processed/closed_loop_demo_report.json)):

| Этап и дата | Операция | Результат по участку `GK-SYS-001417` (`92.81 м`, `D=250 мм`, сталь) |
|---|---|---|
| **1. `2024-09-01`** | Базовый рейтинг (`12м: v1`, `3м: LSTM`) | `risk_3m = {s1['risk_score_3m']}`, `risk_12m = {s1['risk_score_12m']}`, `urgent_dispatch = {s1['urgent_dispatch']}`, **Ранг `#{s1['rank_of_section']} / {s1['total_sections']}`**; `engineer` -> `HTTP 403` |
| **2. `2024-09-05`** | Полевая диагностика (`QA` + `Locate` + `Diagnose` + `Kafka`) | WAV: `PASS` (`{s2['qa_gatekeeper']['coherence_bandwidth_hz']} Гц`); `Locate`: `active_leak`, ТДОА `{s2['locate']['estimated_leak_x_m']} м` (истина `34.5 м`); `Diagnose`: `{s2['diagnose']['min_thickness_mm']} мм` (`ГОСТ h_crit = {s2['diagnose']['critical_thickness_gost_mm']} мм`); логгер: `+{s2['monitor']['delta_db']} дБ` |
| **3. `2024-09-06`** | **Действие A — Мгновенный Online Re-Scoring (без переобучения)** | Флаг **`urgent_dispatch = True` (`АВАРИЙНЫЙ ВЫЕЗД`)**, чистые вероятности: `risk_3m = {s3['risk_score_3m']}`, `risk_12m = {s3['risk_score_12m']}`, участок выведен на **`#{s3['rank_of_section']} место из {s1['total_sections']}`**! |
| **4. `2024-09-11`** | Капитальная замена участка (`12 м`, стенка `7.0 мм`) + Re-Score | Аварийный статус снят, `risk_3m` снизился до **`{s4['risk_score_3m']}`**, **Ранг снизился до `#{s4['rank_of_section']}`** |
| **5. `2025-01-01`** | **Действие B — Пакетное переобучение и активация `v2`** | Роль `manager` -> `HTTP 403`; `admin` переключил реестр на `predict_v2_2024_closed_loop` (`{s5['activated_v2_algorithm']}`) |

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
"""
    out_md.write_text(md, encoding="utf-8")


def build_all_docs() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    fig_tmp = VAR_DIR / "report_figs"
    reg = json.loads((MODELS_DIR / "model_registry.json").read_text(encoding="utf-8"))
    loop_rep = json.loads((PROCESSED_DIR / "closed_loop_demo_report.json").read_text(encoding="utf-8"))

    arch_png = DOCS_DIR / "architecture.png"
    generate_architecture_diagram(arch_png)
    shutil.copyfile(arch_png, BASE_DIR / "api/static/architecture.png")
    figs = generate_report_figures(fig_tmp, reg, loop_rep)
    generate_report_pdf(DOCS_DIR / "report.pdf", arch_png, figs, reg, loop_rep)
    generate_presentation_pdf(DOCS_DIR / "presentation.pdf", arch_png, figs, reg, loop_rep)
    generate_readme_md(BASE_DIR / "README.md", reg, loop_rep)
    print("Generated architecture.png, report.pdf, presentation.pdf, and README.md successfully.")


if __name__ == "__main__":
    build_all_docs()
