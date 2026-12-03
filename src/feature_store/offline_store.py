"""
Offline Feature Store поверх PostgreSQL 16 (с прозрачным fallback на SQLite).
Хранит и выдаёт исторические витрины признаков строго на дату as_of_date без утечки будущего.
"""

from __future__ import annotations

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.etl_pipeline import compute_features_dataframe, get_db_engine


class OfflineFeatureStore:
    """Интерфейс чтения исторических срезов и формирования временных последовательностей."""

    def __init__(self, engine: Engine | None = None):
        self.engine = engine or get_db_engine()

    def get_historical_features(
        self, as_of_date: str, dataset_end_date: str = "2025-12-31", force_recompute: bool = False
    ) -> pd.DataFrame:
        """Возвращает витрину признаков на дату as_of_date для всех участков сети."""
        if not force_recompute:
            with self.engine.connect() as conn:
                total_pipes = conn.execute(text("SELECT COUNT(*) FROM clean_pipes")).scalar() or 0
            if self.engine.dialect.name == "postgresql":
                df = pd.read_sql(
                    text("SELECT * FROM feat_predict_dataset WHERE as_of_date = CAST(:d AS DATE)"),
                    self.engine,
                    params={"d": as_of_date},
                )
            else:
                df = pd.read_sql(
                    text("SELECT * FROM feat_predict_dataset WHERE as_of_date = :d"),
                    self.engine,
                    params={"d": as_of_date},
                )
            if total_pipes > 0 and len(df) >= total_pipes:
                df.columns = pd.Index([str(c) for c in df.columns], dtype="object")
                df["as_of_date"] = df["as_of_date"].astype(str).str.slice(0, 10)
                return df

        if self.engine.dialect.name == "postgresql":
            with self.engine.begin() as conn:
                conn.execute(
                    text("SELECT build_features_as_of(CAST(:d AS DATE), CAST(:end_d AS DATE))"),
                    {"d": as_of_date, "end_d": dataset_end_date},
                )
            df = pd.read_sql(
                text("SELECT * FROM feat_predict_dataset WHERE as_of_date = CAST(:d AS DATE)"),
                self.engine,
                params={"d": as_of_date},
            )
        else:
            df = compute_features_dataframe(self.engine, as_of_date, dataset_end_date=dataset_end_date)
            with self.engine.begin() as conn:
                conn.execute(text("DELETE FROM feat_predict_dataset WHERE as_of_date = :d"), {"d": as_of_date})
            df.to_sql("feat_predict_dataset", self.engine, if_exists="append", index=False)

        df.columns = pd.Index([str(c) for c in df.columns], dtype="object")
        df["as_of_date"] = df["as_of_date"].astype(str).str.slice(0, 10)
        return df

    def get_past_history_up_to(self, as_of_date: str, sys_id: str | None = None) -> pd.DataFrame:
        """Возвращает материализованные исторические срезы <= as_of_date (для DualBranchLSTM)."""
        is_pg = self.engine.dialect.name == "postgresql"
        date_cmp = "as_of_date <= CAST(:d AS DATE)" if is_pg else "as_of_date <= :d"
        if sys_id:
            sql = f"SELECT * FROM feat_predict_dataset WHERE {date_cmp} AND sys_id = :sid"
            params: dict[str, str] = {"d": as_of_date, "sid": sys_id}
        else:
            sql = f"SELECT * FROM feat_predict_dataset WHERE {date_cmp}"
            params = {"d": as_of_date}
        df = pd.read_sql(text(sql), self.engine, params=params)
        df.columns = pd.Index([str(c) for c in df.columns], dtype="object")
        if len(df):
            df["as_of_date"] = df["as_of_date"].astype(str).str.slice(0, 10)
        return df

    def get_section_features_at_date(self, sys_id: str, as_of_date: str) -> pd.Series | None:
        """Вычисляет актуальный вектор признаков одного участка строго на дату as_of_date."""
        df = compute_features_dataframe(self.engine, as_of_date)
        sub = df[df["sys_id"] == sys_id]
        return sub.iloc[0] if len(sub) else None
