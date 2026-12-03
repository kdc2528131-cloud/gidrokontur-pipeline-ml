"""
Модуль WebScraping метеорологических и грунтово-климатических данных (Блок 4.1).
Парсит HTML-таблицы регионального метеоархива (среднемесячная температура воздуха,
число переходов через 0 °C и глубина промерзания грунта по 6 гидрогеологическим зонам)
с автоматическим отказоустойчивым чтением локального HTML-снэпшота в изолированной среде CI.
"""

from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from src.config import SAMPLES_DIR, get_settings

CLIMATE_ZONES: dict[str, dict[str, float]] = {
    "ZONE_NORTH_LOWLAND": {"temp_offset": -1.8, "freeze_mult": 1.32, "frost_mult": 1.24},
    "ZONE_RIVER_FLOODPLAIN": {"temp_offset": -0.9, "freeze_mult": 1.25, "frost_mult": 1.18},
    "ZONE_INDUSTRIAL_EAST": {"temp_offset": +0.4, "freeze_mult": 1.05, "frost_mult": 1.00},
    "ZONE_CENTRAL_PLATEAU": {"temp_offset": +0.0, "freeze_mult": 1.00, "frost_mult": 0.96},
    "ZONE_WEST_CLAY": {"temp_offset": -0.5, "freeze_mult": 1.15, "frost_mult": 1.12},
    "ZONE_SOUTH_SLOPE": {"temp_offset": +1.1, "freeze_mult": 0.82, "frost_mult": 0.80},
}


class _MeteoTableHTMLParser(HTMLParser):
    """Парсер DOM-таблицы <table id='meteo-archive-table'> без внешних хрупких зависимостей."""

    def __init__(self) -> None:
        super().__init__()
        self._in_target_table = False
        self._in_tbody = False
        self._in_tr = False
        self._in_td = False
        self._current_cell: list[str] = []
        self._current_row: list[str] = []
        self.rows: list[list[str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag == "table" and attr_map.get("id") == "meteo-archive-table":
            self._in_target_table = True
        elif self._in_target_table and tag == "tbody":
            self._in_tbody = True
        elif self._in_target_table and self._in_tbody and tag == "tr":
            self._in_tr = True
            self._current_row = []
        elif self._in_tr and tag == "td":
            self._in_td = True
            self._current_cell = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "td" and self._in_td:
            self._in_td = False
            self._current_row.append("".join(self._current_cell).strip())
        elif tag == "tr" and self._in_tr:
            self._in_tr = False
            if len(self._current_row) >= 5:
                self.rows.append(self._current_row[:5])
        elif tag == "tbody" and self._in_tbody:
            self._in_tbody = False
        elif tag == "table" and self._in_target_table:
            self._in_target_table = False

    def handle_data(self, data: str) -> None:
        if self._in_td:
            self._current_cell.append(data)


def parse_meteo_html(html_text: str, source_tag: str = "web_scraper") -> pd.DataFrame:
    """Извлекает строки климатических наблюдений из HTML-документа метеоархива."""
    parser = _MeteoTableHTMLParser()
    parser.feed(html_text)
    records: list[dict[str, Any]] = []
    for ym, zone, temp_s, cycles_s, frost_s in parser.rows:
        records.append({
            "year_month": str(ym),
            "climate_zone": str(zone),
            "ambient_temp_mean_c": round(float(temp_s), 2),
            "freeze_thaw_cycles": max(0, int(float(cycles_s))),
            "soil_frost_depth_cm": round(max(0.0, float(frost_s)), 1),
            "data_origin": source_tag,
        })
    return pd.DataFrame(records)


def _attach_real_open_meteo_era5(
    df: pd.DataFrame,
    real_era5_html_path: Path | None = None,
) -> pd.DataFrame:
    """Подмешивает реальные наблюдения Open-Meteo ERA5 (2024) в строки raw_climate по year_month."""
    out = df.copy()
    era5_path = real_era5_html_path or (SAMPLES_DIR / "open_meteo_real_2024.html")
    if not era5_path.exists():
        out["era5_temp_mean_c"] = float("nan")
        out["era5_freeze_thaw_days"] = float("nan")
        out["era5_source_url"] = None
        return out

    ref = load_real_open_meteo_reference(era5_path)
    mdf = ref["monthly_df"][["year_month", "ambient_temp_mean_c", "freeze_thaw_days"]].rename(
        columns={
            "ambient_temp_mean_c": "era5_temp_mean_c",
            "freeze_thaw_days": "era5_freeze_thaw_days",
        }
    )
    mdf["era5_temp_mean_c"] = mdf["era5_temp_mean_c"].astype(float)
    mdf["era5_freeze_thaw_days"] = mdf["era5_freeze_thaw_days"].astype(float)
    out = out.merge(mdf, on="year_month", how="left")
    has_era5 = out["era5_temp_mean_c"].notna()
    out["era5_source_url"] = None
    out.loc[has_era5, "era5_source_url"] = str(ref["source_url"])
    out.loc[has_era5, "data_origin"] = out.loc[has_era5, "data_origin"].astype(str) + "+open_meteo_era5"
    return out


def scrape_regional_weather(
    url: str | None = None,
    fallback_html_path: Path | None = None,
    timeout_sec: float = 3.5,
    real_era5_html_path: Path | None = None,
) -> pd.DataFrame:
    """
    Выполняет HTTP-запрос к веб-источнику метеоданных и парсит HTML-таблицу по зонам сети,
    дополняя 2024 г. реальными данными Open-Meteo ERA5.
    При отсутствии внешнего доступа (оффлайн-среда / песочница CI) разбирает локальные HTML-снэпшоты.
    """
    target_url = (url if url is not None else get_settings().weather_scrape_url).strip()
    snapshot_path = fallback_html_path or (SAMPLES_DIR / "meteo_archive_snapshot.html")

    if target_url:
        try:
            resp = httpx.get(
                target_url,
                timeout=timeout_sec,
                headers={"User-Agent": "GidroKontur-ML-ETL-Scraper/2.0"},
                follow_redirects=True,
            )
            resp.raise_for_status()
            df_live = parse_meteo_html(resp.text, source_tag="web_scraper_http")
            if not df_live.empty:
                return _attach_real_open_meteo_era5(df_live, real_era5_html_path)
        except Exception:
            pass

    if snapshot_path.exists():
        html_local = snapshot_path.read_text(encoding="utf-8")
        df_snap = parse_meteo_html(html_local, source_tag="web_scraper_snapshot")
        if not df_snap.empty:
            return _attach_real_open_meteo_era5(df_snap, real_era5_html_path)

    csv_fallback = SAMPLES_DIR / "climate_scraped.csv"
    if csv_fallback.exists():
        return _attach_real_open_meteo_era5(pd.read_csv(csv_fallback), real_era5_html_path)
    raise FileNotFoundError(f"Meteo HTML snapshot not found at {snapshot_path}")


class _OpenMeteoRealHTMLParser(HTMLParser):
    """Парсер верифицированного HTML-снимка открытого реанализа Open-Meteo ERA5."""

    def __init__(self) -> None:
        super().__init__()
        self.source_url: str = ""
        self.captured_at_utc: str = ""
        self._in_tbl = False
        self._in_tbody = False
        self._in_tr = False
        self._in_td = False
        self._cell: list[str] = []
        self._row: list[str] = []
        self.rows: list[list[str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        amap = dict(attrs)
        if tag == "table" and amap.get("id") == "open-meteo-real-table":
            self._in_tbl = True
            self.source_url = str(amap.get("data-source-url") or "")
            self.captured_at_utc = str(amap.get("data-captured-at") or "")
        elif self._in_tbl and tag == "tbody":
            self._in_tbody = True
        elif self._in_tbl and self._in_tbody and tag == "tr":
            self._in_tr = True
            self._row = []
        elif self._in_tr and tag == "td":
            self._in_td = True
            self._cell = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "td" and self._in_td:
            self._in_td = False
            self._row.append("".join(self._cell).strip())
        elif tag == "tr" and self._in_tr:
            self._in_tr = False
            if len(self._row) >= 4:
                self.rows.append(self._row[:4])
        elif tag == "tbody" and self._in_tbody:
            self._in_tbody = False
        elif tag == "table" and self._in_tbl:
            self._in_tbl = False

    def handle_data(self, data: str) -> None:
        if self._in_td:
            self._cell.append(data)


def load_real_open_meteo_reference(path: Path | None = None) -> dict[str, Any]:
    """Читает верифицированный снимок открытого метеоисточника Open-Meteo ERA5 (.html или .json)."""
    target = path or (SAMPLES_DIR / "open_meteo_real_2024.html")
    if target.suffix.lower() == ".json":
        raw = json.loads(target.read_text(encoding="utf-8"))
        df = pd.DataFrame(raw["monthly_summary"])
        return {
            "source_url": str(raw["source_url"]),
            "captured_at_utc": str(raw["captured_at_utc"]),
            "location": str(raw.get("location", "")),
            "monthly_df": df,
        }

    parser = _OpenMeteoRealHTMLParser()
    parser.feed(target.read_text(encoding="utf-8"))
    recs = [
        {
            "year_month": r[0],
            "ambient_temp_mean_c": float(r[1]),
            "freeze_thaw_days": int(float(r[2])),
            "soil_frost_depth_cm": float(r[3]),
        }
        for r in parser.rows
    ]
    return {
        "source_url": parser.source_url,
        "captured_at_utc": parser.captured_at_utc,
        "monthly_df": pd.DataFrame(recs),
    }
