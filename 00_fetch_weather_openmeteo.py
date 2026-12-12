"""
Pengunduh data historis curah hujan & suhu untuk 9 kota/kabupaten Jawa Timur
dari Open-Meteo Historical Weather API (ERA5 Reanalysis — gratis, tanpa API key).

Menggunakan permintaan batch multi-lokasi (1 permintaan untuk 9 kota sekaligus)
agar cepat dan terhindar dari rate-limit.

Menghasilkan:
  1. panel_cuaca_jatim_daily.csv   (harian per wilayah, 2017-12-18 s.d. 2026-11-23)
  2. panel_cuaca_jatim_weekly.csv  (agregasi mingguan selaras tanggal PIHPS)
  3. panel_harga_cuaca_jatim.csv   (gabungan panel harga PIHPS + curah hujan)
"""
from __future__ import annotations

import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from realtime_engine import CITY_COORDS

HERE = Path(__file__).resolve().parent
PRICE_CSV = HERE / "panel_harga_jatim_clean.csv"


def fetch_all_cities_batch(cities: list[str], start_date: str, end_date: str) -> pd.DataFrame:
    url = "https://archive-api.open-meteo.com/v1/archive"
    lats = ",".join(str(CITY_COORDS[c]["lat"]) for c in cities)
    lons = ",".join(str(CITY_COORDS[c]["lon"]) for c in cities)
    params = {
        "latitude": lats,
        "longitude": lons,
        "start_date": start_date,
        "end_date": end_date,
        "daily": "precipitation_sum,rain_sum,temperature_2m_max,temperature_2m_mean",
        "timezone": "Asia/Jakarta",
    }
    last_info = ""
    for attempt in range(5):
        try:
            resp = requests.get(url, params=params, timeout=60)
        except requests.RequestException as exc:
            last_info = str(exc)
            time.sleep(3 * (attempt + 1))
            continue
        if resp.status_code == 429:
            last_info = f"HTTP 429: {resp.text[:160]}"
            wait_s = 15 * (attempt + 1)
            print(f"  [rate-limit] Menunggu {wait_s} detik sebelum mencoba ulang...")
            time.sleep(wait_s)
            continue
        resp.raise_for_status()
        payload = resp.json()
        if isinstance(payload, dict):
            payload = [payload]
        parts = []
        for city, item in zip(cities, payload):
            daily = item.get("daily", {})
            df_c = pd.DataFrame({
                "Wilayah": city,
                "Tanggal_Harian": pd.to_datetime(daily.get("time", [])),
                "precipitation_sum": daily.get("precipitation_sum", []),
                "rain_sum": daily.get("rain_sum", []),
                "temperature_2m_max": daily.get("temperature_2m_max", []),
                "temperature_2m_mean": daily.get("temperature_2m_mean", []),
            })
            print(f"  [OK] {city:18s}: {len(df_c)} hari ({df_c['Tanggal_Harian'].min().date()} s.d. {df_c['Tanggal_Harian'].max().date()})")
            parts.append(df_c)
        return pd.concat(parts, ignore_index=True)
    raise RuntimeError(f"Gagal mengunduh batch cuaca Open-Meteo: {last_info}")


def main() -> None:
    import sys

    prices = pd.read_csv(PRICE_CSV)
    prices["t"] = pd.to_datetime(prices["Tanggal"], format="%d/%m/%Y")
    min_dt = prices["t"].min() - pd.Timedelta(days=30)
    max_dt = prices["t"].max()

    daily_path = HERE / "panel_cuaca_jatim_daily.csv"
    refresh = "--refresh" in sys.argv
    if daily_path.exists() and not refresh:
        print(f"Menggunakan berkas cuaca harian lokal: {daily_path.name} (tambah --refresh untuk unduh ulang)")
        daily_df = pd.read_csv(daily_path, parse_dates=["Tanggal_Harian"])
    else:
        probe_end = min(max_dt.date(), date.today() - timedelta(days=5))
        start_str = min_dt.strftime("%Y-%m-%d")
        end_str = probe_end.strftime("%Y-%m-%d")
        cities = list(CITY_COORDS.keys())
        print(f"Mengunduh batch cuaca historis Open-Meteo ({start_str} s.d. {end_str}) untuk {len(cities)} wilayah...")
        daily_df = fetch_all_cities_batch(cities, start_str, end_str)
        daily_df.to_csv(daily_path, index=False)

    # Hitung agregasi kausal 7 hari & 28 hari berakhir di setiap tanggal harian
    # (aman untuk tanggal PIHPS baik hari Senin maupun Jumat tanpa kebocoran ke depan)
    daily_df = daily_df.sort_values(["Wilayah", "Tanggal_Harian"]).reset_index(drop=True)
    daily_df["hujan_lebat"] = (daily_df["precipitation_sum"].fillna(0) >= 20.0).astype(int)

    roll_parts = []
    for w, g in daily_df.groupby("Wilayah", sort=False):
        g = g.sort_values("Tanggal_Harian").copy()
        g["curah_hujan_mm"] = g["precipitation_sum"].rolling(7, min_periods=1).sum().round(2)
        g["hujan_maks_harian_mm"] = g["precipitation_sum"].rolling(7, min_periods=1).max().round(2)
        g["hari_hujan_lebat"] = g["hujan_lebat"].rolling(7, min_periods=1).sum().astype(int)
        g["hujan_4mgg_mm"] = g["precipitation_sum"].rolling(28, min_periods=1).sum().round(2)
        g["suhu_maks_c"] = g["temperature_2m_max"].rolling(7, min_periods=1).max().round(2)
        g["suhu_rata_c"] = g["temperature_2m_mean"].rolling(7, min_periods=1).mean().round(2)
        roll_parts.append(g)
    daily_roll = pd.concat(roll_parts, ignore_index=True)

    # Gabungkan tepat pada (Wilayah, Tanggal) PIHPS
    merged = prices.merge(
        daily_roll[[
            "Wilayah", "Tanggal_Harian", "curah_hujan_mm", "hujan_maks_harian_mm",
            "hari_hujan_lebat", "hujan_4mgg_mm", "suhu_maks_c", "suhu_rata_c",
        ]],
        left_on=["Wilayah", "t"],
        right_on=["Wilayah", "Tanggal_Harian"],
        how="left",
    ).drop(columns=["t", "Tanggal_Harian"])

    weekly_cols = [
        "Wilayah", "Tanggal", "curah_hujan_mm", "hujan_maks_harian_mm",
        "hari_hujan_lebat", "hujan_4mgg_mm", "suhu_maks_c", "suhu_rata_c",
    ]
    weekly_path = HERE / "panel_cuaca_jatim_weekly.csv"
    merged[weekly_cols].to_csv(weekly_path, index=False)

    merged_path = HERE / "panel_harga_cuaca_jatim.csv"
    merged.to_csv(merged_path, index=False)

    cov_pct = merged["curah_hujan_mm"].notna().mean() * 100.0
    print("\nSelesai!")
    print(f"  1. {daily_path.name:28s} ({len(daily_df):,} baris harian, 9 kota)")
    print(f"  2. {weekly_path.name:28s} ({len(merged):,} baris mingguan selaras PIHPS)")
    print(f"  3. {merged_path.name:28s} ({len(merged):,} baris | kecocokan PIHPS: {cov_pct:.1f}%)")
    print("\nRingkasan curah hujan mingguan rata-rata per wilayah (mm/minggu):")
    print(merged.groupby("Wilayah")[["curah_hujan_mm", "hujan_4mgg_mm", "suhu_rata_c"]].mean().round(1).to_string())


if __name__ == "__main__":
    main()
