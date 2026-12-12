"""
Skrip penjadwalan alarm real-time (CLI) untuk Sistem Peringatan Dini Lonjakan Harga Pangan Jawa Timur.

Cara pakai dasar (uji coba tanpa mengirim pesan):
    python 03_realtime_alarm_job.py --dry-run

Cara pakai harian otomatis (Windows Task Scheduler / Cron / GitHub Actions):
    1. Perbarui `panel_harga_jatim_clean.csv` (atau beri berkas terbaru lewat --csv).
    2. Set environment variable TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID (atau ALERT_WEBHOOK_URL).
    3. Jalankan:
           python 03_realtime_alarm_job.py --model TimeMixer --with-weather
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd

from realtime_engine import (
    build_alert_webhook_payload,
    fetch_open_meteo_forecast,
    fmt_rp,
    load_live_bundle,
    run_live_inference,
    send_telegram_alert,
)

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Penjadwal alarm real-time lonjakan harga pangan Jawa Timur (ASML S2)."
    )
    default_csv = HERE / "panel_harga_cuaca_jatim.csv"
    if not default_csv.exists():
        default_csv = HERE / "panel_harga_jatim_clean.csv"
    parser.add_argument(
        "--csv",
        type=Path,
        default=default_csv,
        help="Lokasi CSV panel harga & cuaca terbaru.",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=HERE / "hasil" / "models" / "live_bundle.pkl",
        help="Lokasi bundel model frozen (live_bundle.pkl).",
    )
    parser.add_argument(
        "--model",
        choices=["SVR", "TimeMixer"],
        default="SVR",
        help="Model inferensi (SVR sangat cepat <0.2 dtk; TimeMixer memakai PyTorch).",
    )
    parser.add_argument(
        "--commodity",
        type=str,
        default="ALL",
        help="Nama komoditas tertentu atau 'ALL' untuk memindai seluruh 5 komoditas.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        choices=[1, 2, 4],
        default=1,
        help="Horizon alarm utama (minggu ke depan).",
    )
    parser.add_argument(
        "--with-weather",
        action="store_true",
        help="Tarik prakiraan curah hujan 7 hari dari Open-Meteo (butuh akses internet).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Hanya cetak & simpan log JSON tanpa mengirim pesan Telegram/Webhook.",
    )
    args = parser.parse_args()

    bundle = load_live_bundle(args.bundle)
    if bundle is None:
        raise FileNotFoundError(
            f"Bundel {args.bundle} tidak ditemukan. Jalankan `python 01_pipeline_final_project.py` terlebih dahulu."
        )

    raw = pd.read_csv(args.csv)
    raw["t"] = pd.to_datetime(raw["Tanggal"], format="%d/%m/%Y")
    raw = raw.sort_values(["Wilayah", "t"]).reset_index(drop=True)

    avail_comms = list(bundle["commodities"].keys())
    target_comms = avail_comms if args.commodity.upper() == "ALL" else [args.commodity]
    cities = sorted(raw["Wilayah"].unique().tolist())

    weather_cache: dict[str, float | None] = {}
    if args.with_weather:
        for city in cities:
            wx = fetch_open_meteo_forecast(city)
            weather_cache[city] = wx["total_rain_7d"] if wx.get("ok") else None

    alerts = []
    for comm in target_comms:
        if comm not in bundle["commodities"]:
            print(f"[LEWATI] Komoditas '{comm}' tidak ada di live_bundle.pkl")
            continue
        spec = bundle["commodities"][comm]["spec"]
        col, comp_col = spec["col"], spec["companion_col"]
        for city in cities:
            g = raw[raw.Wilayah == city].sort_values("t")
            p_ser = g[col].dropna()
            b_ser = g[comp_col].dropna()
            if p_ser.empty or b_ser.empty:
                continue
            last_dt = pd.Timestamp(g["t"].max())
            p_now = float(p_ser.iloc[-1])
            b_now = float(b_ser.iloc[-1])

            df_pred = run_live_inference(
                bundle=bundle,
                raw_df=raw,
                commodity=comm,
                wilayah=city,
                new_price=p_now,
                new_companion_price=b_now,
                new_date=last_dt,
                model_name=args.model,
                new_rain_7d_mm=weather_cache.get(city),
            )
            row = df_pred[df_pred["horizon_num"] == args.horizon].iloc[0]
            payload = build_alert_webhook_payload(
                commodity=comm,
                unit=spec["unit"],
                wilayah=city,
                status=str(row["Status"]),
                ref_date=str(last_dt.date()),
                horizon=args.horizon,
                p_now=p_now,
                yhat=float(row["Prakiraan"]),
                lo=float(row["Batas bawah"]),
                hi=float(row["Batas atas"]),
                ambang=float(row["Ambang lonjakan"]),
                risk_pct=float(row["Risiko lonjakan (%)"]),
            )
            if city in weather_cache and weather_cache[city] is not None:
                payload["rain_7d_mm"] = round(float(weather_cache[city]), 1)
            alerts.append(payload)

    # Simpan log JSON lokal
    out_dir = HERE / "hasil" / "alerts"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = out_dir / f"alert_log_{stamp}.json"
    log_path.write_text(json.dumps(alerts, indent=2, ensure_ascii=False), encoding="utf-8")

    active_alerts = [a for a in alerts if a["alert_level"] in ("SIAGA", "WASPADA")]
    siaga_n = sum(1 for a in active_alerts if a["alert_level"] == "SIAGA")
    waspada_n = sum(1 for a in active_alerts if a["alert_level"] == "WASPADA")

    print(f"Pemindaian selesai ({len(alerts)} pasangan komoditas x wilayah, model={args.model}, H+{args.horizon} mgg).")
    print(f"Ringkasan alarm: {siaga_n} SIAGA | {waspada_n} WASPADA | {len(alerts) - len(active_alerts)} AMAN")
    print(f"Log tersimpan  : {log_path}")

    for a in sorted(active_alerts, key=lambda x: (x["alert_level"] != "SIAGA", -x["metrics"]["conformal_spike_risk_pct"]))[:10]:
        print("  -", a["message_id"])

    if args.dry_run or not active_alerts:
        return

    # Kirim ringkasan ke Telegram jika kredensial environment tersedia
    tg_token = os.environ.get("TELEGRAM_BOT_TOKEN")
    tg_chat = os.environ.get("TELEGRAM_CHAT_ID")
    if tg_token and tg_chat:
        lines = [
            f"Peringatan Dini Harga Pangan Jatim (H+{args.horizon} mgg · {args.model})",
            f"Status: {siaga_n} SIAGA, {waspada_n} WASPADA",
            "",
        ]
        for a in active_alerts[:12]:
            lines.append(f"- {a['message_id']}")
        res = send_telegram_alert(tg_token, tg_chat, "\n".join(lines))
        print("Status kirim Telegram:", "BERHASIL" if res.get("ok") else f"GAGAL ({res.get('error')})")

    # Kirim ke generic webhook (WhatsApp Gateway / n8n / Slack) jika disetel
    webhook_url = os.environ.get("ALERT_WEBHOOK_URL")
    if webhook_url:
        try:
            import requests
            r = requests.post(webhook_url, json={"alerts": active_alerts}, timeout=10)
            r.raise_for_status()
            print("Status kirim Webhook: BERHASIL")
        except Exception as exc:
            print(f"Status kirim Webhook: GAGAL ({exc})")


if __name__ == "__main__":
    main()
