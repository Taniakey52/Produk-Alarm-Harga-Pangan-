"""
Dashboard Sistem Peringatan Dini Lonjakan Harga Pangan Jawa Timur (ASML S2)
Multi-komoditas: Cabai Rawit, Bawang Merah, Minyak Goreng, Gula Pasir, Beras
Metode: SVR vs TimeMixer (ICLR 2024) + Asymmetric Multivariate Volatility-Weighted ACI (Asym-VW-ACI)

Jalankan:
    streamlit run 02_dashboard_streamlit.py
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from realtime_engine import (
    CITY_COORDS,
    build_alert_webhook_payload,
    build_public_guidance,
    classify_status,
    fetch_open_meteo_forecast,
    fmt_rp,
    load_live_bundle,
    next_holiday_context,
    run_live_inference,
)

HERE = Path(__file__).resolve().parent
RES = HERE / "hasil"
BUNDLE_PATH = RES / "models" / "live_bundle.pkl"

st.set_page_config(
    page_title="Sistem Peringatan Dini Lonjakan Harga Pangan Jawa Timur",
    page_icon=":material/radar:",
    layout="wide",
)

METHOD_COLORS = {
    "Split Conformal": "#94A3B8",
    "ACI": "#2563EB",
    "VW-ACI (Simetris)": "#D97706",
    "Asym-VW-ACI": "#0F766E",
}

STATUS_BADGE_COLOR = {
    "Siaga": "red",
    "Waspada": "orange",
    "Aman": "green",
}

REGIME_BADGE_COLOR = {
    "Liar": "red",
    "Sedang": "orange",
    "Tenang": "green",
}

NAV_ITEMS = [
    ("public", "Peringatan dini", ":material/radar:"),
    ("realtime", "Simulasi & real-time", ":material/bolt:"),
    ("dynamics", "Dinamika & pita", ":material/monitoring:"),
    ("eval", "Evaluasi ASML S2", ":material/science:"),
    ("method", "Alur & metodologi", ":material/schema:"),
]


# ------------------------------------------------------------------ data loaders
@st.cache_data(ttl="1h")
def load_raw(path_str: str) -> pd.DataFrame:
    df = pd.read_csv(path_str)
    df["t"] = pd.to_datetime(df["Tanggal"], format="%d/%m/%Y")
    return df.sort_values(["Wilayah", "t"]).reset_index(drop=True)


@st.cache_data(ttl="1h")
def load_raw_upload(raw_bytes: bytes) -> pd.DataFrame:
    from io import BytesIO

    df = pd.read_csv(BytesIO(raw_bytes))
    df["t"] = pd.to_datetime(df["Tanggal"], format="%d/%m/%Y")
    return df.sort_values(["Wilayah", "t"]).reset_index(drop=True)


@st.cache_data(ttl="1h")
def load_results(res_dir: str) -> dict[str, Any]:
    root = Path(res_dir)
    parquet_p = root / "stream.parquet"
    csv_p = root / "stream.csv"
    if parquet_p.exists():
        stream_df = pd.read_parquet(parquet_p)
        stream_df["date"] = pd.to_datetime(stream_df["date"])
        stream_df["target_date"] = pd.to_datetime(stream_df["target_date"])
    else:
        stream_df = pd.read_csv(csv_p, parse_dates=["date", "target_date"])

    out: dict[str, Any] = {
        "metrics": pd.read_csv(root / "metrics.csv"),
        "stream": stream_df,
        "timing": pd.read_csv(root / "timing.csv"),
        "config": json.loads((root / "config.json").read_text(encoding="utf-8")),
    }
    for key, fname in (
        ("dm", "dm_test.csv"),
        ("lead", "lead_time.csv"),
        ("sens", "sensitivity.csv"),
        ("ablation", "ablation_tau.csv"),
        ("audit", "commodity_audit.csv"),
        ("city_comp", "city_completeness.csv"),
    ):
        fpath = root / fname
        out[key] = pd.read_csv(fpath) if fpath.exists() else pd.DataFrame()
    return out


@st.cache_resource
def get_live_bundle(path_str: str) -> dict[str, Any] | None:
    return load_live_bundle(Path(path_str))


# ------------------------------------------------------------------ init state
if "active_view" not in st.session_state:
    st.session_state.active_view = "public"
if "selected_city" not in st.session_state:
    st.session_state.selected_city = "Kota Surabaya"

raw_path = next(
    (
        p for p in (
            HERE / "panel_harga_cuaca_jatim.csv",
            Path("panel_harga_cuaca_jatim.csv"),
            HERE / "panel_harga_jatim_clean.csv",
            Path("panel_harga_jatim_clean.csv"),
        )
        if p.exists()
    ),
    None,
)

with st.sidebar:
    st.markdown("### Peringatan Dini Pangan")
    st.caption("Jawa Timur (5 komoditas) · Proyek akhir ASML S2")

    if raw_path is None:
        uploaded = st.file_uploader("Unggah panel_harga_jatim_clean.csv", type=["csv"], key="raw_csv_upload")
        if uploaded is None:
            st.info(
                "Letakkan `panel_harga_jatim_clean.csv` di folder proyek atau unggah melalui panel ini.",
                title="Dataset belum ditemukan",
                icon=":material/upload_file:",
            )
            st.stop()
        raw = load_raw_upload(uploaded.getvalue())
    else:
        raw = load_raw(str(raw_path))

    has_res = ((RES / "stream.parquet").exists() or (RES / "stream.csv").exists()) and (RES / "config.json").exists()
    res = load_results(str(RES)) if has_res else None
    bundle = get_live_bundle(str(BUNDLE_PATH)) if has_res else None

    nav_labels = {k: f"{ico} {lbl}" for k, lbl, ico in NAV_ITEMS}
    active_view = st.radio(
        "Navigasi halaman",
        options=[k for k, _, _ in NAV_ITEMS],
        format_func=lambda k: nav_labels[k],
        key="active_view",
        label_visibility="collapsed",
    )

    st.space("small")
    st.markdown("#### Parameter pantauan")
    if has_res and res is not None:
        cfg = res["config"]
        comm_opts = cfg.get("commodities", ["Cabai Rawit"])
        commodity = st.selectbox(
            "Komoditas pangan",
            options=comm_opts,
            index=0,
            key="ctrl_commodity",
        )
        spec = cfg.get("commodity_specs", {}).get(
            commodity,
            {
                "col": "Harga_Cabai_Rawit",
                "companion_col": "Harga_Bawang_Merah",
                "companion_name": "Bawang Merah",
                "unit": "kg",
                "spike_mult": 1.20,
                "sens_mults": [1.15, 1.20, 1.30],
                "category": "Hortikultura",
                "default_umkm_qty": 25.0,
            },
        )
        audit_all: pd.DataFrame = res["audit"]
        aud_row = audit_all[audit_all.commodity == commodity].iloc[0] if len(audit_all) and (audit_all.commodity == commodity).any() else None
        if aud_row is not None:
            st.caption(
                f"Ambang lonjakan: **+{int(aud_row.spike_threshold_pct)}%** · Satuan: **Rp/{spec['unit']}**  \n"
                f"Kelengkapan PIHPS: **{aud_row.completeness_pct:.1f}%**"
            )

        model_opts = cfg["models"]
        model_name = st.segmented_control(
            "Model prakiraan titik",
            options=model_opts,
            default=model_opts[-1],
            key="ctrl_model",
            width="stretch",
        ) or model_opts[-1]

        horizon = st.segmented_control(
            "Horizon prakiraan",
            options=cfg["horizons"],
            default=cfg["horizons"][0],
            format_func=lambda h: f"{h} mgg",
            key="ctrl_horizon",
            width="stretch",
        ) or cfg["horizons"][0]

        alpha = st.segmented_control(
            "Tingkat kepercayaan rentang",
            options=cfg["alphas"],
            default=0.10 if 0.10 in cfg["alphas"] else cfg["alphas"][0],
            format_func=lambda a: f"{int(round((1 - a) * 100))}%",
            key="ctrl_alpha",
            width="stretch",
        )
        if alpha is None:
            alpha = 0.10

        st.caption(
            f"Data s.d. **{cfg['data_max_date']}**  \n"
            f"Latih ≤ {cfg['train_end']} · Uji > {cfg['val_end']}"
        )
    else:
        commodity = "Cabai Rawit"
        spec = {"col": "Harga_Cabai_Rawit", "companion_col": "Harga_Bawang_Merah", "companion_name": "Bawang Merah", "unit": "kg", "spike_mult": 1.20, "sens_mults": [1.15, 1.20, 1.30], "category": "Hortikultura", "default_umkm_qty": 25.0}
        aud_row = None
        model_name, horizon, alpha = "TimeMixer", 1, 0.10
        st.warning(
            "Jalankan `python 01_pipeline_final_project.py` terlebih dahulu untuk menghasilkan folder `hasil/`.",
            title="Hasil model belum tersedia",
            icon=":material/warning:",
        )

    st.space("small")
    st.caption(
        "Catatan: purwarupa riset akademis berbasis data historis PIHPS Bank Indonesia, "
        "bukan pengumuman harga resmi pemerintah."
    )


# ------------------------------------------------------------------ helpers
def render_status_badge(status: str) -> None:
    ico = {
        "Siaga": ":material/error:",
        "Waspada": ":material/warning:",
        "Aman": ":material/check_circle:",
    }.get(status, ":material/info:")
    st.badge(status, icon=ico, color=STATUS_BADGE_COLOR.get(status, "gray"))


def get_city_sparklines(df_raw: pd.DataFrame, price_col: str, n_weeks: int = 12) -> dict[str, list[float]]:
    sparks: dict[str, list[float]] = {}
    for w, g in df_raw.groupby("Wilayah"):
        vals = g.sort_values("t")[price_col].ffill().dropna().tail(n_weeks).tolist()
        sparks[w] = [float(v) for v in vals]
    return sparks


def get_latest_snapshot(
    stream_all: pd.DataFrame,
    comm: str,
    mdl: str,
    h: int,
    a: float,
    method: str,
) -> pd.DataFrame:
    sub = stream_all[
        (stream_all.commodity == comm)
        & (stream_all.model == mdl)
        & (stream_all.horizon == h)
        & (np.isclose(stream_all.alpha, a))
        & (stream_all.method == method)
    ]
    if sub.empty:
        return sub
    max_dt = sub.date.max()
    live_df = sub[sub.date == max_dt].copy()
    live_df["status"] = [classify_status(yh, hi, amb) for yh, hi, amb in zip(live_df.yhat, live_df.hi, live_df.ambang)]
    live_df["risk_pct"] = (live_df["risk"].fillna(0.0) * 100.0).round(1)
    live_df["regime_lbl"] = live_df["regime"].str.capitalize()
    return live_df.sort_values(["risk_pct", "hi"], ascending=[False, False]).reset_index(drop=True)


# ------------------------------------------------------------------ header bar
st.title("Sistem peringatan dini lonjakan harga pangan Jawa Timur")
st.caption(
    "Prakiraan multi-komoditas berbasis rentang risiko adaptif (Asym-VW-ACI) di atas TimeMixer & SVR "
    "untuk mendukung keputusan masyarakat, pelaku UMKM, dan TPID."
)

if not has_res or res is None:
    st.error(
        "Folder `hasil/` belum ditemukan. Jalankan `python 01_pipeline_final_project.py` untuk membangun model dan tabel evaluasi.",
        title="Pipeline belum dijalankan",
        icon=":material/terminal:",
    )
    st.stop()

metrics_all: pd.DataFrame = res["metrics"]
stream_all: pd.DataFrame = res["stream"]
timing_all: pd.DataFrame = res["timing"]
cfg: dict[str, Any] = res["config"]
dm_all: pd.DataFrame = res["dm"]
lead_all: pd.DataFrame = res["lead"]
sens_all: pd.DataFrame = res["sens"]
ablation_all: pd.DataFrame = res["ablation"]
audit_all: pd.DataFrame = res["audit"]
city_comp_all: pd.DataFrame = res["city_comp"]

# Filter data untuk komoditas yang sedang dipilih
metrics = metrics_all[metrics_all.commodity == commodity].copy()
stream = stream_all[stream_all.commodity == commodity].copy()
timing = timing_all[timing_all.commodity == commodity].copy()
dm_df = dm_all[dm_all.commodity == commodity].copy() if len(dm_all) else pd.DataFrame()
lead_df = lead_all[lead_all.commodity == commodity].copy() if len(lead_all) else pd.DataFrame()
sens_df = sens_all[sens_all.commodity == commodity].copy() if len(sens_all) else pd.DataFrame()
ablation_df = ablation_all[ablation_all.commodity == commodity].copy() if len(ablation_all) else pd.DataFrame()
city_comp = city_comp_all[city_comp_all.commodity == commodity].copy() if len(city_comp_all) else pd.DataFrame()

price_col = spec["col"]
unit = spec["unit"]
spike_pct = int(round((float(spec["spike_mult"]) - 1.0) * 100))
primary_method = "Asym-VW-ACI" if "Asym-VW-ACI" in set(stream.method) else stream.method.iloc[-1]


# ================================================================== VIEW 1: PUBLIC EARLY WARNING
if active_view == "public":
    # Ringkasan Lintas 5 Komoditas Pangan Jawa Timur
    with st.container(border=True):
        st.markdown(f"**Ringkasan pantauan lintas 5 komoditas pangan Jawa Timur (H+{horizon} minggu · {model_name})**")
        comm_list = cfg.get("commodities", [commodity])
        with st.grid(len(comm_list), gap="small"):
            for cm in comm_list:
                cm_spec = cfg["commodity_specs"][cm]
                cm_snap = get_latest_snapshot(stream_all, cm, model_name, int(horizon), float(alpha), primary_method)
                if cm_snap.empty:
                    continue
                n_s = int((cm_snap.status == "Siaga").sum())
                n_w = int((cm_snap.status == "Waspada").sum())
                avg_p = float(cm_snap.p.mean())
                top_r = float(cm_snap.risk_pct.max())
                lbl_delta = (
                    f"{n_s} Siaga · {n_w} Waspada"
                    if (n_s + n_w) > 0
                    else f"9 wilayah aman (risiko maks {top_r:.0f}%)"
                )
                prefix = "★ " if cm == commodity else ""
                st.metric(
                    f"{prefix}{cm} (+{int(round((cm_spec['spike_mult'] - 1) * 100))}%)",
                    f"{fmt_rp(avg_p)}/{cm_spec['unit']}",
                    delta=lbl_delta,
                    delta_color="inverse" if n_s > 0 else ("off" if n_w > 0 else "normal"),
                    border=True,
                )

    # Transparansi kualitas data bila kelengkapan < 90%
    if aud_row is not None and float(aud_row.completeness_pct) < 90.0:
        st.info(
            f"Data historis PIHPS untuk **{commodity}** memiliki kelengkapan **{aud_row.completeness_pct:.1f}%** "
            f"({aud_row.missing_pct:.1f}% minggu kosong di sebagian kota). Agar bebas kebocoran data, fitur lag memakai "
            f"carry-forward kausal, sedangkan seluruh skor akurasi & cakupan uji dievaluasi **hanya pada observasi PIHPS aktual** "
            f"(n = {int(aud_row.n_test_obs_h1)} pengamatan uji pada h = 1 minggu). Tanggal observasi aktual terakhir tiap kota tercantum di tabel bawah.",
            title="Transparansi kualitas data PIHPS",
            icon=":material/fact_check:",
        )

    live = get_latest_snapshot(stream_all, commodity, model_name, int(horizon), float(alpha), primary_method)
    ref_date = pd.Timestamp(live.date.max())
    hol_name, hol_days = next_holiday_context(ref_date)

    n_siaga = int((live.status == "Siaga").sum())
    n_waspada = int((live.status == "Waspada").sum())
    n_aman = int((live.status == "Aman").sum())
    avg_now = float(live.p.mean())
    avg_yhat = float(live.yhat.mean())
    avg_delta_pct = (avg_yhat / max(avg_now, 1.0) - 1.0) * 100.0

    prov_series = raw.groupby("t")[price_col].mean().ffill().dropna().tail(12).tolist()
    top_row = live.iloc[0]

    eval_row = metrics[
        (metrics.model == model_name)
        & (metrics.method == primary_method)
        & (metrics.horizon == horizon)
        & (np.isclose(metrics.alpha, alpha))
        & (metrics.regime == "all")
    ]
    cov_val = float(eval_row.iloc[0].coverage) if len(eval_row) else np.nan
    onset_val = float(eval_row.iloc[0].onset_recall) if len(eval_row) else np.nan

    # KPI Row untuk Komoditas Terpilih
    with st.grid(4, row_height=152, gap="medium"):
        st.metric(
            f"Status kewaspadaan · {commodity}",
            f"{n_siaga} Siaga · {n_waspada} Waspada",
            delta=f"{n_aman} wilayah aman" if n_siaga == 0 else f"{n_siaga} perlu perhatian segera",
            delta_color="normal" if n_siaga == 0 else "inverse",
            border=True,
            height="stretch",
        )
        st.metric(
            f"Rata-rata {commodity.lower()} Jatim",
            f"{fmt_rp(avg_now)}/{unit}",
            delta=f"{avg_delta_pct:+.1f}% proyeksi {horizon} mgg",
            delta_color="inverse",
            chart_data=[float(x) for x in prov_series],
            chart_type="area",
            border=True,
            height="stretch",
        )
        st.metric(
            "Risiko lonjakan tertinggi",
            f"{top_row.risk_pct:.0f}%",
            delta=f"{top_row.Wilayah} ({top_row.status})",
            delta_color="off",
            border=True,
            height="stretch",
        )
        onset_str = f" · onset {onset_val:.0%}" if pd.notna(onset_val) else ""
        st.metric(
            f"Cakupan uji {primary_method}",
            f"{cov_val:.1%}" if pd.notna(cov_val) else "-",
            delta=f"Target {1 - alpha:.0%}{onset_str}",
            delta_color="off",
            border=True,
            height="stretch",
        )

    rain_note = ""
    if "curah_hujan_mm" in raw.columns:
        avg_rain_7d = float(raw[raw.t == raw.t.max()]["curah_hujan_mm"].mean())
        avg_rain_4w = float(raw[raw.t == raw.t.max()]["hujan_4mgg_mm"].mean()) if "hujan_4mgg_mm" in raw.columns else avg_rain_7d * 4
        rain_note = f" · Curah hujan rata-rata Jatim: **{avg_rain_7d:.1f} mm/mgg** ({avg_rain_4w:.0f} mm / 4 mgg, ERA5 Open-Meteo)"
    st.caption(
        f"Komoditas aktif: **{commodity}** ({spec.get('category', '')}, ambang lonjakan **+{spike_pct}%** di atas median 8 minggu) · "
        f"Rujukan terakhir: **{ref_date.strftime('%d %B %Y')}** · "
        f"Target: **{(ref_date + pd.Timedelta(weeks=horizon)).strftime('%d %B %Y')}** · "
        f"Hari besar terdekat: **{hol_name}** ({hol_days} hari lagi){rain_note}."
    )

    # Peta Sebaran + Grafik Rentang Prakiraan vs Ambang
    col_map, col_range = st.columns([1.05, 1.25], gap="medium")

    with col_map:
        with st.container(border=True):
            st.subheader(f"Peta sebaran risiko {commodity.lower()}", icon=":material/map:")
            map_rows = []
            for _, r in live.iterrows():
                coord = CITY_COORDS.get(r.Wilayah)
                if not coord:
                    continue
                rgb = (
                    [220, 38, 38, 215] if r.status == "Siaga"
                    else ([234, 88, 12, 210] if r.status == "Waspada" else [5, 150, 105, 200])
                )
                map_rows.append({
                    "Wilayah": r.Wilayah,
                    "lat": coord["lat"],
                    "lon": coord["lon"],
                    "peran": coord["peran"],
                    "status": r.status,
                    "harga_str": f"{fmt_rp(r.p)}/{unit}",
                    "rentang_str": f"{fmt_rp(r.lo)} – {fmt_rp(r.hi)}/{unit}",
                    "ambang_str": f"{fmt_rp(r.ambang)}/{unit}",
                    "risk_pct": float(r.risk_pct),
                    "radius": int(11000 + r.risk_pct * 160),
                    "color": rgb,
                })
            map_df = pd.DataFrame(map_rows)

            layer_pts = pdk.Layer(
                "ScatterplotLayer",
                data=map_df,
                get_position="[lon, lat]",
                get_fill_color="color",
                get_radius="radius",
                pickable=True,
                stroked=True,
                get_line_color=[255, 255, 255, 220],
                line_width_min_pixels=2,
            )
            layer_txt = pdk.Layer(
                "TextLayer",
                data=map_df,
                get_position="[lon, lat]",
                get_text="Wilayah",
                get_size=12,
                get_color=[15, 23, 42, 220] if st.context.theme.type != "dark" else [241, 245, 249, 230],
                get_pixel_offset=[0, -22],
                get_alignment_baseline="'bottom'",
            )
            deck = pdk.Deck(
                layers=[layer_pts, layer_txt],
                initial_view_state=pdk.ViewState(latitude=-7.72, longitude=112.95, zoom=6.8, pitch=0),
                tooltip={
                    "html": (
                        "<b>{Wilayah}</b> ({peran})<br/>"
                        "Status: <b>{status}</b> · Risiko lonjakan: <b>{risk_pct}%</b><br/>"
                        "Harga saat ini: {harga_str}<br/>"
                        "Rentang prakiraan: {rentang_str}<br/>"
                        "Ambang lonjakan: {ambang_str}"
                    ),
                    "style": {"backgroundColor": "#0f172a", "color": "#f8fafc", "fontSize": "12px"},
                },
            )
            st.pydeck_chart(
                deck,
                height=390,
                alt=f"Peta sebaran tingkat kewaspadaan harga {commodity.lower()} di 9 kota dan kabupaten Jawa Timur",
            )
            st.caption("Warna titik: merah = Siaga, jingga = Waspada, hijau = Aman. Ukuran titik mengikuti skor risiko lonjakan.")

    with col_range:
        with st.container(border=True):
            st.subheader(f"Rentang prakiraan vs ambang (+{spike_pct}%)", icon=":material/stacked_bar_chart:")
            df_rng = live.sort_values("hi", ascending=True).copy()
            df_rng["base_lo"] = df_rng["lo"].round(0)
            df_rng["span"] = (df_rng["hi"] - df_rng["lo"]).clip(lower=0).round(0)
            df_rng["yhat_r"] = df_rng["yhat"].round(0)
            df_rng["ambang_r"] = df_rng["ambang"].round(0)

            echarts_range = {
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                "legend": {"top": 0},
                "grid": {"left": 125, "right": 24, "top": 38, "bottom": 32},
                "dataset": {
                    "source": df_rng[["Wilayah", "base_lo", "span", "yhat_r", "ambang_r"]]
                },
                "xAxis": {"type": "value", "name": f"Rp/{unit}", "min": "dataMin"},
                "yAxis": {"type": "category"},
                "series": [
                    {
                        "name": "Batas bawah",
                        "type": "bar",
                        "stack": "band",
                        "itemStyle": {"color": "transparent"},
                        "emphasis": {"disabled": True},
                        "tooltip": {"show": False},
                        "encode": {"x": "base_lo", "y": "Wilayah"},
                    },
                    {
                        "name": f"Rentang {primary_method} ({int(round((1 - alpha) * 100))}%)",
                        "type": "bar",
                        "stack": "band",
                        "barWidth": 14,
                        "itemStyle": {"color": "rgba(15, 118, 110, 0.32)", "borderRadius": 4},
                        "encode": {"x": "span", "y": "Wilayah"},
                    },
                    {
                        "name": f"Prakiraan titik ({model_name})",
                        "type": "scatter",
                        "symbolSize": 10,
                        "itemStyle": {"color": "#0F766E"},
                        "encode": {"x": "yhat_r", "y": "Wilayah"},
                    },
                    {
                        "name": f"Ambang (+{spike_pct}% median 8 mgg)",
                        "type": "scatter",
                        "symbol": "rect",
                        "symbolSize": [4, 22],
                        "itemStyle": {"color": "#DC2626"},
                        "encode": {"x": "ambang_r", "y": "Wilayah"},
                    },
                ],
            }
            st.echarts_chart(
                echarts_range,
                height=390,
                alt=f"Perbandingan rentang prakiraan harga {commodity.lower()} terhadap ambang lonjakan di 9 wilayah Jawa Timur",
            )
            st.caption(
                "Bila pita hijau memotong garis merah tegak (ambang), batas atas telah melewati batas lonjakan (Waspada). "
                "Bila titik utama berada di kanan garis merah, status naik menjadi Siaga."
            )

    # Panduan Bahasa Awam & Kalkulator Dampak Biaya UMKM
    with st.container(border=True):
        hdr_l, hdr_r = st.columns([2, 1], vertical_alignment="bottom")
        with hdr_l:
            st.subheader("Panduan tindakan & kalkulator dampak biaya UMKM", icon=":material/calculate:")
        with hdr_r:
            cities = sorted(live.Wilayah.unique().tolist())
            default_idx = cities.index(st.session_state.selected_city) if st.session_state.selected_city in cities else 0
            chosen_city = st.selectbox(
                "Pilih kota atau kabupaten",
                options=cities,
                index=default_idx,
                key="public_city_select",
            )
            st.session_state.selected_city = chosen_city

        row_c = live[live.Wilayah == chosen_city].iloc[0]
        guide = build_public_guidance(
            commodity=commodity,
            unit=unit,
            wilayah=chosen_city,
            status=row_c.status,
            p_now=float(row_c.p),
            yhat=float(row_c.yhat),
            lo=float(row_c.lo),
            hi=float(row_c.hi),
            ambang=float(row_c.ambang),
            risk_pct=float(row_c.risk_pct),
            horizon=int(horizon),
            regime=str(row_c.regime_lbl),
        )

        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**{commodity} · {chosen_city}**")
            render_status_badge(row_c.status)
            st.badge(
                f"Volatilitas: {row_c.regime_lbl}",
                icon=":material/show_chart:",
                color=REGIME_BADGE_COLOR.get(row_c.regime_lbl, "gray"),
            )
            st.badge(
                f"Skor risiko lonjakan: {row_c.risk_pct:.0f}%",
                icon=":material/percent:",
                color="red" if row_c.risk_pct >= 50 else ("orange" if row_c.risk_pct >= 25 else "green"),
            )

        if row_c.status == "Siaga":
            st.error(guide["ringkasan"], title="Ringkasan peringatan dini", icon=":material/error:")
        elif row_c.status == "Waspada":
            st.warning(guide["ringkasan"], title="Ringkasan peringatan dini", icon=":material/warning:")
        else:
            st.success(guide["ringkasan"], title="Ringkasan peringatan dini", icon=":material/check_circle:")

        g1, g2, g3 = st.columns(3, gap="medium")
        with g1:
            with st.container(border=True, height="stretch"):
                st.markdown("**:material/home: Untuk masyarakat & rumah tangga**")
                st.write(guide["masyarakat"])
        with g2:
            with st.container(border=True, height="stretch"):
                st.markdown("**:material/storefront: Untuk pelaku UMKM kuliner**")
                st.write(guide["umkm"])
        with g3:
            with st.container(border=True, height="stretch"):
                st.markdown("**:material/account_balance: Untuk TPID & pemda**")
                st.write(guide["tpid"])

        # Kalkulator UMKM praktis
        st.space("small")
        calc_in, calc_m1, calc_m2, calc_m3 = st.columns([1.1, 1, 1, 1], vertical_alignment="bottom")
        with calc_in:
            qty_week = st.number_input(
                f"Kebutuhan {commodity.lower()} UMKM ({unit} / minggu)",
                min_value=1.0,
                max_value=5000.0,
                value=float(spec.get("default_umkm_qty", 25.0)),
                step=5.0,
                key=f"umkm_qty_{commodity}",
            )
        cost_now = qty_week * float(row_c.p)
        cost_mid = qty_week * float(row_c.yhat)
        cost_hi = qty_week * float(row_c.hi)
        buffer_extra = max(cost_hi - cost_now, 0.0)
        with calc_m1:
            st.metric("Belanja saat ini", fmt_rp(cost_now), border=True)
        with calc_m2:
            st.metric(
                f"Proyeksi normal ({horizon} mgg)",
                fmt_rp(cost_mid),
                delta=f"{((cost_mid / max(cost_now, 1)) - 1) * 100:+.1f}%",
                delta_color="inverse",
                border=True,
            )
        with calc_m3:
            st.metric(
                "Cadangan skenario batas atas",
                fmt_rp(cost_hi),
                delta=f"+{fmt_rp(buffer_extra)} cadangan",
                delta_color="off",
                border=True,
            )

    # Tabel Pantauan 9 Wilayah dengan Sparkline, Progress Risk & Tanggal Observasi Aktual
    with st.container(border=True):
        st.subheader(f"Tabel pantauan 9 wilayah Jawa Timur — {commodity}", icon=":material/table_chart:")
        sparks = get_city_sparklines(raw, price_col, n_weeks=12)
        tbl = live[["Wilayah", "status", "regime_lbl", "p", "yhat", "lo", "hi", "ambang", "risk_pct"]].copy()
        if len(city_comp):
            tbl = tbl.merge(city_comp[["Wilayah", "completeness_pct", "last_obs_date"]], on="Wilayah", how="left")
        else:
            tbl["completeness_pct"] = 100.0
            tbl["last_obs_date"] = str(ref_date.date())
        tbl["Tren 12 mgg"] = tbl["Wilayah"].map(sparks)
        tbl["status_tag"] = tbl["status"].map(lambda s: [s])
        tbl["regime_tag"] = tbl["regime_lbl"].map(lambda s: [s])

        display_tbl = tbl[[
            "Wilayah", "status_tag", "regime_tag", "Tren 12 mgg",
            "p", "yhat", "lo", "hi", "ambang", "risk_pct", "last_obs_date",
        ]].rename(columns={
            "status_tag": "Status",
            "regime_tag": "Volatilitas",
            "p": f"Harga kini (/{unit})",
            "yhat": "Prakiraan",
            "lo": "Batas bawah",
            "hi": "Batas atas",
            "ambang": "Ambang lonjakan",
            "risk_pct": "Risiko lonjakan",
            "last_obs_date": "Obs. PIHPS terakhir",
        })

        st.dataframe(
            display_tbl,
            hide_index=True,
            alt=f"Ringkasan status peringatan dini, tren harga 12 minggu, rentang prakiraan, dan skor risiko lonjakan {commodity.lower()} untuk 9 wilayah Jawa Timur",
            column_config={
                "Status": st.column_config.MultiselectColumn(
                    "Status",
                    options=["Siaga", "Waspada", "Aman"],
                    color=["#DC2626", "#EA580C", "#059669"],
                ),
                "Volatilitas": st.column_config.MultiselectColumn(
                    "Volatilitas",
                    options=["Liar", "Sedang", "Tenang"],
                    color=["#DC2626", "#D97706", "#059669"],
                ),
                "Tren 12 mgg": st.column_config.LineChartColumn("Tren 12 mgg", width="medium"),
                f"Harga kini (/{unit})": st.column_config.NumberColumn(format="Rp %,.0f"),
                "Prakiraan": st.column_config.NumberColumn(format="Rp %,.0f"),
                "Batas bawah": st.column_config.NumberColumn(format="Rp %,.0f"),
                "Batas atas": st.column_config.NumberColumn(format="Rp %,.0f"),
                "Ambang lonjakan": st.column_config.NumberColumn("Ambang", format="Rp %,.0f"),
                "Risiko lonjakan": st.column_config.ProgressColumn(
                    "Risiko lonjakan",
                    min_value=0,
                    max_value=100,
                    format="%.0f%%",
                ),
            },
        )


# ================================================================== VIEW 2: REAL-TIME SIMULATION & ARCHITECTURE
elif active_view == "realtime":
    st.subheader(f"Simulasi harga terbaru & arsitektur alarm real-time — {commodity}", icon=":material/bolt:")
    st.markdown(
        "Model titik (`TimeMixer` / `SVR`) dilatih berkala (misalnya per kuartal) lalu dibekukan ke `live_bundle.pkl`, "
        "sedangkan lapisan **Asym-VW-ACI** melakukan pembaruan *online* setiap kali data harga harian/mingguan baru masuk "
        "tanpa perlu melatih ulang jaringan."
    )

    sim_col, arch_col = st.columns([1.15, 1.0], gap="medium")

    with sim_col:
        with st.container(border=True):
            st.markdown(f"#### Uji inferensi langsung ({commodity})")
            if bundle is None or commodity not in bundle.get("commodities", {}):
                st.warning(
                    "Bundel inferensi live (`hasil/models/live_bundle.pkl`) tidak memuat komoditas ini. Jalankan ulang pipeline.",
                    title="Bundel model belum tersedia",
                    icon=":material/warning:",
                )
            else:
                comp_col = spec["companion_col"]
                comp_name = spec.get("companion_name", "Komoditas pendamping")
                comp_spec = cfg["commodity_specs"].get(comp_name, {"unit": "kg"})
                comp_unit = comp_spec.get("unit", "kg")
                cities = sorted(raw.Wilayah.unique().tolist())

                with st.form(f"live_sim_form_{commodity}"):
                    f1, f2 = st.columns(2)
                    with f1:
                        sim_city = st.selectbox(
                            "Wilayah pantauan",
                            cities,
                            index=cities.index("Kota Surabaya") if "Kota Surabaya" in cities else 0,
                        )
                        latest_city_df = raw[raw.Wilayah == sim_city].sort_values("t")
                        last_p = float(latest_city_df[price_col].dropna().iloc[-1])
                        last_b = float(latest_city_df[comp_col].dropna().iloc[-1])
                        last_dt = pd.Timestamp(latest_city_df["t"].max())
                        shock_preview = 1.15 if spec["spike_mult"] >= 1.15 else 1.06
                        new_price = st.number_input(
                            f"Harga {commodity.lower()} terbaru (Rp/{unit})",
                            min_value=1000.0,
                            max_value=250000.0,
                            value=round(last_p * shock_preview, -2),
                            step=500.0,
                        )
                    with f2:
                        sim_date = st.date_input("Tanggal pencatatan terbaru", value=(last_dt + pd.Timedelta(days=7)).date())
                        new_comp = st.number_input(
                            f"Harga {comp_name.lower()} pendamping (Rp/{comp_unit})",
                            min_value=1000.0,
                            max_value=250000.0,
                            value=round(last_b, -2),
                            step=500.0,
                        )

                    sens_opts = [float(x) for x in spec.get("sens_mults", [1.15, 1.20, 1.30])]
                    default_mult = float(spec["spike_mult"]) if float(spec["spike_mult"]) in sens_opts else sens_opts[0]
                    default_rain = (
                        float(latest_city_df["curah_hujan_mm"].dropna().iloc[-1])
                        if "curah_hujan_mm" in latest_city_df.columns and latest_city_df["curah_hujan_mm"].notna().any()
                        else 35.0
                    )
                    r_col1, r_col2 = st.columns([1.0, 1.2], vertical_alignment="bottom")
                    with r_col1:
                        new_rain = st.number_input(
                            "Curah hujan 7 hari (mm · Open-Meteo)",
                            min_value=0.0,
                            max_value=500.0,
                            value=round(default_rain, 1),
                            step=5.0,
                        )
                    with r_col2:
                        sim_mult = st.segmented_control(
                            "Ambang definisi lonjakan (di atas median 8 mgg)",
                            options=sens_opts,
                            default=default_mult,
                            format_func=lambda m: f"+{int(round((m - 1) * 100))}%",
                        ) or default_mult

                    st.form_submit_button(
                        "Hitung peringatan dini instan",
                        type="primary",
                        icon=":material/play_arrow:",
                        width="stretch",
                    )

                sim_df = run_live_inference(
                    bundle=bundle,
                    raw_df=raw,
                    commodity=commodity,
                    wilayah=sim_city,
                    new_price=float(new_price),
                    new_companion_price=float(new_comp),
                    new_date=pd.Timestamp(sim_date),
                    model_name=model_name,
                    spike_mult=float(sim_mult),
                    new_rain_7d_mm=float(new_rain),
                )
                h1_res = sim_df.iloc[0]
                if h1_res["Status"] == "Siaga":
                    st.error(
                        f"Alarm Siaga aktif untuk {commodity} di {sim_city} (1 minggu ke depan): prakiraan {fmt_rp(h1_res['Prakiraan'])}/{unit} "
                        f"dengan batas atas {fmt_rp(h1_res['Batas atas'])}/{unit} melebihi ambang {fmt_rp(h1_res['Ambang lonjakan'])}/{unit}.",
                        title="Peringatan dini terpicu",
                        icon=":material/notifications_active:",
                    )
                elif h1_res["Status"] == "Waspada":
                    st.warning(
                        f"Alarm Waspada aktif untuk {commodity} di {sim_city}: batas atas rentang ({fmt_rp(h1_res['Batas atas'])}/{unit}) "
                        f"menembus ambang ({fmt_rp(h1_res['Ambang lonjakan'])}/{unit}) dengan risiko konformal {h1_res['Risiko lonjakan (%)']:.0f}%.",
                        title="Peringatan dini terpicu",
                        icon=":material/warning:",
                    )
                else:
                    st.success(
                        f"Status Aman untuk {commodity} di {sim_city}: batas atas rentang ({fmt_rp(h1_res['Batas atas'])}/{unit}) masih di bawah ambang ({fmt_rp(h1_res['Ambang lonjakan'])}/{unit}).",
                        title="Tidak ada alarm lonjakan",
                        icon=":material/check_circle:",
                    )

                st.dataframe(
                    sim_df[[
                        "Horizon", "Tanggal target", "Prakiraan", "Batas bawah",
                        "Batas atas", "Ambang lonjakan", "Risiko lonjakan (%)", "Status",
                    ]],
                    hide_index=True,
                    alt=f"Hasil simulasi inferensi langsung {commodity.lower()} untuk 1, 2, dan 4 minggu ke depan",
                    column_config={
                        "Prakiraan": st.column_config.NumberColumn(format="Rp %,.0f"),
                        "Batas bawah": st.column_config.NumberColumn(format="Rp %,.0f"),
                        "Batas atas": st.column_config.NumberColumn(format="Rp %,.0f"),
                        "Ambang lonjakan": st.column_config.NumberColumn(format="Rp %,.0f"),
                        "Risiko lonjakan (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%"),
                    },
                )

                payload = build_alert_webhook_payload(
                    commodity=commodity,
                    unit=unit,
                    wilayah=sim_city,
                    status=str(h1_res["Status"]),
                    ref_date=str(sim_date),
                    horizon=1,
                    p_now=float(new_price),
                    yhat=float(h1_res["Prakiraan"]),
                    lo=float(h1_res["Batas bawah"]),
                    hi=float(h1_res["Batas atas"]),
                    ambang=float(h1_res["Ambang lonjakan"]),
                    risk_pct=float(h1_res["Risiko lonjakan (%)"]),
                )
                with st.expander("Lihat payload notifikasi otomatis (Telegram / WhatsApp / Webhook TPID)", icon=":material/code:"):
                    st.json(payload)

    with arch_col:
        with st.container(border=True):
            st.markdown("#### Rancangan implementasi data real-time")
            st.mermaid_chart(
                """
                flowchart TD
                    A["PIHPS BI & Panel Harga Bapanas<br/>(5 Komoditas · 14.00 WIB)"] --> C["Penjadwal Otomatis<br/>(03_realtime_alarm_job.py · 16.00 WIB)"]
                    B["Open-Meteo Weather API<br/>(Curah hujan sentra produksi)"] --> C
                    C --> D["Agregasi 5-Hari Berjalan &<br/>Vektor Volatilitas v_t"]
                    D --> E["Model Frozen (live_bundle.pkl)<br/>TimeMixer / SVR per Komoditas"]
                    E --> F["Pembaruan Online Asym-VW-ACI<br/>(alpha_t+, alpha_t-, P_conf)"]
                    F --> G{"Batas atas > Ambang<br/>atau Risiko >= 50%?"}
                    G -- "Ya" --> H["Kirim Alarm Otomatis<br/>Telegram Bot / WhatsApp / TPID"]
                    G -- "Tidak" --> I["Perbarui Peta & Log JSON"]
                """,
                alt="Diagram arsitektur sistem peringatan dini harga pangan real-time dari penarikan data harian hingga pengiriman notifikasi alarm",
            )

        with st.container(border=True):
            st.markdown("#### Peta integrasi sumber data & kanal alarm")
            st.table(
                pd.DataFrame([
                    {"Komponen": "Harga pasar harian", "Sumber nyata": "PIHPS Bank Indonesia & Panel Harga Bapanas (5 komoditas)", "Frekuensi": "Senin–Jumat, 14.00–16.00 WIB"},
                    {"Komponen": "Kovariat cuaca", "Sumber nyata": "Open-Meteo Forecast API (gratis, tanpa API key)", "Frekuensi": "Harian (curah hujan 7 hari)"},
                    {"Komponen": "Pemindaian alarm", "Sumber nyata": "Skrip `03_realtime_alarm_job.py` + `live_bundle.pkl`", "Frekuensi": "Otomatis via Task Scheduler / Cron"},
                    {"Komponen": "Retraining model", "Sumber nyata": "Jalankan ulang `01_pipeline_final_project.py`", "Frekuensi": "Per 3 bulan / saat drift besar"},
                    {"Komponen": "Distribusi alarm", "Sumber nyata": "Telegram Bot API, WhatsApp Gateway, Webhook TPID", "Frekuensi": "Real-time saat Waspada / Siaga"},
                ]),
                border="horizontal",
                alt="Tabel arsitektur sumber data real-time dan kanal distribusi alarm",
            )

        with st.container(border=True):
            st.markdown("#### Konektor uji prakiraan cuaca sentra (Open-Meteo)")
            w_col1, w_col2 = st.columns([1.4, 1], vertical_alignment="bottom")
            with w_col1:
                wx_city = st.selectbox("Pilih sentra / kota", sorted(CITY_COORDS.keys()), key="wx_city_sel")
            with w_col2:
                cek_wx = st.button("Ambil cuaca 7 hari", icon=":material/cloud_download:", width="stretch")
            if cek_wx:
                wx = fetch_open_meteo_forecast(wx_city)
                if wx["ok"]:
                    st.success(
                        f"Total curah hujan 7 hari ke depan di {wx_city}: **{wx['total_rain_7d']:.1f} mm**.",
                        title="Koneksi Open-Meteo berhasil",
                        icon=":material/check_circle:",
                    )
                    st.dataframe(wx["data"], hide_index=True, alt=f"Prakiraan curah hujan 7 hari di {wx_city}")
                else:
                    st.info(
                        f"Koneksi eksternal tidak aktif di lingkungan ini ({wx['error']}). "
                        "Saat dijalankan di laptop/server dengan internet, tombol ini langsung menarik prakiraan curah hujan live dari Open-Meteo.",
                        title="Mode luring terdeteksi",
                        icon=":material/cloud_off:",
                    )


# ================================================================== VIEW 3: DYNAMICS & FORECAST BANDS
elif active_view == "dynamics":
    st.subheader(f"Dinamika harga, pita ketidakpastian & bukti empiris — {commodity}", icon=":material/monitoring:")

    f1, f2 = st.columns([1.2, 2.0], vertical_alignment="bottom")
    with f1:
        cities = sorted(stream.Wilayah.unique().tolist())
        w_sel = st.selectbox(
            "Wilayah analisis",
            options=cities,
            index=cities.index(st.session_state.selected_city) if st.session_state.selected_city in cities else 0,
            key="dyn_city",
        )
        st.session_state.selected_city = w_sel
    with f2:
        avail_methods = list(cfg.get("methods", list(METHOD_COLORS.keys())))
        default_m = [m for m in ("ACI", primary_method) if m in avail_methods]
        sel_methods = st.pills(
            "Bandingkan metode pita interval",
            options=avail_methods,
            default=default_m,
            selection_mode="multi",
            key="dyn_methods",
        )
        if not sel_methods:
            sel_methods = [primary_method]

    d_city = stream[
        (stream.model == model_name)
        & (stream.horizon == horizon)
        & (np.isclose(stream.alpha, alpha))
        & (stream.Wilayah == w_sel)
    ].copy()

    base_c = d_city[d_city.method == primary_method].sort_values("target_date").copy()
    chart_df = pd.DataFrame({
        "Tanggal": base_c["target_date"].dt.strftime("%Y-%m-%d"),
        "Aktual": base_c["y"].round(0),
        "Prakiraan": base_c["yhat"].round(0),
        "Ambang": base_c["ambang"].round(0),
        "Lonjakan": np.where(base_c["truth"] == 1, base_c["y"].round(0), np.nan),
    })

    series_cfg: list[dict[str, Any]] = []
    for m_name in sel_methods:
        dm = d_city[d_city.method == m_name].sort_values("target_date")
        lo_col = f"{m_name}_lo"
        span_col = f"{m_name}_span"
        chart_df[lo_col] = dm["lo"].values.round(0)
        chart_df[span_col] = (dm["hi"].values - dm["lo"].values).clip(min=0).round(0)
        col_hex = METHOD_COLORS.get(m_name, "#0F766E")
        r_c, g_c, b_c = int(col_hex[1:3], 16), int(col_hex[3:5], 16), int(col_hex[5:7], 16)
        stack_id = f"band_{m_name}"
        series_cfg.append({
            "name": f"{m_name} (bawah)",
            "type": "line",
            "stack": stack_id,
            "lineStyle": {"opacity": 0},
            "symbol": "none",
            "silent": True,
            "tooltip": {"show": False},
            "encode": {"x": "Tanggal", "y": lo_col},
        })
        series_cfg.append({
            "name": f"Pita {m_name}",
            "type": "line",
            "stack": stack_id,
            "lineStyle": {"opacity": 0.45, "width": 1, "color": col_hex},
            "areaStyle": {"color": f"rgba({r_c},{g_c},{b_c},0.22)"},
            "symbol": "none",
            "encode": {"x": "Tanggal", "y": span_col},
        })

    series_cfg.extend([
        {
            "name": "Harga aktual (PIHPS)",
            "type": "line",
            "symbol": "circle",
            "symbolSize": 3,
            "connectNulls": False,
            "lineStyle": {"width": 2.4, "color": "#0F172A" if st.context.theme.type != "dark" else "#F8FAFC"},
            "encode": {"x": "Tanggal", "y": "Aktual"},
        },
        {
            "name": f"Prakiraan ({model_name})",
            "type": "line",
            "symbol": "none",
            "lineStyle": {"width": 1.6, "type": "dashed", "color": "#0284C7"},
            "encode": {"x": "Tanggal", "y": "Prakiraan"},
        },
        {
            "name": f"Ambang lonjakan (+{spike_pct}%)",
            "type": "line",
            "symbol": "none",
            "lineStyle": {"width": 1.5, "type": "dotted", "color": "#DC2626"},
            "encode": {"x": "Tanggal", "y": "Ambang"},
        },
        {
            "name": "Lonjakan aktual",
            "type": "scatter",
            "symbol": "diamond",
            "symbolSize": 8,
            "itemStyle": {"color": "#EA580C"},
            "encode": {"x": "Tanggal", "y": "Lonjakan"},
        },
    ])

    with st.container(border=True):
        st.markdown(f"**Pita prakiraan & alarm historis — {commodity} · {w_sel} (h = {horizon} mgg, target {int(round((1 - alpha) * 100))}%)**")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 0, "type": "scroll"},
                "grid": {"left": 66, "right": 24, "top": 44, "bottom": 68},
                "dataZoom": [{"type": "inside"}, {"type": "slider", "bottom": 10}],
                "dataset": {"source": chart_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "name": f"Rp/{unit}", "min": "dataMin"},
                "series": series_cfg,
            },
            height=430,
            alt=f"Grafik deret waktu harga aktual, prakiraan titik, pita ketidakpastian, dan ambang lonjakan {commodity.lower()} di {w_sel}",
        )
        st.caption(
            "Garis aktual hanya digambar pada minggu observasi PIHPS nyata (celah menandakan data hilang di sumber asli). "
            "Geser bilah zoom di bawah grafik untuk memeriksa periode lonjakan tertentu."
        )

    c_cov, c_vol = st.columns(2, gap="medium")
    with c_cov:
        with st.container(border=True):
            st.markdown(f"**Cakupan bergulir 13 minggu — {commodity} (9 wilayah)**")
            all_r = stream[
                (stream.model == model_name)
                & (stream.horizon == horizon)
                & (np.isclose(stream.alpha, alpha))
                & stream.y.notna()
            ].copy()
            all_r["hit"] = ((all_r.y >= all_r.lo) & (all_r.y <= all_r.hi)).astype(float)
            piv_cov = (
                all_r.groupby(["target_date", "method"])["hit"].mean().unstack("method").sort_index()
                .rolling(13, min_periods=4).mean().reset_index()
            )
            piv_cov["Tanggal"] = piv_cov["target_date"].dt.strftime("%Y-%m-%d")
            piv_cov["Target"] = round(1.0 - alpha, 3)

            cov_series = []
            for m_name in avail_methods:
                if m_name in piv_cov.columns:
                    cov_series.append({
                        "name": m_name,
                        "type": "line",
                        "symbol": "none",
                        "lineStyle": {"width": 2, "color": METHOD_COLORS.get(m_name, "#0F766E")},
                        "encode": {"x": "Tanggal", "y": m_name},
                    })
            cov_series.append({
                "name": f"Target ({int(round((1 - alpha) * 100))}%)",
                "type": "line",
                "symbol": "none",
                "lineStyle": {"width": 1.4, "type": "dashed", "color": "#64748B"},
                "encode": {"x": "Tanggal", "y": "Target"},
            })
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "legend": {"top": 0, "type": "scroll"},
                    "grid": {"left": 50, "right": 18, "top": 40, "bottom": 30},
                    "dataset": {"source": piv_cov.drop(columns=["target_date"]).round(3)},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "min": 0.4, "max": 1.0},
                    "series": cov_series,
                },
                height=310,
                alt=f"Perbandingan cakupan bergulir 13 minggu antar metode conformal pada {commodity.lower()}",
            )
            st.caption("Split Conformal mudah meleset saat rezim harga berubah; metode adaptif mengembalikan cakupan menuju garis target.")

    with c_vol:
        with st.container(border=True):
            st.markdown(f"**Bukti empiris heteroskedastisitas — {commodity} (S3)**")
            parts = []
            for _, g in raw.groupby("Wilayah"):
                lp = np.log(g.sort_values("t")[price_col].ffill(limit=2))
                parts.append(pd.DataFrame({
                    "vol": lp.diff().rolling(8, min_periods=4).std(),
                    "err": (lp.shift(-1) - lp).abs(),
                }))
            vv = pd.concat(parts).dropna()
            vv = vv[vv.vol >= 0].copy()
            # Gunakan rank agar aman meski banyak nilai volatilitas nol pada komoditas stabil
            vv["Kuintil"] = pd.qcut(
                vv.vol.rank(method="first"),
                5,
                labels=["Q1 Tenang", "Q2", "Q3", "Q4", "Q5 Liar"],
            ).astype(str)
            het_df = vv.groupby("Kuintil", observed=True)["err"].mean().reset_index()
            het_df["Kesalahan"] = (het_df["err"] * 100).round(2)

            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 55, "right": 18, "top": 24, "bottom": 30},
                    "dataset": {"source": het_df[["Kuintil", "Kesalahan"]]},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "|Δ log| (%)"},
                    "series": [
                        {
                            "name": "Rata-rata |Δ log-harga|",
                            "type": "bar",
                            "barWidth": "52%",
                            "itemStyle": {"color": "#0F766E", "borderRadius": [4, 4, 0, 0]},
                            "encode": {"x": "Kuintil", "y": "Kesalahan"},
                        }
                    ],
                },
                height=310,
                alt=f"Grafik rata-rata besar kesalahan perubahan harga {commodity.lower()} dari kuintil tenang hingga liar",
            )
            if aud_row is not None:
                st.caption(
                    f"Elastisitas empiris = **{aud_row.heteroscedasticity_elasticity:.2f}** dan skewness return = "
                    f"**{aud_row.return_skewness:+.2f}**. Pada komoditas bergejolak elastisitas lebih jelas; pada bahan pokok stabil elastisitas otomatis mengecil sehingga pita tetap efisien."
                )

    with st.expander(f"Eksplorasi lanjutan {commodity}: indeks musiman & korelasi antar wilayah", icon=":material/explore:", on_change="rerun") as exp_eda:
        if exp_eda.open:
            e1, e2 = st.columns(2, gap="medium")
            with e1:
                hm = raw.pivot_table(index=raw.t.dt.year, columns=raw.t.dt.month, values=price_col, aggfunc="mean")
                hm = hm.div(hm.mean(axis=1), axis=0).round(2)
                st.markdown(f"**Indeks musiman {commodity.lower()} (relatif rata-rata tahun)**")
                st.dataframe(hm, alt=f"Tabel indeks musiman harga {commodity.lower()} per bulan dan tahun")
            with e2:
                cr = np.log(raw.pivot(index="t", columns="Wilayah", values=price_col)).diff().corr().round(2)
                st.markdown("**Matriks korelasi perubahan log-harga antar 9 wilayah**")
                st.dataframe(cr, alt=f"Matriks korelasi perubahan harga {commodity.lower()} antar 9 wilayah")


# ================================================================== VIEW 4: ASML S2 EVALUATION & ABLATION
elif active_view == "eval":
    st.subheader("Evaluasi ilmiah multi-komoditas & uji ablasi (Skenario S1–S7)", icon=":material/science:")

    # 0. Uji Generalisasi Lintas 5 Komoditas (Hortikultura Bergejolak vs Bahan Pokok Stabil)
    with st.container(border=True):
        st.markdown(f"#### Uji generalisasi lintas 5 komoditas pangan ({model_name} + {primary_method}, h = {horizon} mgg, target {1 - alpha:.0%})")
        st.caption(
            "Menjawab tujuan Skenario S2: menguji apakah metode yang dirancang untuk komoditas bergejolak (Cabai Rawit, Bawang Merah) "
            "tetap terkalibrasi baik pada bahan pokok yang lebih stabil (Minyak Goreng, Gula Pasir, Beras)."
        )
        cross_m = metrics_all[
            (metrics_all.model == model_name)
            & (metrics_all.method == primary_method)
            & (metrics_all.horizon == horizon)
            & (np.isclose(metrics_all.alpha, alpha))
            & (metrics_all.regime == "all")
        ].copy()
        if len(audit_all):
            cross_tbl = audit_all[[
                "commodity", "category", "completeness_pct", "spike_threshold_pct", "n_test_obs_h1"
            ]].merge(
                cross_m[["commodity", "coverage", "width_rel", "winkler", "precision", "recall", "f1", "onset_recall"]],
                on="commodity",
                how="left",
            )
            st.dataframe(
                cross_tbl.round(3).rename(columns={
                    "commodity": "Komoditas",
                    "category": "Karakteristik",
                    "completeness_pct": "Kelengkapan (%)",
                    "spike_threshold_pct": "Ambang (+%)",
                    "n_test_obs_h1": "Obs. uji (h=1)",
                    "coverage": "Cakupan",
                    "width_rel": "Lebar relatif",
                    "winkler": "Winkler",
                    "precision": "Precision",
                    "recall": "Recall",
                    "f1": "F1",
                    "onset_recall": "Onset recall",
                }),
                hide_index=True,
                alt="Perbandingan kinerja Asym-VW-ACI pada 5 komoditas pangan dari hortikultura bergejolak hingga bahan pokok stabil",
            )

    st.markdown(f"### Detail evaluasi komoditas aktif: {commodity}")
    sel = metrics[(metrics.regime == "all") & (metrics.horizon == horizon) & (np.isclose(metrics.alpha, alpha))].copy()
    row_prop = sel[(sel.model == model_name) & (sel.method == primary_method)]
    row_aci = sel[(sel.model == model_name) & (sel.method == "ACI")]
    if len(row_prop) and len(row_aci):
        vp, va = row_prop.iloc[0], row_aci.iloc[0]
        dw = (vp.width_rel / max(va.width_rel, 1e-6) - 1.0) * 100.0
        dwk = (vp.winkler / max(va.winkler, 1e-6) - 1.0) * 100.0
        onset_txt = f", onset recall **{vp.onset_recall:.1%}** (vs ACI {va.onset_recall:.1%})" if pd.notna(vp.onset_recall) and pd.notna(va.onset_recall) else ""
        st.info(
            f"Pada **{commodity} · {model_name}** (h = {horizon} mgg, target {1 - alpha:.0%}): "
            f"**{primary_method}** mencapai cakupan **{vp.coverage:.1%}** (vs ACI {va.coverage:.1%}), "
            f"perubahan lebar rentang **{dw:+.1f}%**, Winkler score **{dwk:+.1f}%**{onset_txt}, "
            f"dengan elastisitas asimetris κ+ = {vp.kappa_hi:.2f} dan κ− = {vp.kappa_lo:.2f}.",
            title="Ringkasan perbandingan inovasi vs ACI standar",
            icon=":material/analytics:",
        )

    # 1. Cakupan per Regime Volatilitas (S3 & S4)
    st.markdown("#### S3 & S4 · Cakupan interval per regime volatilitas (tenang / sedang / liar)")
    rg = metrics[(metrics.regime != "all") & (metrics.horizon == horizon) & (np.isclose(metrics.alpha, alpha))].copy()
    rg_m = rg[rg.model == model_name]
    piv_rg = rg_m.pivot_table(index="method", columns="regime", values="coverage").reindex(columns=["tenang", "sedang", "liar"]).round(3)
    piv_rg["Gap |liar − tenang|"] = (piv_rg["liar"] - piv_rg["tenang"]).abs().round(3)
    piv_rg = piv_rg.reindex([m for m in cfg.get("methods", piv_rg.index.tolist()) if m in piv_rg.index])

    c_rg_chart, c_rg_tbl = st.columns([1.3, 1.0], gap="medium")
    with c_rg_chart:
        with st.container(border=True):
            rg_plot = piv_rg[["tenang", "sedang", "liar"]].T.reset_index().rename(columns={"regime": "Regime"})
            rg_plot["Regime"] = rg_plot["Regime"].str.capitalize()
            rg_series = [
                {
                    "name": col_m,
                    "type": "bar",
                    "itemStyle": {"color": METHOD_COLORS.get(col_m, "#0F766E"), "borderRadius": [4, 4, 0, 0]},
                    "encode": {"x": "Regime", "y": col_m},
                }
                for col_m in piv_rg.index
            ]
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "legend": {"top": 0, "type": "scroll"},
                    "grid": {"left": 48, "right": 16, "top": 40, "bottom": 28},
                    "dataset": {"source": rg_plot},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "min": 0.4, "max": 1.0},
                    "series": rg_series,
                },
                height=310,
                alt=f"Perbandingan cakupan empiris per regime volatilitas pada {commodity.lower()}",
            )
    with c_rg_tbl:
        with st.container(border=True):
            st.markdown(f"**Tabel conditional coverage ({commodity} · {model_name}, target {1 - alpha:.0%})**")
            st.dataframe(
                piv_rg.reset_index().rename(columns={"method": "Metode", "tenang": "Tenang", "sedang": "Sedang", "liar": "Liar"}),
                hide_index=True,
                alt="Tabel cakupan empiris pada tertil volatilitas tenang, sedang, liar beserta selisih gap",
            )
            st.caption("Metode ideal menjaga cakupan dekat target pada ketiga regime dengan gap |liar − tenang| sekecil mungkin.")

    # 2. Kualitas Interval & Kinerja Alarm (S4, S5, S6)
    st.markdown("#### S4, S5 & S6 · Kualitas interval & kinerja peringatan dini")
    al_df = metrics[
        (metrics.model == model_name)
        & (metrics.horizon == horizon)
        & (metrics.regime == "all")
        & metrics.f1.notna()
        & (metrics.alpha.isna() | np.isclose(metrics.alpha.fillna(-1), alpha))
    ].copy()
    show_cols = [
        "method", "coverage", "width_rel", "width_upper_rel", "width_lower_rel",
        "winkler", "precision", "recall", "f1", "onset_recall", "false_alarm_per_year",
    ]
    show_cols = [c for c in show_cols if c in al_df.columns]
    with st.container(border=True):
        st.dataframe(
            al_df[show_cols].round(3).rename(columns={
                "method": "Metode",
                "coverage": "Cakupan",
                "width_rel": "Lebar total",
                "width_upper_rel": "Ekor atas",
                "width_lower_rel": "Ekor bawah",
                "winkler": "Winkler",
                "precision": "Precision",
                "recall": "Recall",
                "f1": "F1",
                "onset_recall": "Onset recall",
                "false_alarm_per_year": "Alarm palsu/th",
            }),
            hide_index=True,
            alt="Tabel perbandingan cakupan interval, lebar asimetris, skor Winkler, dan metrik alarm peringatan dini",
        )

    c_lead, c_sens = st.columns(2, gap="medium")
    with c_lead:
        with st.container(border=True):
            st.markdown("**Lead time peringatan dini lintas horizon (1, 2, 4 minggu)**")
            if len(lead_df):
                st.dataframe(
                    lead_df[lead_df.model == model_name][[
                        "method", "episodes", "detected_episodes", "episode_detection_rate",
                        "avg_lead_weeks_all", "avg_lead_weeks_detected",
                    ]].round(3).rename(columns={
                        "method": "Metode",
                        "episodes": "Episode",
                        "detected_episodes": "Terdeteksi",
                        "episode_detection_rate": "Rasio deteksi",
                        "avg_lead_weeks_all": "Lead rata-rata (mgg)",
                        "avg_lead_weeks_detected": "Lead terdeteksi (mgg)",
                    }),
                    hide_index=True,
                    alt="Tabel lead time rata-rata peringatan dini sebelum episode lonjakan terjadi",
                )
            st.caption("Lead time menunjukkan berapa minggu sebelum awal lonjakan alarm pertama kali menyala.")

    with c_sens:
        with st.container(border=True):
            st.markdown(f"**Sensitivitas ambang lonjakan ({commodity})**")
            if len(sens_df):
                s_sub = sens_df[(sens_df.model == model_name) & (sens_df.horizon == horizon) & (sens_df.method == primary_method)]
                st.dataframe(
                    s_sub[["threshold_pct", "spike_rate", "precision", "recall", "f1"]].round(3).rename(columns={
                        "threshold_pct": "Ambang (+%)",
                        "spike_rate": "Proporsi lonjakan",
                        "precision": "Precision",
                        "recall": "Recall",
                        "f1": "F1",
                    }),
                    hide_index=True,
                    alt="Tabel uji sensitivitas kinerja alarm terhadap variasi ambang lonjakan",
                )

    # 3. Akurasi Titik & Diebold-Mariano (S1 & S2)
    st.markdown("#### S1 & S2 · Akurasi prakiraan titik & uji signifikansi Diebold–Mariano")
    pt_df = metrics[(metrics.method == "Titik") & (metrics.regime == "all") & metrics.MAE.notna()].copy()
    p_left, p_right = st.columns([1.25, 1.0], gap="medium")
    with p_left:
        with st.container(border=True):
            st.markdown(f"**Akurasi titik seluruh model ({commodity}, periode uji)**")
            st.dataframe(
                pt_df[["horizon", "model", "MAE", "RMSE", "MAPE", "MASE", "R2"]].round(3).rename(columns={
                    "horizon": "Horizon (mgg)",
                    "model": "Model",
                }),
                hide_index=True,
                alt="Tabel perbandingan MAE, RMSE, MAPE, MASE, dan R2 seluruh model prakiraan titik",
            )
    with p_right:
        with st.container(border=True):
            st.markdown("**Uji Diebold–Mariano (loss MAE, koreksi HLN)**")
            if len(dm_df):
                dm_show = dm_df.copy()
                dm_show["Signifikan (5%)"] = np.where(dm_show.p_value < 0.05, "Ya", "Tidak")
                st.dataframe(
                    dm_show[["horizon", "comparison", "dm_stat", "p_value", "Signifikan (5%)"]].round(4).rename(columns={
                        "horizon": "h",
                        "comparison": "Perbandingan",
                        "dm_stat": "Statistik DM",
                        "p_value": "p-value",
                    }),
                    hide_index=True,
                    alt="Hasil uji signifikansi statistik Diebold-Mariano antar model prakiraan titik",
                )
            st.caption("Statistik DM negatif berarti model pertama memiliki kesalahan absolut lebih rendah daripada model kedua.")

    # 4. S7 Ablasi & Efisiensi + Unduh CSV Laporan
    st.markdown("#### S7 · Ablasi bandwidth kernel volatilitas & efisiensi komputasi")
    a_left, a_right = st.columns([1.3, 1.0], gap="medium")
    with a_left:
        with st.container(border=True):
            st.markdown(f"**Ablasi parameter τ pada Asym-VW-ACI ({commodity} · {model_name}, h = {horizon})**")
            if len(ablation_df):
                ab_sub = ablation_df[(ablation_df.model == model_name) & (ablation_df.horizon == horizon)]
                st.dataframe(
                    ab_sub[["tau", "coverage", "width_rel", "winkler", "cov_tenang", "cov_liar", "regime_gap"]].round(3).rename(columns={
                        "tau": "τ (bandwidth)",
                        "coverage": "Cakupan",
                        "width_rel": "Lebar",
                        "winkler": "Winkler",
                        "cov_tenang": "Tenang",
                        "cov_liar": "Liar",
                        "regime_gap": "Gap regime",
                    }),
                    hide_index=True,
                    alt="Tabel ablasi bandwidth kernel volatilitas tau terhadap cakupan dan ketajaman interval",
                )
    with a_right:
        with st.container(border=True):
            st.markdown("**Efisiensi komputasi & ekspor laporan**")
            st.dataframe(
                timing[["model", "train_s", "predict_s", "n_param"]].round(2).rename(columns={
                    "model": "Model",
                    "train_s": "Latih (dtk)",
                    "predict_s": "Prediksi (dtk)",
                    "n_param": "Kompleksitas",
                }),
                hide_index=True,
                alt="Tabel perbandingan waktu pelatihan, waktu prediksi, dan jumlah parameter model",
            )
            st.download_button(
                "Unduh tabel metrik lengkap 5 komoditas (CSV)",
                data=metrics_all.to_csv(index=False).encode("utf-8"),
                file_name="metrik_evaluasi_pangan_jatim_asml_s2.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )


# ================================================================== VIEW 5: WORKFLOW & METHODOLOGY
else:
    st.subheader("Alur pengerjaan kelompok & spesifikasi matematis", icon=":material/schema:")

    with st.container(border=True):
        st.markdown("#### Alur sistem end-to-end (5 komoditas PIHPS hingga alarm masyarakat)")
        st.mermaid_chart(
            """
            flowchart LR
                D["Data Panel PIHPS + Cuaca ERA5<br/>5 Komoditas x 9 Kota (2018–2026)"] --> F["22 Fitur Kausal &<br/>Vektor Volatilitas v_t"]
                F --> M1["Baseline: SVR (RBF)"]
                F --> M2["SOTA: TimeMixer (2024)<br/>+ Kovariat Volatilitas & Cuaca"]
                M1 --> C["Asym-VW-ACI<br/>Kernel Volatilitas + Kuantil Asimetris"]
                M2 --> C
                F -. "Bobot kernel w_i" .-> C
                C --> A["Aturan Alarm Adaptif &<br/>Skor Risiko Konformal"]
                A --> U["Dashboard Publik, UMKM,<br/>TPID & Bot Alarm Real-Time"]
            """,
            alt="Diagram alur sistem penelitian multi-komoditas dari data PIHPS melalui SVR dan TimeMixer menuju Asym-VW-ACI dan dashboard peringatan dini",
        )

    m1, m2 = st.columns(2, gap="medium")
    with m1:
        with st.container(border=True):
            st.markdown("#### Formulasi matematis Asym-VW-ACI")
            st.markdown("1. **Vektor status volatilitas kausal** (distandarkan dengan data latih):")
            st.latex(r"\mathbf{v}_t = \big[\,\sigma_{4,t},\; \sigma_{8,t},\; d_{\mathrm{musim},t},\; r_{1,t}\,\big]^\top")
            st.markdown("2. **Bobot kernel kemiripan volatilitas & peluruhan waktu** (Barber dkk., 2023; Guan, 2023):")
            st.latex(r"w_i = \exp\!\left(-\frac{\lVert \mathbf{v}_i - \mathbf{v}_t \rVert_2^2}{\tau}\right)\cdot \rho^{\,t - \mathrm{known}_i}")
            st.markdown("3. **Skor nonkonformitas asimetris ternormalisasi elastisitas:**")
            st.latex(r"s_i^+ = \frac{y_i - \hat{y}_i}{p_i v_i^{\kappa_+}}, \qquad s_i^- = \frac{\hat{y}_i - y_i}{p_i v_i^{\kappa_-}}")
            st.markdown("4. **Pembaruan adaptif dua ekor** (Gibbs & Candès, 2021):")
            st.latex(r"\alpha_{t+1}^+ = \alpha_t^+ + \gamma\!\left(\frac{\alpha}{2} - \mathbf{1}\{y_t > \hat{U}_t\}\right), \quad \alpha_{t+1}^- = \alpha_t^- + \gamma\!\left(\frac{\alpha}{2} - \mathbf{1}\{y_t < \hat{L}_t\}\right)")
            st.markdown("5. **Skor risiko lonjakan konformal terkalibrasi:**")
            st.latex(r"\hat{P}_{\mathrm{conf}}(Y_{t+h} > A_t) = \frac{\sum_i w_i\,\mathbf{1}\{\hat{y}_t + s_i^+ \sigma_t^+ > A_t\} + \tfrac{1}{2}}{\sum_i w_i + 1}")

    with m2:
        with st.container(border=True):
            st.markdown("#### Posisi kebaruan & transparansi multi-komoditas")
            st.markdown(r"""
- **Kebaruan ilmiah (ASML S2):** menggabungkan normalisasi elastisitas asimetris ($\kappa_+, \kappa_-$), kernel volatilitas multivariat ($\mathbf{v}_t$, $\tau = 6{,}0$), dan pembaruan ACI dua ekor ($\alpha_t^+, \alpha_t^-$) untuk menghasilkan interval asimetris sekaligus skor risiko lonjakan konformal pada harga pangan.
- **Uji generalisasi 5 komoditas:**
  - *Hortikultura bergejolak* (**Cabai Rawit** 99,8% lengkap; **Bawang Merah** 98,1% lengkap) memakai ambang lonjakan **+20%** di atas median 8 minggu.
  - *Bahan pokok stabil* (**Minyak Goreng** 71,8%; **Gula Pasir** 60,9%; **Beras** 46,8%) memakai ambang lonjakan **+5%** (karena lonjakan 20% hampir tidak pernah terjadi pada beras) dan dievaluasi **ketat pada minggu observasi PIHPS nyata** tanpa mengimputasi target uji.
- **Kejujuran batas klaim:** komponen pembentuknya berakar dari literatur *non-exchangeable* & *localized conformal prediction*; kontribusi utama proyek adalah sintesis asimetris berbobot volatilitas multivariat, aturan alarm berbasis batas atas, serta validasi empiris lintas komoditas dan regime volatilitas di Jawa Timur.
""")
            st.markdown("#### Referensi inti")
            st.markdown("""
- Wang dkk. (2024). *TimeMixer: Decomposable Multiscale Mixing for Time Series Forecasting*. ICLR 2024.
- Gibbs & Candès (2021). *Adaptive Conformal Inference Under Distribution Shift*. NeurIPS 2021.
- Barber, Candès, Ramdas & Tibshirani (2023). *Conformal Prediction Beyond Exchangeability*. Annals of Statistics.
- Guan (2023). *Localized Conformal Prediction: A Generalized Inference Framework*. Biometrika.
- Zaffran dkk. (2022). *Adaptive Conformal Predictions for Time Series*. ICML 2022.
- Lei dkk. (2018). *Distribution-Free Predictive Inference for Regression*. JASA.
""")
