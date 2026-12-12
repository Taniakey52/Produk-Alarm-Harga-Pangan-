"""
Modul inferensi real-time multi-komoditas, koordinat geografis Jawa Timur,
konektor cuaca Open-Meteo, pembangkit rekomendasi bahasa awam, dan pengirim notifikasi alarm.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False


# Koordinat 9 kota/kabupaten sampel PIHPS Jawa Timur
CITY_COORDS: dict[str, dict[str, Any]] = {
    "Kota Surabaya": {"lat": -7.2575, "lon": 112.7521, "peran": "Pasar konsumsi utama"},
    "Kota Malang": {"lat": -7.9666, "lon": 112.6326, "peran": "Pasar & penyangga hortikultura"},
    "Kota Kediri": {"lat": -7.8480, "lon": 112.0178, "peran": "Sentra produksi & perdagangan"},
    "Kota Blitar": {"lat": -8.0955, "lon": 112.1609, "peran": "Sentra produksi pangan & hortikultura"},
    "Kota Madiun": {"lat": -7.6298, "lon": 111.5239, "peran": "Hub distribusi barat Jatim"},
    "Kota Probolinggo": {"lat": -7.7543, "lon": 113.2159, "peran": "Koridor pantura timur"},
    "Kab. Jember": {"lat": -8.1845, "lon": 113.6681, "peran": "Sentra produksi tapal kuda"},
    "Kab. Banyuwangi": {"lat": -8.2192, "lon": 114.3691, "peran": "Sentra produksi ujung timur"},
    "Kab. Sumenep": {"lat": -7.0083, "lon": 113.8597, "peran": "Pasar kepulauan Madura"},
}

COMMODITY_TIPS: dict[str, dict[str, str]] = {
    "Cabai Rawit": {
        "substitusi": "cabai kering, cabai bubuk, atau pasta cabai olahan",
        "stok_umkm": "1–2 minggu operasional (simpan dingin/kering agar tidak mudah busuk)",
    },
    "Bawang Merah": {
        "substitusi": "bawang merah goreng kemasan atau kombinasi bawang bombai",
        "stok_umkm": "2–3 minggu operasional di ruang kering berventilasi baik",
    },
    "Minyak Goreng": {
        "substitusi": "minyak kemasan curah/Minyakita bersubsidi atau teknik masak rendah minyak",
        "stok_umkm": "2–4 minggu operasional karena daya simpan relatif panjang",
    },
    "Gula Pasir": {
        "substitusi": "gula cair/gula aren sesuai jenis olahan usaha",
        "stok_umkm": "2–4 minggu operasional dalam wadah kedap udara",
    },
    "Beras": {
        "substitusi": "beras SPHP Bulog atau variasi mutu medium yang lebih stabil",
        "stok_umkm": "2–4 minggu operasional di penyimpanan kering bebas hama",
    },
}

EID_DATES = pd.to_datetime([
    "2018-06-15", "2019-06-05", "2020-05-24", "2021-05-13", "2022-05-02",
    "2023-04-22", "2024-04-10", "2025-03-31", "2026-03-20", "2027-03-10",
])

MAJOR_HOLIDAYS = [
    ("Natal & Tahun Baru 2027", pd.Timestamp("2026-12-25")),
    ("Awal Ramadan 1448 H", pd.Timestamp("2027-02-08")),
    ("Idul Fitri 1448 H", pd.Timestamp("2027-03-10")),
    ("Idul Adha 1448 H", pd.Timestamp("2027-05-17")),
]


def fmt_rp(val: float | int) -> str:
    if pd.isna(val):
        return "-"
    return "Rp " + f"{float(val):,.0f}".replace(",", ".")


def next_holiday_context(ref_date: pd.Timestamp) -> tuple[str, int]:
    for name, dt in MAJOR_HOLIDAYS:
        diff = int((dt - ref_date).days)
        if diff >= 0:
            return name, diff
    return "Idul Fitri mendatang", 90


def classify_status(yhat: float, hi: float, ambang: float) -> str:
    if yhat > ambang:
        return "Siaga"
    if hi > ambang:
        return "Waspada"
    return "Aman"


def build_public_guidance(
    commodity: str,
    unit: str,
    wilayah: str,
    status: str,
    p_now: float,
    yhat: float,
    lo: float,
    hi: float,
    ambang: float,
    risk_pct: float,
    horizon: int,
    regime: str,
) -> dict[str, str]:
    """Menghasilkan penjelasan dan rekomendasi aksi dalam bahasa awam per komoditas."""
    pct_change = ((yhat / max(p_now, 1.0)) - 1.0) * 100.0
    arah = "naik" if pct_change >= 1.5 else ("turun" if pct_change <= -1.5 else "relatif stabil")
    tips = COMMODITY_TIPS.get(
        commodity,
        {"substitusi": "bahan alternatif yang lebih stabil", "stok_umkm": "1–2 minggu operasional"},
    )
    comm_low = commodity.lower()

    if status == "Siaga":
        ringkas = (
            f"Peringatan tingkat Siaga untuk {comm_low} di {wilayah}. Prakiraan utama ({fmt_rp(yhat)}/{unit}) sudah melampaui "
            f"ambang lonjakan ({fmt_rp(ambang)}/{unit}) untuk {horizon} minggu ke depan, dengan skor risiko {risk_pct:.0f}%."
        )
        warga = (
            f"Harga {comm_low} berpeluang kuat meningkat ke kisaran {fmt_rp(yhat)}–{fmt_rp(hi)}/{unit}. "
            f"Pertimbangkan membeli kebutuhan rumah tangga lebih awal secukupnya atau menyiapkan alternatif seperti {tips['substitusi']}."
        )
        umkm = (
            f"Amankan stok {comm_low} untuk {tips['stok_umkm']} sebelum harga menembus batas atas. "
            "Evaluasi porsi biaya bahan baku dan hindari kontrak harga tetap jangka pendek tanpa cadangan margin."
        )
        tpid = (
            f"Prioritaskan pemantauan stok dan distribusi antardaerah {comm_low} menuju {wilayah}. "
            "Pertimbangkan gelar pasar murah, penyaluran pasokan Bulog/BUMD, atau operasi pasar terarah apabila tren harian terus menanjak."
        )
    elif status == "Waspada":
        ringkas = (
            f"Status Waspada untuk {comm_low} di {wilayah}. Prakiraan utama ({fmt_rp(yhat)}/{unit}) cenderung {arah}, namun batas atas "
            f"rentang risiko ({fmt_rp(hi)}/{unit}) telah melewati ambang lonjakan ({fmt_rp(ambang)}/{unit}) saat pasar berfase {regime.lower()}."
        )
        warga = (
            f"Harga {comm_low} masih mungkin bertahan di sekitar {fmt_rp(lo)}–{fmt_rp(yhat)}/{unit}, tetapi terdapat peluang {risk_pct:.0f}% "
            "kenaikan mendadak bila pasokan terganggu cuaca atau permintaan meningkat. Pantau harga pasar 2–3 hari ke depan."
        )
        umkm = (
            f"Belum perlu panic buying, namun siapkan cadangan {comm_low} secara bertahap dan pantau harga grosir. "
            "Gunakan kalkulator dampak biaya di bawah untuk menyiapkan dana cadangan skenario batas atas."
        )
        tpid = (
            f"Lakukan pengecekan pasokan sentra pemasok dan kelancaran logistik {comm_low} menuju {wilayah}. "
            "Status Waspada memberi waktu antisipasi lebih awal (lead time) sebelum lonjakan meluas."
        )
    else:
        ringkas = (
            f"Kondisi {comm_low} relatif Aman di {wilayah}. Seluruh rentang prakiraan ({fmt_rp(lo)}–{fmt_rp(hi)}/{unit}) "
            f"untuk {horizon} minggu ke depan masih berada di bawah ambang lonjakan ({fmt_rp(ambang)}/{unit})."
        )
        warga = (
            f"Harga {comm_low} diperkirakan bergerak wajar di kisaran {fmt_rp(lo)}–{fmt_rp(hi)}/{unit} dengan risiko lonjakan rendah ({risk_pct:.0f}%). "
            "Belanja dapat dilakukan seperti biasa tanpa perlu menyetok berlebih."
        )
        umkm = (
            f"Pengadaan {comm_low} dapat mengikuti jadwal rutin. Manfaatkan stabilitas harga untuk menjaga efisiensi persediaan."
        )
        tpid = (
            f"Tidak diperlukan intervensi pasar mendesak untuk {comm_low} di {wilayah}. Lanjutkan pencatatan harga rutin."
        )

    return {
        "ringkasan": ringkas,
        "masyarakat": warga,
        "umkm": umkm,
        "tpid": tpid,
    }


def _wquantile(s: np.ndarray, w: np.ndarray, level: float) -> float:
    if len(s) == 0:
        return 0.0
    level = float(np.clip(level, 0.01, 0.995))
    o = np.argsort(s)
    s, w = s[o], w[o]
    c = np.cumsum(w) / (w.sum() + 1.0)
    k = int(np.searchsorted(c, level, side="left"))
    if k < len(s):
        return float(s[k])
    return float(s[-1] * max(1.0, level / max(c[-1], 1e-9)))


def _gelu_np(x: np.ndarray) -> np.ndarray:
    from scipy.special import erf
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def _layernorm_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def _avg_pool1d_np(x_tc: np.ndarray, k: int, stride: int = 1, pad_rep: int = 0) -> np.ndarray:
    """Average pooling 1D pada array (T, C) sepanjang sumbu waktu T."""
    if pad_rep > 0:
        x_tc = np.vstack([
            np.repeat(x_tc[:1], pad_rep, axis=0),
            x_tc,
            np.repeat(x_tc[-1:], pad_rep, axis=0),
        ])
    T, C = x_tc.shape
    out_len = (T - k) // stride + 1
    out = np.empty((out_len, C), dtype=np.float32)
    for i in range(out_len):
        s = i * stride
        out[i] = x_tc[s : s + k].mean(axis=0)
    return out


def _run_timemixer_ensemble(tm: dict[str, Any], ch: np.ndarray) -> np.ndarray | None:
    """
    Inferensi maju TimeMixerLite murni berbasis NumPy/SciPy (identik secara numerik dengan PyTorch,
    tanpa memerlukan pustaka torch di lingkungan deployment cloud ber-RAM terbatas).
    """
    x_in = np.nan_to_num(ch, nan=0.0).astype(np.float32)  # (L, C)
    outs = []
    for sd in tm["states"]:
        # Embed: (L, C) @ (C, d) + (d,)
        x0 = x_in @ sd["embed.weight"].T + sd["embed.bias"]
        n_scales = sum(1 for k in sd if k.startswith("heads.") and k.endswith(".weight"))
        xs = [x0]
        for _ in range(n_scales - 1):
            xs.append(_avg_pool1d_np(xs[-1], k=2, stride=2))

        n_blocks = len({int(k.split(".")[1]) for k in sd if k.startswith("blocks.")})
        for b_idx in range(n_blocks):
            pfx = f"blocks.{b_idx}"
            # Decomp (k=5, replicate pad=2)
            se, tr = [], []
            for x in xs:
                t_part = _avg_pool1d_np(x, k=5, stride=1, pad_rep=2)
                se.append(x - t_part)
                tr.append(t_part)
            # Bottom-up seasonal mixing
            for i in range(n_scales - 1):
                w0, b0 = sd[f"{pfx}.down.{i}.f.0.weight"], sd[f"{pfx}.down.{i}.f.0.bias"]
                w2, b2 = sd[f"{pfx}.down.{i}.f.2.weight"], sd[f"{pfx}.down.{i}.f.2.bias"]
                h = _gelu_np(se[i].T @ w0.T + b0)
                se[i + 1] = se[i + 1] + (h @ w2.T + b2).T
            # Top-down trend mixing
            for i in range(n_scales - 2, -1, -1):
                w0, b0 = sd[f"{pfx}.up.{i}.f.0.weight"], sd[f"{pfx}.up.{i}.f.0.bias"]
                w2, b2 = sd[f"{pfx}.up.{i}.f.2.weight"], sd[f"{pfx}.up.{i}.f.2.bias"]
                h = _gelu_np(tr[i + 1].T @ w0.T + b0)
                tr[i] = tr[i] + (h @ w2.T + b2).T
            # Residual + FFN (LayerNorm -> Linear -> GELU -> Linear)
            new_xs = []
            for i, x in enumerate(xs):
                z = se[i] + tr[i]
                z = _layernorm_np(z, sd[f"{pfx}.ffn.{i}.0.weight"], sd[f"{pfx}.ffn.{i}.0.bias"])
                z = _gelu_np(z @ sd[f"{pfx}.ffn.{i}.1.weight"].T + sd[f"{pfx}.ffn.{i}.1.bias"])
                z = z @ sd[f"{pfx}.ffn.{i}.4.weight"].T + sd[f"{pfx}.ffn.{i}.4.bias"]
                new_xs.append(x + z)
            xs = new_xs

        # Future multipredictor heads
        pred_h = np.zeros(int(tm["H"]), dtype=np.float32)
        for i, z in enumerate(xs):
            pred_h += z.reshape(-1) @ sd[f"heads.{i}.weight"].T + sd[f"heads.{i}.bias"]
        outs.append((pred_h / n_scales) * np.asarray(tm["ysd"], dtype=np.float32))
    return np.mean(outs, axis=0)


def load_live_bundle(bundle_path: Path) -> dict[str, Any] | None:
    if not bundle_path.exists():
        return None
    with open(bundle_path, "rb") as f:
        return pickle.load(f)


def run_live_inference(
    bundle: dict[str, Any],
    raw_df: pd.DataFrame,
    commodity: str,
    wilayah: str,
    new_price: float,
    new_companion_price: float,
    new_date: pd.Timestamp,
    model_name: str = "TimeMixer",
    spike_mult: float | None = None,
    new_rain_7d_mm: float | None = None,
) -> pd.DataFrame:
    """
    Menjalankan inferensi live (tanpa latih ulang) untuk komoditas terpilih ketika masuk harga & curah hujan terbaru.
    Mengembalikan tabel prakiraan h=1, 2, 4 minggu beserta interval Asym-VW-ACI & skor risiko konformal.
    """
    cb = bundle["commodities"][commodity]
    spec = cb["spec"]
    col = spec["col"]
    comp_col = spec["companion_col"]
    vol_floor = float(spec.get("vol_floor", 0.01))
    s_mult = float(spike_mult if spike_mult is not None else spec["spike_mult"])

    g = raw_df[raw_df.Wilayah == wilayah].sort_values("t").copy()
    last_dt = g.t.max()
    if new_date <= last_dt:
        g = g.iloc[:-1].copy()

    has_rain = "curah_hujan_mm" in g.columns
    default_rain = float(g["curah_hujan_mm"].dropna().iloc[-1]) if has_rain and g["curah_hujan_mm"].notna().any() else 35.0
    rain_now = float(new_rain_7d_mm) if new_rain_7d_mm is not None else default_rain
    prev_3w_rain = float(g["curah_hujan_mm"].fillna(0.0).tail(3).sum()) if has_rain else 3.0 * rain_now
    rain_4w_now = prev_3w_rain + rain_now
    rain_heavy_now = float(min(7, int(rain_now // 25)))

    keep_cols = ["Wilayah", "t", col, comp_col]
    new_dict: dict[str, Any] = {
        "Wilayah": wilayah,
        "t": new_date,
        col: float(new_price),
        comp_col: float(new_companion_price),
    }
    if has_rain:
        for rc in ("curah_hujan_mm", "hujan_4mgg_mm", "hari_hujan_lebat"):
            if rc in g.columns:
                keep_cols.append(rc)
        new_dict["curah_hujan_mm"] = rain_now
        new_dict["hujan_4mgg_mm"] = rain_4w_now
        new_dict["hari_hujan_lebat"] = rain_heavy_now

    g = pd.concat([g[keep_cols], pd.DataFrame([new_dict])], ignore_index=True)

    p = g[col].ffill()
    b = g[comp_col].ffill()
    lp, lb = np.log(p), np.log(b)
    med8 = p.rolling(8, min_periods=4).median()
    ambang_now = float(s_mult * med8.iloc[-1])

    dl = lp.diff()
    vol4 = dl.rolling(4, min_periods=3).std()
    vol8 = dl.rolling(8, min_periods=4).std()
    v_now = float(max(vol8.iloc[-1], vol_floor))
    gap_med = lp - np.log(med8)

    if has_rain:
        rain_1w = np.log1p(g["curah_hujan_mm"].fillna(0.0).clip(lower=0.0))
        rain_4w = np.log1p(g["hujan_4mgg_mm"].fillna(0.0).clip(lower=0.0)) if "hujan_4mgg_mm" in g.columns else rain_1w
        rain_heavy = g["hari_hujan_lebat"].fillna(0.0).astype(float) if "hari_hujan_lebat" in g.columns else pd.Series(0.0, index=g.index)
    else:
        rain_1w = pd.Series(float(np.log1p(max(rain_now, 0.0))), index=g.index)
        rain_4w = pd.Series(float(np.log1p(max(rain_4w_now, 0.0))), index=g.index)
        rain_heavy = pd.Series(rain_heavy_now, index=g.index)

    woy_int = g["t"].dt.isocalendar().week.astype(int)
    seas_med = p.groupby(woy_int).transform(lambda s: s.shift(1).expanding().median()).fillna(med8)
    dev_musim = np.log(p / seas_med)

    woy = woy_int.astype(float).values
    sin_w = np.sin(2 * np.pi * woy / 52.18)
    cos_w = np.cos(2 * np.pi * woy / 52.18)
    eid_w = np.array([np.clip(x[np.abs(x).argmin()], -8, 8) for x in ((t - EID_DATES).days.values / 7 for t in g["t"])])
    pre_eid = float((eid_w[-1] < 0) and (eid_w[-1] >= -6))

    r1_now = float(lp.iloc[-1] - lp.iloc[-2])
    r4_now = float(lp.iloc[-1] - lp.iloc[-5])
    feat_vec = {
        "r1": r1_now,
        "r2": float(lp.iloc[-1] - lp.iloc[-3]),
        "r3": float(lp.iloc[-1] - lp.iloc[-4]),
        "r4": r4_now,
        "r8": float(lp.iloc[-1] - lp.iloc[-9]),
        "r12": float(lp.iloc[-1] - lp.iloc[-13]),
        "gap_med": float(gap_med.iloc[-1]),
        "dev_musim": float(dev_musim.iloc[-1]),
        "vol4": float(vol4.iloc[-1]),
        "vol8": float(vol8.iloc[-1]),
        "b1": float(lb.iloc[-1] - lb.iloc[-2]),
        "b4": float(lb.iloc[-1] - lb.iloc[-5]),
        "b_gap": float(lb.iloc[-1] - lp.iloc[-1]),
        "prov_r1": r1_now,
        "prov_r4": r4_now,
        "rain_1w": float(rain_1w.iloc[-1]),
        "rain_4w": float(rain_4w.iloc[-1]),
        "rain_heavy": float(rain_heavy.iloc[-1]),
        "sin_w": float(sin_w[-1]),
        "cos_w": float(cos_w[-1]),
        "eid_w": float(eid_w[-1]),
        "pre_eid": pre_eid,
    }

    v_mean = cb["vol_mean"]
    v_std = cb["vol_std"]
    z_v = np.clip(
        np.array([(feat_vec[c] - v_mean[c]) / max(v_std[c], 1e-6) for c in bundle["vol_cols"]], dtype=np.float32),
        -6.0,
        6.0,
    )

    pred_log_ret = {}
    mean_out = None
    if model_name == "TimeMixer" and cb.get("tm_artifacts"):
        tm = cb["tm_artifacts"]
        L = int(tm["L"])
        if int(tm["C"]) == 10:
            ch = np.column_stack([
                lp.values[-L:], lb.values[-L:],
                vol4.fillna(vol_floor).values[-L:], vol8.fillna(vol_floor).values[-L:], gap_med.fillna(0.0).values[-L:],
                rain_1w.fillna(0.0).values[-L:] / 6.0, rain_4w.fillna(0.0).values[-L:] / 6.0,
                sin_w[-L:], cos_w[-L:], eid_w[-L:] / 8.0,
            ]).astype(np.float32)
        else:
            ch = np.column_stack([
                lp.values[-L:], lb.values[-L:],
                vol4.fillna(vol_floor).values[-L:], vol8.fillna(vol_floor).values[-L:], gap_med.fillna(0.0).values[-L:],
                sin_w[-L:], cos_w[-L:], eid_w[-L:] / 8.0,
            ]).astype(np.float32)
        ch[:, 0] -= ch[-1, 0]
        ch[:, 1] -= ch[-1, 1]
        mean_out = _run_timemixer_ensemble(tm, ch)

    if mean_out is not None:
        for h in bundle["horizons"]:
            pred_log_ret[h] = float(mean_out[h - 1])
    else:
        model_name = "SVR"
        x_df = pd.DataFrame([[feat_vec[c] for c in bundle["feats"]]], columns=bundle["feats"])
        for h in bundle["horizons"]:
            art = cb["svr_artifacts"][h]
            pred_log_ret[h] = float(art["model"].predict(art["scaler"].transform(x_df))[0])

    inv_reg = {v: k for k, v in cb["reg_map"].items()}
    r_id = inv_reg.get(wilayah, 0)

    results = []
    for h in bundle["horizons"]:
        yhat = float(new_price * np.exp(pred_log_ret[h]))
        st = cb["conformal_states"][(model_name, h)]
        dist2 = np.sum((st["lib_V"] - z_v) ** 2, axis=1)
        age = np.maximum((st["last_t"] + 1) - st["lib_known"], 0)
        w = (st["rho"] ** age) * np.exp(-dist2 / st["tau"])

        sig_hi = new_price * (v_now ** st["kp_hi"])
        sig_lo = new_price * (v_now ** st["kp_lo"])
        q_hi = _wquantile(st["lib_sn_hi"], w, 1.0 - float(st["a_hi"][r_id]))
        q_lo = _wquantile(st["lib_sn_lo"], w, 1.0 - float(st["a_lo"][r_id]))

        hi = float(yhat + max(q_hi, 0.0) * sig_hi)
        lo = float(max(yhat - max(q_lo, 0.0) * sig_lo, 0.30 * new_price))
        sim_y = yhat + st["lib_sn_hi"] * sig_hi
        risk = float((np.sum(w * (sim_y > ambang_now)) + 0.5) / (np.sum(w) + 1.0))

        status = classify_status(yhat, hi, ambang_now)
        results.append({
            "Komoditas": commodity,
            "Satuan": spec["unit"],
            "Horizon": f"{h} minggu",
            "horizon_num": h,
            "Tanggal target": (new_date + pd.Timedelta(weeks=h)).strftime("%d %b %Y"),
            "Harga sekarang": new_price,
            "Prakiraan": yhat,
            "Batas bawah": lo,
            "Batas atas": hi,
            "Ambang lonjakan": ambang_now,
            "Risiko lonjakan (%)": round(risk * 100.0, 1),
            "Status": status,
            "Volatilitas 8 mgg": round(v_now, 4),
        })
    return pd.DataFrame(results)


def fetch_open_meteo_forecast(wilayah: str, timeout: int = 5) -> dict[str, Any]:
    """Mengambil prakiraan curah hujan 7 hari ke depan dari Open-Meteo (gratis, tanpa API key)."""
    coord = CITY_COORDS.get(wilayah)
    if not coord or not HAS_REQUESTS:
        return {"ok": False, "error": "Koordinat atau pustaka requests tidak tersedia."}
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={coord['lat']}&longitude={coord['lon']}"
        "&daily=precipitation_sum,temperature_2m_max&timezone=Asia%2FJakarta"
    )
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        daily = data.get("daily", {})
        df_w = pd.DataFrame({
            "Tanggal": daily.get("time", []),
            "Curah hujan (mm)": daily.get("precipitation_sum", []),
            "Suhu maks (C)": daily.get("temperature_2m_max", []),
        })
        return {"ok": True, "data": df_w, "total_rain_7d": float(df_w["Curah hujan (mm)"].sum())}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def build_alert_webhook_payload(
    commodity: str,
    unit: str,
    wilayah: str,
    status: str,
    ref_date: str,
    horizon: int,
    p_now: float,
    yhat: float,
    lo: float,
    hi: float,
    ambang: float,
    risk_pct: float,
) -> dict[str, Any]:
    """Membangun payload JSON terstruktur siap kirim ke Telegram Bot / WhatsApp Gateway / Webhook TPID."""
    return {
        "system": "EWS-Pangan-Jatim-ASML-S2",
        "method": "TimeMixer + Asym-VW-ACI",
        "generated_at": ref_date,
        "commodity": commodity,
        "unit": unit,
        "region": wilayah,
        "alert_level": status.upper(),
        "horizon_weeks": horizon,
        "metrics": {
            "current_price_idr": int(round(p_now)),
            "point_forecast_idr": int(round(yhat)),
            "interval_lower_idr": int(round(lo)),
            "interval_upper_idr": int(round(hi)),
            "spike_threshold_idr": int(round(ambang)),
            "conformal_spike_risk_pct": round(risk_pct, 1),
        },
        "message_id": (
            f"[{status.upper()}] {commodity} — {wilayah} (H+{horizon} minggu): "
            f"kisaran {fmt_rp(lo)} - {fmt_rp(hi)}/{unit}, ambang lonjakan {fmt_rp(ambang)}/{unit} "
            f"(risiko konformal {risk_pct:.0f}%)."
        ),
    }


def send_telegram_alert(bot_token: str, chat_id: str, text: str, timeout: int = 8) -> dict[str, Any]:
    """Mengirim pesan notifikasi ke Telegram Bot API."""
    if not HAS_REQUESTS:
        return {"ok": False, "error": "Pustaka requests belum terpasang."}
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    try:
        resp = requests.post(url, json={"chat_id": chat_id, "text": text}, timeout=timeout)
        resp.raise_for_status()
        return {"ok": True, "response": resp.json()}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
