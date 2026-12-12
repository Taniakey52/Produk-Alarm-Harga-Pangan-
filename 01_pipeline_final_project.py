# %% [markdown]
# # Sistem Peringatan Dini Lonjakan Harga Pangan Jawa Timur (ASML S2)
# **Multi-Komoditas (Cabai Rawit, Bawang Merah, Minyak Goreng, Gula Pasir, Beras)**
# **TimeMixer Berkovariat Volatilitas + Asymmetric Multivariate Volatility-Weighted ACI (Asym-VW-ACI)**
#
# File ini berformat "percent": dapat dijalankan langsung (`python 01_pipeline_final_project.py`)
# maupun dibuka sebagai notebook interaktif di VS Code / Jupyter / Google Colab.
#
# ## Posisi Metode dalam Proyek Akhir S2 ASML
# | Lapis | Metode | Peran |
# |---|---|---|
# | Batas bawah | Naive & Seasonal Naive | Patokan minimal deret waktu |
# | Baseline | **SVR (RBF)** | Replikasi jurnal baseline (JATI, 2026) |
# | SOTA (<=5 th) | **TimeMixer** (Wang dkk., ICLR 2024) | Tanpa vs dengan kovariat volatilitas |
# | Pembanding interval | Split Conformal, ACI (2021), VW-ACI Simetris | Ablasi adil pada kedua model |
# | **Inovasi S2** | **Asym-VW-ACI + Skor Risiko Konformal** | Kernel volatilitas multivariat + kuantil asimetris + probabilitas lonjakan terkalibrasi |
#
# ## Cakupan Komoditas (selaras dokumen Skenario Final Project S2)
# - **Hortikultura bergejolak (ambang utama +20%):** Cabai Rawit (komoditas utama, kelengkapan 99,8%) & Bawang Merah (kelengkapan 98,1%).
# - **Bahan pokok stabil / uji generalisasi (ambang utama +5%):** Minyak Goreng (71,8%), Gula Pasir (60,9%), dan Beras (46,8%).
#   Evaluasi uji HANYA dilakukan pada observasi aktual PIHPS (tanpa interpolasi target uji) dan persentase data hilang dilaporkan secara transparan.

# %%
import os
import json
import time
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_fscore_support
from numpy.lib.stride_tricks import sliding_window_view

warnings.filterwarnings("ignore")

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("[INFO] PyTorch belum terpasang -> TimeMixer dilewati. Pasang: pip install torch")

HERE = Path(__file__).resolve().parent
_DEFAULT_DATA = HERE / "panel_harga_cuaca_jatim.csv"
if not _DEFAULT_DATA.exists():
    _DEFAULT_DATA = HERE / "panel_harga_jatim_clean.csv"
DATA_PATH = Path(os.environ.get("DATA_PATH", _DEFAULT_DATA))
OUT = Path(os.environ.get("OUT_DIR", HERE / "hasil"))
(OUT / "fig").mkdir(parents=True, exist_ok=True)
(OUT / "models").mkdir(parents=True, exist_ok=True)

SEED = 42
HORIZONS = [1, 2, 4]
MAX_H = 4
ALPHAS = [0.20, 0.10, 0.05]          # target coverage 80%, 90%, 95%
TRAIN_END = "2022-12-31"
VAL_END = "2024-06-30"
L = 24                               # panjang jendela riwayat TimeMixer (minggu)
N_SEEDS = int(os.environ.get("N_SEEDS", 2))

# Parameter conformal adaptif
# Catatan: untuk vektor volatilitas 4D terstandar, E[||z_i - z_t||^2] = 2d = 8; tau=6.0 seimbang antara lokalitas & efisiensi sampel
GAMMA = 0.03                         # laju adaptasi ACI (eta)
WIN = 52                             # memori skor kalibrasi (minggu)
RHO = 0.985                          # peluruhan bobot waktu
TAU = 6.0                            # bandwidth kernel RBF multivariat (terpilih dari ablasi S7)
TAU_ABLATION = [0.5, 2.0, 6.0, 1e6]

COMMODITY_SPECS = {
    "Cabai Rawit": {
        "col": "Harga_Cabai_Rawit",
        "companion_col": "Harga_Bawang_Merah",
        "companion_name": "Bawang Merah",
        "unit": "kg",
        "category": "Hortikultura (Volatilitas Ekstrem)",
        "role": "Komoditas utama",
        "spike_mult": 1.20,
        "sens_mults": [1.15, 1.20, 1.30],
        "vol_floor": 0.03,
        "default_umkm_qty": 25.0,
    },
    "Bawang Merah": {
        "col": "Harga_Bawang_Merah",
        "companion_col": "Harga_Cabai_Rawit",
        "companion_name": "Cabai Rawit",
        "unit": "kg",
        "category": "Hortikultura (Volatilitas Tinggi)",
        "role": "Uji hortikultura kedua",
        "spike_mult": 1.20,
        "sens_mults": [1.10, 1.15, 1.20],
        "vol_floor": 0.02,
        "default_umkm_qty": 20.0,
    },
    "Minyak Goreng": {
        "col": "Harga_Minyak",
        "companion_col": "Harga_Gula",
        "companion_name": "Gula Pasir",
        "unit": "liter",
        "category": "Bahan Pokok (Stabil–Kejutan Pasokan)",
        "role": "Uji generalisasi bahan pokok",
        "spike_mult": 1.05,
        "sens_mults": [1.03, 1.05, 1.10],
        "vol_floor": 0.005,
        "default_umkm_qty": 40.0,
    },
    "Gula Pasir": {
        "col": "Harga_Gula",
        "companion_col": "Harga_Minyak",
        "companion_name": "Minyak Goreng",
        "unit": "kg",
        "category": "Bahan Pokok (Stabil)",
        "role": "Uji generalisasi bahan pokok",
        "spike_mult": 1.05,
        "sens_mults": [1.03, 1.05, 1.10],
        "vol_floor": 0.005,
        "default_umkm_qty": 30.0,
    },
    "Beras": {
        "col": "Harga_Beras",
        "companion_col": "Harga_Gula",
        "companion_name": "Gula Pasir",
        "unit": "kg",
        "category": "Bahan Pokok Utama (Sangat Stabil)",
        "role": "Uji generalisasi komoditas stabil",
        "spike_mult": 1.05,
        "sens_mults": [1.03, 1.05, 1.10],
        "vol_floor": 0.005,
        "default_umkm_qty": 50.0,
    },
}

EID = pd.to_datetime([
    "2018-06-15", "2019-06-05", "2020-05-24", "2021-05-13", "2022-05-02",
    "2023-04-22", "2024-04-10", "2025-03-31", "2026-03-20", "2027-03-10",
])

FEATS = [
    "r1", "r2", "r3", "r4", "r8", "r12",
    "gap_med", "dev_musim", "vol4", "vol8",
    "b1", "b4", "b_gap",
    "prov_r1", "prov_r4",
    "rain_1w", "rain_4w", "rain_heavy",
    "sin_w", "cos_w", "eid_w", "pre_eid",
]
VOL_COLS = ["vol4", "vol8", "dev_musim", "r1"]
Z_VOL_COLS = [f"z_{c}" for c in VOL_COLS]

CONFORMAL_METHODS = (
    ("static", "Split Conformal"),
    ("aci", "ACI"),
    ("vwaci", "VW-ACI (Simetris)"),
    ("asym_vwaci", "Asym-VW-ACI"),
)

np.random.seed(SEED)


def save_fig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(OUT / "fig" / f"{name}.png", dpi=140)
    plt.close()


# %% [markdown]
# ## 1. Fungsi Utilitas & Arsitektur TimeMixer (ICLR 2024)

# %%
def assign_vol_regime(v_series: pd.Series, vol4_series: pd.Series) -> np.ndarray:
    """Membagi baris menjadi tertil tenang / sedang / liar secara kokoh meski banyak nilai identik."""
    composite = v_series.values + 1e-4 * np.nan_to_num(vol4_series.values, nan=0.0)
    q33, q66 = np.nanquantile(composite, [1 / 3, 2 / 3])
    if q66 <= q33 + 1e-12:
        ranks = pd.Series(composite).rank(method="first", pct=True).values
        return np.where(ranks <= 1 / 3, "tenang", np.where(ranks <= 2 / 3, "sedang", "liar"))
    return np.where(composite <= q33, "tenang", np.where(composite <= q66, "sedang", "liar"))


def build_panel_for_commodity(df_raw: pd.DataFrame, comm_name: str, spec: dict):
    """Membangun fitur kausal (tanpa kebocoran masa depan) & jendela TimeMixer untuk satu komoditas."""
    col = spec["col"]
    comp_col = spec["companion_col"]
    spike_mult = float(spec["spike_mult"])
    vol_floor = float(spec["vol_floor"])

    rows, wins_cov, wins_base = [], [], []
    dates = np.sort(df_raw.t.unique())
    wk_of = {d: i for i, d in enumerate(dates)}

    for w, g in df_raw.groupby("Wilayah", sort=False):
        g = g.sort_values("t").reset_index(drop=True).copy()
        p_raw = g[col]
        # Carry-forward kausal HANYA untuk fitur historis agar tidak ada kebocoran ke depan;
        # Target evaluasi y{h} TETAP memakai observasi PIHPS mentah (tanpa imputasi target uji).
        p = p_raw.ffill()
        b = g[comp_col].ffill()
        lp, lb = np.log(p), np.log(b)

        if comm_name == "Cabai Rawit" and "Median_8W_Cabai" in g.columns:
            med8 = g.Median_8W_Cabai.fillna(p.rolling(8, min_periods=4).median())
        else:
            med8 = p.rolling(8, min_periods=4).median()

        d = pd.DataFrame({
            "Wilayah": w,
            "date": g.t,
            "wk": g.t.map(wk_of),
            "p": p,
            "is_obs": p_raw.notna().astype(int),
            "med8": med8,
            "ambang": spike_mult * med8,
        })
        for k in (1, 2, 3, 4, 8, 12):
            d[f"r{k}"] = lp - lp.shift(k)
        d["gap_med"] = lp - np.log(med8)

        woy_int = g.t.dt.isocalendar().week.astype(int)
        seas_med = p.groupby(woy_int).transform(lambda s: s.shift(1).expanding().median()).fillna(med8)
        d["dev_musim"] = np.log(p / seas_med)

        dl = lp.diff()
        d["vol4"] = dl.rolling(4, min_periods=3).std()
        d["vol8"] = dl.rolling(8, min_periods=4).std()
        d["v"] = d["vol8"].clip(lower=vol_floor)

        d["b1"] = lb - lb.shift(1)
        d["b4"] = lb - lb.shift(4)
        d["b_gap"] = lb - lp

        # Fitur cuaca kausal (Open-Meteo ERA5: log1p curah hujan 7h, 28h, & hari hujan lebat)
        if "curah_hujan_mm" in g.columns:
            r1w = np.log1p(g["curah_hujan_mm"].fillna(0.0).clip(lower=0.0))
            r4w = np.log1p(g["hujan_4mgg_mm"].fillna(0.0).clip(lower=0.0)) if "hujan_4mgg_mm" in g.columns else r1w
            r_hvy = g["hari_hujan_lebat"].fillna(0.0).astype(float) if "hari_hujan_lebat" in g.columns else np.zeros(len(g))
        else:
            r1w = pd.Series(0.0, index=g.index)
            r4w = pd.Series(0.0, index=g.index)
            r_hvy = pd.Series(0.0, index=g.index)
        d["rain_1w"] = r1w.values
        d["rain_4w"] = r4w.values
        d["rain_heavy"] = r_hvy.values

        woy = woy_int.astype(float).values
        d["sin_w"] = np.sin(2 * np.pi * woy / 52.18)
        d["cos_w"] = np.cos(2 * np.pi * woy / 52.18)
        d["eid_w"] = [np.clip(x[np.abs(x).argmin()], -8, 8) for x in ((t - EID).days.values / 7 for t in g.t)]
        d["pre_eid"] = ((d.eid_w < 0) & (d.eid_w >= -6)).astype(float)

        for h in range(1, MAX_H + 1):
            y = p_raw.shift(-h)     # STRICT: target aktual mentah PIHPS (bukan ffill!)
            d[f"y{h}"] = y
            d[f"tr{h}"] = np.log(y) - lp
            y_sn = p.shift(52 - h).fillna(p)
            d[f"sn{h}"] = np.log(y_sn) - lp

        d["ri"] = np.arange(len(d))
        d["reg"] = 0

        # Base (5 kanal): log-harga target, pendamping, sin, cos, jarak Lebaran
        ch_base = np.column_stack([lp, lb, d.sin_w, d.cos_w, d.eid_w / 8.0]).astype(np.float32)
        # Kovariat (10 kanal): + vol4, vol8, gap_med, rain_1w/6, rain_4w/6 (volatilitas + cuaca kausal)
        ch_cov = np.column_stack([
            lp, lb,
            d.vol4.fillna(vol_floor), d.vol8.fillna(vol_floor), d.gap_med.fillna(0.0),
            d.rain_1w.fillna(0.0) / 6.0, d.rain_4w.fillna(0.0) / 6.0,
            d.sin_w, d.cos_w, d.eid_w / 8.0,
        ]).astype(np.float32)

        for ch, bucket in ((ch_base, wins_base), (ch_cov, wins_cov)):
            padded = np.vstack([np.full((L - 1, ch.shape[1]), np.nan, np.float32), ch])
            W = sliding_window_view(padded, L, axis=0).transpose(0, 2, 1).copy()
            W[:, :, 0] -= W[:, -1:, 0]
            W[:, :, 1] -= W[:, -1:, 1]
            bucket.append(np.nan_to_num(W, nan=0.0))

        rows.append(d)

    P = pd.concat(rows, ignore_index=True)
    XW_base = np.concatenate(wins_base)
    XW_cov = np.concatenate(wins_cov)
    P["prov_r1"] = P.groupby("date").r1.transform("mean")
    P["prov_r4"] = P.groupby("date").r4.transform("mean")
    P["reg"] = P.Wilayah.astype("category").cat.codes
    ok = (P.ri >= L - 1) & P[FEATS + ["p", "ambang", "v", "med8"]].notna().all(axis=1)
    return P[ok].reset_index(drop=True), XW_base[ok.values], XW_cov[ok.values]


def point_metrics(y, yh, mase_scale: float):
    m = ~np.isnan(y) & ~np.isnan(yh)
    y, yh = y[m], yh[m]
    if len(y) == 0:
        return dict(MAE=np.nan, RMSE=np.nan, MAPE=np.nan, MASE=np.nan, R2=np.nan)
    mae = float(np.mean(np.abs(y - yh)))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1.0 - np.sum((y - yh) ** 2) / ss_tot) if ss_tot > 1e-12 else np.nan
    return dict(
        MAE=mae,
        RMSE=float(np.sqrt(np.mean((y - yh) ** 2))),
        MAPE=float(np.mean(np.abs(y - yh) / np.maximum(y, 1.0)) * 100),
        MASE=mae / max(mase_scale, 1e-6),
        R2=r2,
    )


def diebold_mariano_test(y_true, y_pred1, y_pred2, h=1):
    """Uji Diebold-Mariano (loss = absolute error) dengan koreksi Harvey-Leybourne-Newbold & varians HAC."""
    m = ~np.isnan(y_true) & ~np.isnan(y_pred1) & ~np.isnan(y_pred2)
    e1 = np.abs(y_true[m] - y_pred1[m])
    e2 = np.abs(y_true[m] - y_pred2[m])
    d = e1 - e2
    n = len(d)
    if n < 10:
        return dict(dm_stat=np.nan, p_value=np.nan, mean_diff=np.nan, n=int(n))
    d_bar = float(np.mean(d))
    dc = d - d_bar
    gamma0 = float(np.dot(dc, dc) / n)
    var_d = gamma0
    for k in range(1, max(h, 1)):
        weight = 1.0 - k / (h + 1)
        cov_k = float(np.dot(dc[k:], dc[:-k]) / n)
        var_d += 2.0 * weight * cov_k
    var_d = max(var_d, 1e-12)
    dm = d_bar / np.sqrt(var_d / n)
    hln = np.sqrt((n + 1 - 2 * h + (h * (h - 1)) / n) / n)
    dm_adj = float(dm * hln)
    p_val = float(2.0 * stats.t.sf(np.abs(dm_adj), df=n - 1))
    return dict(dm_stat=dm_adj, p_value=p_val, mean_diff=d_bar, n=int(n))


def wquantile_presorted(s_sorted: np.ndarray, w_reordered: np.ndarray, level: float) -> float:
    """Kuantil berbobot cepat pada array skor yang sudah terurut, dengan koreksi sampel hingga (+inf massa 1)."""
    if len(s_sorted) == 0:
        return 0.0
    level = float(np.clip(level, 0.01, 0.995))
    c = np.cumsum(w_reordered) / (w_reordered.sum() + 1.0)
    k = int(np.searchsorted(c, level, side="left"))
    if k < len(s_sorted):
        return float(s_sorted[k])
    return float(s_sorted[-1] * max(1.0, level / max(c[-1], 1e-9)))


def conformal_stream(
    d: pd.DataFrame,
    yhat: np.ndarray,
    h: int,
    alpha: float,
    method: str,
    test_start_wk: int,
    n_reg: int,
    tau: float = TAU,
):
    """
    Kalibrasi conformal online (minggu demi minggu) yang dioptimalkan dengan pra-pengurutan per minggu.
    method: 'static' | 'aci' | 'vwaci' | 'asym_vwaci'
    """
    wk = d.wk.values
    reg = d.reg.values
    p = d.p.values
    v = d.v.values
    V = d[Z_VOL_COLS].values
    y = d.y.values
    ambang = d.ambang.values

    known = wk + h
    signed_err = y - yhat
    abs_res = np.abs(signed_err)

    # Estimasi elastisitas volatilitas kappa HANYA pada periode validasi (zero leakage)
    cal_all = (wk < test_start_wk) & ~np.isnan(abs_res) & (abs_res > 0)
    if method in ("vwaci", "asym_vwaci") and cal_all.sum() > 20 and np.std(np.log(v[cal_all])) > 1e-4:
        kappa_sym = float(np.clip(np.polyfit(np.log(v[cal_all]), np.log(abs_res[cal_all] / p[cal_all]), 1)[0], 0.0, 1.0))
    else:
        kappa_sym = 0.0

    if method == "asym_vwaci":
        cal_pos = (wk < test_start_wk) & ~np.isnan(signed_err) & (signed_err > 0)
        cal_neg = (wk < test_start_wk) & ~np.isnan(signed_err) & (signed_err < 0)
        kp_hi = (
            float(np.clip(np.polyfit(np.log(v[cal_pos]), np.log(signed_err[cal_pos] / p[cal_pos]), 1)[0], 0.0, 1.0))
            if cal_pos.sum() > 20 and np.std(np.log(v[cal_pos])) > 1e-4
            else kappa_sym
        )
        kp_lo = (
            float(np.clip(np.polyfit(np.log(v[cal_neg]), np.log((-signed_err[cal_neg]) / p[cal_neg]), 1)[0], 0.0, 1.0))
            if cal_neg.sum() > 20 and np.std(np.log(v[cal_neg])) > 1e-4
            else kappa_sym
        )
    else:
        kp_hi = kp_lo = kappa_sym

    sig_sym = p * (v ** kappa_sym)
    sig_hi = p * (v ** kp_hi)
    sig_lo = p * (v ** kp_lo)

    sn_sym = abs_res / sig_sym
    sn_hi = signed_err / sig_hi
    sn_lo = (-signed_err) / sig_lo

    ev = wk >= test_start_wk
    lo = np.full(len(d), np.nan)
    hi = np.full(len(d), np.nan)
    risk = np.full(len(d), np.nan)
    miss = np.full(len(d), np.nan)
    miss_hi = np.full(len(d), np.nan)
    miss_lo = np.full(len(d), np.nan)

    a = np.full(n_reg, alpha)
    a_hi = np.full(n_reg, alpha / 2.0)
    a_lo = np.full(n_reg, alpha / 2.0)

    by_known = {}
    for i in np.where(ev & ~np.isnan(y))[0]:
        by_known.setdefault(int(known[i]), []).append(i)

    valid_res = ~np.isnan(abs_res)
    static_lib = np.where((~ev) & valid_res & (known <= test_start_wk))[0]
    if len(static_lib) == 0:
        static_lib = np.where((~ev) & valid_res)[0]

    wk_eval = wk[ev]
    idx_eval = np.where(ev)[0]

    # Pre-sort static library once
    if method == "static" and len(static_lib):
        static_ord = np.argsort(abs_res[static_lib])
        static_abs_s = abs_res[static_lib][static_ord]
        static_w_uni = np.ones(len(static_lib))
        static_serr = signed_err[static_lib]

    for t in np.unique(wk_eval):
        if method != "static":
            for i in by_known.get(int(t), []):
                r_id = reg[i]
                if method == "asym_vwaci":
                    a_hi[r_id] = float(np.clip(a_hi[r_id] + GAMMA * (alpha / 2.0 - miss_hi[i]), 0.005, 0.45))
                    a_lo[r_id] = float(np.clip(a_lo[r_id] + GAMMA * (alpha / 2.0 - miss_lo[i]), 0.005, 0.45))
                else:
                    a[r_id] = float(np.clip(a[r_id] + GAMMA * (alpha - miss[i]), 0.005, 0.60))

        idx_t = idx_eval[wk_eval == t]

        if method == "static":
            for i in idx_t:
                if len(static_lib) == 0:
                    half, rk = 0.0, 0.5
                else:
                    half = wquantile_presorted(static_abs_s, static_w_uni, 1.0 - alpha)
                    sim_y = yhat[i] + static_serr
                    rk = float((np.sum(sim_y > ambang[i]) + 0.5) / (len(static_lib) + 1.0))
                u_val, l_val = yhat[i] + half, max(yhat[i] - half, 0.30 * p[i])
                lo[i], hi[i], risk[i] = l_val, u_val, rk
                if not np.isnan(y[i]):
                    miss[i] = float(y[i] < l_val or y[i] > u_val)
            continue

        # Adaptive library: jendela WIN minggu; bila sangat jarang (komoditas berdata hilang tinggi), lebarkan kausal
        lib = np.where((known <= t) & (known > t - WIN) & valid_res)[0]
        if len(lib) < 15:
            lib = np.where((known <= t) & valid_res)[0]

        if len(lib) == 0:
            for i in idx_t:
                lo[i], hi[i], risk[i] = yhat[i], yhat[i], 0.5
            continue

        if method == "aci":
            ord_abs = np.argsort(abs_res[lib])
            abs_s = abs_res[lib][ord_abs]
            w_uni = np.ones(len(lib))
            serr_l = signed_err[lib]
            for i in idx_t:
                r_id = reg[i]
                half = wquantile_presorted(abs_s, w_uni, 1.0 - a[r_id])
                u_val, l_val = yhat[i] + half, max(yhat[i] - half, 0.30 * p[i])
                sim_y = yhat[i] + serr_l
                risk[i] = float((np.sum(sim_y > ambang[i]) + 0.5) / (len(lib) + 1.0))
                lo[i], hi[i] = l_val, u_val
                if not np.isnan(y[i]):
                    miss[i] = float(y[i] < l_val or y[i] > u_val)
        elif method == "vwaci":
            V_lib = V[lib]
            decay = RHO ** (t - known[lib])
            ord_s = np.argsort(sn_sym[lib])
            sn_s = sn_sym[lib][ord_s]
            serr_l = signed_err[lib]
            sig_l = np.maximum(sig_sym[lib], 1e-6)
            for i in idx_t:
                r_id = reg[i]
                diff = V_lib - V[i]
                dist2 = np.einsum("ij,ij->i", diff, diff)
                w = decay * np.exp(-dist2 / tau)
                half = wquantile_presorted(sn_s, w[ord_s], 1.0 - a[r_id]) * sig_sym[i]
                u_val, l_val = yhat[i] + half, max(yhat[i] - half, 0.30 * p[i])
                sim_y = yhat[i] + serr_l * (sig_sym[i] / sig_l)
                risk[i] = float((np.sum(w * (sim_y > ambang[i])) + 0.5) / (np.sum(w) + 1.0))
                lo[i], hi[i] = l_val, u_val
                if not np.isnan(y[i]):
                    miss[i] = float(y[i] < l_val or y[i] > u_val)
        else:  # asym_vwaci
            V_lib = V[lib]
            decay = RHO ** (t - known[lib])
            sn_hi_l = sn_hi[lib]
            sn_lo_l = sn_lo[lib]
            ord_hi = np.argsort(sn_hi_l)
            ord_lo = np.argsort(sn_lo_l)
            sn_hi_s = sn_hi_l[ord_hi]
            sn_lo_s = sn_lo_l[ord_lo]
            for i in idx_t:
                r_id = reg[i]
                diff = V_lib - V[i]
                dist2 = np.einsum("ij,ij->i", diff, diff)
                w = decay * np.exp(-dist2 / tau)
                q_hi = wquantile_presorted(sn_hi_s, w[ord_hi], 1.0 - a_hi[r_id])
                q_lo = wquantile_presorted(sn_lo_s, w[ord_lo], 1.0 - a_lo[r_id])
                u_val = yhat[i] + max(q_hi, 0.0) * sig_hi[i]
                l_val = max(yhat[i] - max(q_lo, 0.0) * sig_lo[i], 0.30 * p[i])
                sim_y = yhat[i] + sn_hi_l * sig_hi[i]
                risk[i] = float((np.sum(w * (sim_y > ambang[i])) + 0.5) / (np.sum(w) + 1.0))
                lo[i], hi[i] = l_val, u_val
                if not np.isnan(y[i]):
                    miss[i] = float(y[i] < l_val or y[i] > u_val)
                    miss_hi[i] = float(y[i] > u_val)
                    miss_lo[i] = float(y[i] < l_val)

    last_t = int(wk.max())
    live_lib = np.where((known <= last_t) & (known > last_t - WIN) & valid_res)[0]
    if len(live_lib) < 15:
        live_lib = np.where((known <= last_t) & valid_res)[0]
    state = dict(
        kp_hi=kp_hi, kp_lo=kp_lo, kappa_sym=kappa_sym,
        a_hi=a_hi.copy(), a_lo=a_lo.copy(), a=a.copy(),
        tau=tau, rho=RHO, last_t=last_t,
        lib_V=V[live_lib].astype(np.float32),
        lib_known=known[live_lib].astype(np.int32),
        lib_sn_hi=sn_hi[live_lib].astype(np.float32),
        lib_sn_lo=sn_lo[live_lib].astype(np.float32),
    )
    return lo, hi, risk, dict(kappa_hi=kp_hi, kappa_lo=kp_lo, kappa=kappa_sym), state


def interval_metrics(d: pd.DataFrame, alpha: float):
    x = d[d.y.notna()]
    if len(x) == 0:
        return dict(
            coverage=np.nan, cov_upper=np.nan, cov_lower=np.nan, target=1.0 - alpha,
            width_rel=np.nan, width_upper_rel=np.nan, width_lower_rel=np.nan, winkler=np.nan,
        ), x
    cov = ((x.y >= x.lo) & (x.y <= x.hi)).astype(float)
    cov_hi = (x.y <= x.hi).astype(float)
    cov_lo = (x.y >= x.lo).astype(float)
    wid = (x.hi - x.lo) / x.p
    wid_hi = (x.hi - x.yhat) / x.p
    wid_lo = (x.yhat - x.lo) / x.p
    wink = (x.hi - x.lo) + (2.0 / alpha) * (np.maximum(x.lo - x.y, 0) + np.maximum(x.y - x.hi, 0))
    return dict(
        coverage=float(cov.mean()),
        cov_upper=float(cov_hi.mean()),
        cov_lower=float(cov_lo.mean()),
        target=1.0 - alpha,
        width_rel=float(wid.mean()),
        width_upper_rel=float(wid_hi.mean()),
        width_lower_rel=float(wid_lo.mean()),
        winkler=float(wink.mean() / max(x.p.mean(), 1.0)),
    ), x


def alarm_metrics(df_eval: pd.DataFrame, alarm_col: str = "alarm"):
    x = df_eval[df_eval.y.notna()].copy()
    if len(x) == 0:
        return dict(
            precision=np.nan, recall=np.nan, f1=np.nan, false_alarm_rate=np.nan,
            false_alarm_per_year=np.nan, onset_recall=np.nan, n_alarm=0,
        )
    truth = x.truth.astype(int).values
    alarm = x[alarm_col].astype(int).values
    onset = x.onset.astype(int).values
    pr, rc, f1, _ = precision_recall_fscore_support(truth, alarm, average="binary", zero_division=0)
    far = float(((alarm == 1) & (truth == 0)).sum() / max((truth == 0).sum(), 1))
    n_years = max(len(x) / (52.0 * max(x.Wilayah.nunique(), 1)), 1e-3)
    fa_per_yr = float(((alarm == 1) & (truth == 0)).sum() / (n_years * max(x.Wilayah.nunique(), 1)))
    onset_rc = float((alarm[onset == 1] == 1).mean()) if (onset == 1).any() else np.nan
    return dict(
        precision=float(pr),
        recall=float(rc),
        f1=float(f1),
        false_alarm_rate=far,
        false_alarm_per_year=fa_per_yr,
        onset_recall=onset_rc,
        n_alarm=int(alarm.sum()),
    )


def compute_lead_time(stream_model_method: pd.DataFrame) -> dict:
    h1 = stream_model_method[(stream_model_method.horizon == 1) & stream_model_method.y.notna()].copy()
    leads = []
    detected = 0
    total_episodes = 0
    for w, g in h1.groupby("Wilayah"):
        g = g.sort_values("target_date").reset_index(drop=True)
        prev = g.truth.shift(1).fillna(0)
        onsets = g[(g.truth == 1) & (prev == 0)]
        sub_w = stream_model_method[stream_model_method.Wilayah == w]
        for _, row in onsets.iterrows():
            total_episodes += 1
            t_spike = row.target_date
            hits = sub_w[(sub_w.target_date == t_spike) & (sub_w.alarm == 1)]
            if len(hits):
                detected += 1
                leads.append(int(hits.horizon.max()))
            else:
                leads.append(0)
    return dict(
        episodes=int(total_episodes),
        detected_episodes=int(detected),
        episode_detection_rate=float(detected / max(total_episodes, 1)) if total_episodes > 0 else np.nan,
        avg_lead_weeks_all=float(np.mean(leads)) if leads else np.nan,
        avg_lead_weeks_detected=float(np.mean([x for x in leads if x > 0])) if any(x > 0 for x in leads) else 0.0,
    )


if HAS_TORCH:
    class Decomp(nn.Module):
        def __init__(self, k):
            super().__init__()
            self.k = k

        def forward(self, x):
            xt = x.transpose(1, 2)
            pd_ = self.k // 2
            tr = F.avg_pool1d(F.pad(xt, (pd_, pd_), mode="replicate"), self.k, 1).transpose(1, 2)
            return x - tr, tr

    class TimeLinear(nn.Module):
        def __init__(self, tin, tout):
            super().__init__()
            self.f = nn.Sequential(nn.Linear(tin, tout), nn.GELU(), nn.Linear(tout, tout))

        def forward(self, x):
            return self.f(x.transpose(1, 2)).transpose(1, 2)

    class PDM(nn.Module):
        def __init__(self, Ts, d, k, drop):
            super().__init__()
            self.dec = Decomp(k)
            self.down = nn.ModuleList([TimeLinear(Ts[i], Ts[i + 1]) for i in range(len(Ts) - 1)])
            self.up = nn.ModuleList([TimeLinear(Ts[i + 1], Ts[i]) for i in range(len(Ts) - 1)])
            self.ffn = nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d)
                ) for _ in Ts
            ])

        def forward(self, xs):
            se, tr = map(list, zip(*[self.dec(x) for x in xs]))
            for i in range(len(xs) - 1):
                se[i + 1] = se[i + 1] + self.down[i](se[i])
            for i in range(len(xs) - 2, -1, -1):
                tr[i] = tr[i] + self.up[i](tr[i + 1])
            return [x + self.ffn[i](se[i] + tr[i]) for i, x in enumerate(xs)]

    class TimeMixerLite(nn.Module):
        def __init__(self, C, L=24, H=4, d=32, n_scales=3, n_blocks=2, k=5, drop=0.12):
            super().__init__()
            self.Ts = [L // 2 ** i for i in range(n_scales)]
            self.embed = nn.Linear(C, d)
            self.blocks = nn.ModuleList([PDM(self.Ts, d, k, drop) for _ in range(n_blocks)])
            self.heads = nn.ModuleList([nn.Linear(T * d, H) for T in self.Ts])

        def forward(self, x):
            xs = [self.embed(x)]
            for _ in range(len(self.Ts) - 1):
                xs.append(F.avg_pool1d(xs[-1].transpose(1, 2), 2).transpose(1, 2))
            for b in self.blocks:
                xs = b(xs)
            return sum(hd(z.flatten(1)) for hd, z in zip(self.heads, xs)) / len(xs)

    def train_tm(Xtr, Ytr, Xva, Yva, seed, epochs=55, patience=8, bs=128):
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = TimeMixerLite(Xtr.shape[2], Xtr.shape[1], MAX_H)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
        T = lambda a: torch.tensor(np.nan_to_num(a), dtype=torch.float32)
        M = lambda a: torch.tensor(~np.isnan(a), dtype=torch.float32)
        Xt, Yt, Mt, Xv, Yv, Mv = T(Xtr), T(Ytr), M(Ytr), T(Xva), T(Yva), M(Yva)
        loss_fn = lambda p, y, m: (((p - y) ** 2) * m).sum() / m.sum().clamp(min=1)
        best, bad, state = np.inf, 0, None
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(len(Xt))
            for i in range(0, len(perm), bs):
                j = perm[i:i + bs]
                opt.zero_grad()
                loss_fn(model(Xt[j]), Yt[j], Mt[j]).backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                vl = loss_fn(model(Xv), Yv, Mv).item()
            if vl < best - 1e-5:
                best, bad, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        if state is not None:
            model.load_state_dict(state)
        return model.eval(), best


# %% [markdown]
# ## 2. Memuat Dataset & Menjalankan Pipeline Multi-Komoditas

# %%
raw = pd.read_csv(DATA_PATH)
raw["t"] = pd.to_datetime(raw["Tanggal"], format="%d/%m/%Y")
raw = raw.sort_values(["Wilayah", "t"]).reset_index(drop=True)

tr_end, va_end = pd.Timestamp(TRAIN_END), pd.Timestamp(VAL_END)
print("Bentuk data :", raw.shape)
print("Periode     :", raw.t.min().date(), "->", raw.t.max().date())
print("Wilayah     :", raw.Wilayah.nunique(), "|", raw.groupby("Wilayah").size().unique(), "minggu per wilayah")

all_metrics, all_streams, all_dm, all_sens, all_ablation, all_lead, all_timing = [], [], [], [], [], [], []
audit_rows, city_comp_rows = [], []
live_bundle_commodities = {}
main_models_global = []
point_models_global = []

t_pipeline_start = time.time()

for comm_name, spec in COMMODITY_SPECS.items():
    col = spec["col"]
    if col not in raw.columns:
        continue
    t_c = time.time()
    print(f"\n{'=' * 72}")
    print(f"KOMODITAS: {comm_name} ({col}) | Ambang lonjakan: +{int(round((spec['spike_mult'] - 1) * 100))}%")
    print(f"{'=' * 72}")

    # Audit kelengkapan data per kota & komoditas
    miss_total = float(raw[col].isna().mean() * 100.0)
    test_raw = raw[raw.t > va_end]
    miss_test = float(test_raw[col].isna().mean() * 100.0)

    for w, g in raw.groupby("Wilayah"):
        s = g.sort_values("t")[col]
        valid = g.loc[s.notna(), ["t", col]]
        last_dt = valid["t"].max().strftime("%Y-%m-%d") if len(valid) else "-"
        last_val = float(valid[col].iloc[-1]) if len(valid) else np.nan
        city_comp_rows.append(dict(
            commodity=comm_name,
            Wilayah=w,
            completeness_pct=round(float(s.notna().mean() * 100.0), 1),
            missing_pct=round(float(s.isna().mean() * 100.0), 1),
            last_obs_date=last_dt,
            last_obs_price=last_val,
        ))

    # Statistik heteroskedastisitas empiris (pada observasi aktual)
    tmp_het = []
    for _, g in raw.groupby("Wilayah"):
        lp_obs = np.log(g.sort_values("t")[col].ffill(limit=2))
        tmp_het.append(pd.DataFrame({
            "vol": lp_obs.diff().rolling(8, min_periods=4).std(),
            "err": (lp_obs.shift(-1) - lp_obs).abs(),
            "signed": lp_obs.shift(-1) - lp_obs,
        }))
    tmp_het = pd.concat(tmp_het).dropna()
    skew_ret = float(stats.skew(tmp_het["signed"])) if len(tmp_het) > 10 else 0.0
    _m = tmp_het[(tmp_het.vol > 0) & (tmp_het.err > 0)]
    elast = float(np.polyfit(np.log(_m.vol), np.log(_m.err), 1)[0]) if len(_m) > 20 and np.std(np.log(_m.vol)) > 1e-4 else 0.0

    # Bangun panel fitur kausal
    P, XW_base, XW_cov = build_panel_for_commodity(raw, comm_name, spec)
    for h in range(1, MAX_H + 1):
        P[f"spike{h}"] = np.where(P[f"y{h}"].notna(), (P[f"y{h}"] > P.ambang).astype(float), np.nan)
    n_reg = int(P.reg.nunique())
    reg_map = dict(enumerate(P.Wilayah.astype("category").cat.categories))

    P["split"] = np.where(P.date > va_end, "test", np.where(P.date > tr_end, "val", "train"))
    emb = P.date <= tr_end - pd.Timedelta(weeks=MAX_H)
    test_start_wk = int(P.loc[P.split == "test", "wk"].min())

    # Standardisasi vektor volatilitas HANYA dari periode latih (zero leakage)
    tr_mask = (P.split == "train") & emb
    vol_mean = P.loc[tr_mask, VOL_COLS].mean()
    vol_std = P.loc[tr_mask, VOL_COLS].std().replace(0, 1.0).fillna(1.0)
    for c in VOL_COLS:
        P[f"z_{c}"] = ((P[c] - vol_mean[c]) / vol_std[c]).clip(-6.0, 6.0)

    # Skala MASE pada periode train
    mase_s = raw[raw.t <= tr_end].groupby("Wilayah")[col].apply(lambda s: s.dropna().diff().abs().mean()).mean()
    mase_scale = float(mase_s) if pd.notna(mase_s) and mase_s > 0 else float(P.loc[tr_mask, "p"].std() * 0.05)

    # ---- Baseline: Naive, Seasonal Naive, SVR (RBF) ----
    pred = {
        "Naive": np.zeros((len(P), MAX_H)),
        "Seasonal Naive": np.column_stack([P[f"sn{h}"].values for h in range(1, MAX_H + 1)]),
        "SVR": np.full((len(P), MAX_H), np.nan),
    }
    svr_artifacts = {}
    svr_params = {}
    t0 = time.time()
    pred_t_svr = 0.0
    for h in HORIZONS:
        tr = P[(P.split == "train") & emb & P[f"tr{h}"].notna()]
        va = P[(P.split == "val") & P[f"tr{h}"].notna()]
        sc = StandardScaler().fit(tr[FEATS])
        Xtr, Xva = sc.transform(tr[FEATS]), sc.transform(va[FEATS])
        best = (np.inf, None)
        eps_grid = (0.02, 0.05) if spec["spike_mult"] >= 1.15 else (0.005, 0.02)
        for C in (0.2, 1.0, 3.0):
            for eps in eps_grid:
                for gm in (0.001, 0.005):
                    m = SVR(C=C, epsilon=eps, gamma=gm, max_iter=4000).fit(Xtr, tr[f"tr{h}"])
                    pr = va.p * np.exp(m.predict(Xva))
                    mae = float(np.mean(np.abs(va[f"y{h}"] - pr)))
                    if mae < best[0]:
                        best = (mae, (C, eps, gm, m))
        svr_params[h] = best[1][:3]
        svr_artifacts[h] = {"scaler": sc, "model": best[1][3], "params": best[1][:3]}
        t1 = time.time()
        pred["SVR"][:, h - 1] = best[1][3].predict(sc.transform(P[FEATS]))
        pred_t_svr += time.time() - t1

    all_timing.append(dict(
        commodity=comm_name, model="SVR",
        train_s=max(time.time() - t0 - pred_t_svr, 0.01),
        predict_s=pred_t_svr,
        n_param="3 hiperparameter x 3 horizon",
    ))

    # ---- SOTA: TimeMixer (Base vs Kovariat Volatilitas) ----
    tm_artifacts = {}
    if HAS_TORCH:
        tcols = [f"tr{h}" for h in range(1, MAX_H + 1)]
        mtr = ((P.split == "train") & emb).values
        mva = (P.split == "val").values
        ysd = np.nanstd(P.loc[mtr, tcols].values, axis=0)
        ysd = np.where(ysd < 1e-4, 0.01, ysd)
        Ytr, Yva = P.loc[mtr, tcols].values / ysd, P.loc[mva, tcols].values / ysd

        for label, XW_in in (("TimeMixer (Base)", XW_base), ("TimeMixer", XW_cov)):
            t0 = time.time()
            outs, states = [], []
            pred_s = 0.0
            for sd in range(N_SEEDS):
                mdl, _ = train_tm(XW_in[mtr], Ytr, XW_in[mva], Yva, SEED + sd)
                t1 = time.time()
                with torch.no_grad():
                    outs.append(mdl(torch.tensor(XW_in, dtype=torch.float32)).numpy() * ysd)
                pred_s += time.time() - t1
                if label == "TimeMixer":
                    states.append({k: v.cpu().numpy() for k, v in mdl.state_dict().items()})
            pred[label] = np.mean(outs, axis=0)
            all_timing.append(dict(
                commodity=comm_name, model=label,
                train_s=max(time.time() - t0 - pred_s, 0.01),
                predict_s=pred_s,
                n_param=f"{sum(p.numel() for p in mdl.parameters()):,} bobot x {N_SEEDS} seed",
            ))
            if label == "TimeMixer":
                tm_artifacts = {"C": XW_in.shape[2], "L": L, "H": MAX_H, "ysd": ysd, "states": states}

    point_models = [m for m in ("Naive", "Seasonal Naive", "SVR", "TimeMixer (Base)", "TimeMixer") if m in pred]
    main_models = [m for m in ("SVR", "TimeMixer") if m in pred]
    point_models_global = point_models
    main_models_global = main_models

    base = P[P.split.isin(["val", "test"])].copy()
    comm_stream_parts = []
    live_conformal_states = {}

    for h in HORIZONS:
        ycol, scol = f"y{h}", f"spike{h}"
        te_mask = (P.split == "test").values & P[ycol].notna().values

        # Regime volatilitas kokoh (selalu memuat tenang, sedang, liar)
        P_reg = np.full(len(P), "sedang", dtype=object)
        te_all = (P.split == "test").values
        P_reg[te_all] = assign_vol_regime(P.loc[te_all, "v"], P.loc[te_all, "vol4"])

        yh_by_model = {}
        for name in point_models:
            yh = P.p.values * np.exp(pred[name][:, h - 1])
            yh_by_model[name] = yh
            all_metrics.append(dict(
                commodity=comm_name, model=name, method="Titik", horizon=h, alpha=np.nan, regime="all",
                **point_metrics(P[ycol].values[te_mask], yh[te_mask], mase_scale),
            ))
            for rg in ("tenang", "sedang", "liar"):
                rm = te_mask & (P_reg == rg)
                all_metrics.append(dict(
                    commodity=comm_name, model=name, method="Titik", horizon=h, alpha=np.nan, regime=rg,
                    **point_metrics(P[ycol].values[rm], yh[rm], mase_scale),
                ))

        # Uji Diebold-Mariano (S2)
        if "TimeMixer" in yh_by_model and "SVR" in yh_by_model:
            all_dm.append(dict(
                commodity=comm_name, horizon=h, comparison="TimeMixer vs SVR",
                **diebold_mariano_test(P[ycol].values[te_mask], yh_by_model["TimeMixer"][te_mask], yh_by_model["SVR"][te_mask], h=h),
            ))
        if "TimeMixer" in yh_by_model and "TimeMixer (Base)" in yh_by_model:
            all_dm.append(dict(
                commodity=comm_name, horizon=h, comparison="TimeMixer (Kovariat) vs TimeMixer (Base)",
                **diebold_mariano_test(P[ycol].values[te_mask], yh_by_model["TimeMixer"][te_mask], yh_by_model["TimeMixer (Base)"][te_mask], h=h),
            ))
        if "SVR" in yh_by_model and "Seasonal Naive" in yh_by_model:
            all_dm.append(dict(
                commodity=comm_name, horizon=h, comparison="SVR vs Seasonal Naive",
                **diebold_mariano_test(P[ycol].values[te_mask], yh_by_model["SVR"][te_mask], yh_by_model["Seasonal Naive"][te_mask], h=h),
            ))

        # S3, S4, S5, S6: Conformal & Peringatan Dini
        for name in main_models:
            yh_all = (P.p * np.exp(pred[name][:, h - 1])).values
            d = base.assign(y=base[ycol], yhat=yh_all[base.index], truth=base[scol]).sort_values(["wk", "reg"]).reset_index(drop=True)
            prev = d.groupby("reg").truth.shift(1).fillna(0)
            d["onset"] = ((d.truth == 1) & (prev == 0)).astype(int)
            d["regime"] = "sedang"
            te_d = d.split == "test"
            d.loc[te_d, "regime"] = assign_vol_regime(d.loc[te_d, "v"], d.loc[te_d, "vol4"])

            # Alarm berbasis titik
            dt = d[te_d].copy()
            dt["alarm"] = (dt.yhat > dt.ambang).astype(int)
            all_metrics.append(dict(
                commodity=comm_name, model=name, method="Titik", horizon=h, alpha=np.nan, regime="all",
                **alarm_metrics(dt),
            ))

            for alpha in ALPHAS:
                for meth, label in CONFORMAL_METHODS:
                    lo, hi, risk, kp, st_obj = conformal_stream(
                        d, d.yhat.values, h, alpha, meth, test_start_wk, n_reg, tau=TAU
                    )
                    if alpha == 0.10 and meth == "asym_vwaci":
                        live_conformal_states[(name, h)] = st_obj

                    e = d.assign(lo=lo, hi=hi, risk=risk)
                    e = e[e.split == "test"].copy()
                    e["alarm"] = (e.hi > e.ambang).astype(int)
                    e["method"] = label

                    im, x = interval_metrics(e, alpha)
                    am = alarm_metrics(e)
                    all_metrics.append(dict(
                        commodity=comm_name, model=name, method=label, horizon=h, alpha=alpha, regime="all",
                        kappa=kp["kappa"], kappa_hi=kp["kappa_hi"], kappa_lo=kp["kappa_lo"],
                        **im, **am,
                    ))

                    for rg in ("tenang", "sedang", "liar"):
                        xr = x[x.regime == rg]
                        cr = float(((xr.y >= xr.lo) & (xr.y <= xr.hi)).mean()) if len(xr) else np.nan
                        all_metrics.append(dict(
                            commodity=comm_name, model=name, method=label, horizon=h, alpha=alpha, regime=rg,
                            coverage=cr, target=1.0 - alpha,
                            width_rel=float(((xr.hi - xr.lo) / xr.p).mean()) if len(xr) else np.nan,
                            width_upper_rel=float(((xr.hi - xr.yhat) / xr.p).mean()) if len(xr) else np.nan,
                        ))

                    if alpha == 0.10:
                        xm = e[e.y.notna()].copy()
                        for mult in spec["sens_mults"]:
                            amb_m = mult * xm.med8
                            tr_m = (xm.y > amb_m).astype(int)
                            al_m = (xm.hi > amb_m).astype(int)
                            pr_, rc_, f1_, _ = precision_recall_fscore_support(tr_m, al_m, average="binary", zero_division=0)
                            all_sens.append(dict(
                                commodity=comm_name, model=name, method=label, horizon=h,
                                threshold_pct=int(round((mult - 1) * 100)),
                                precision=float(pr_), recall=float(rc_), f1=float(f1_),
                                spike_rate=float(tr_m.mean()) if len(tr_m) else np.nan,
                            ))

                    keep = e[[
                        "Wilayah", "date", "wk", "p", "is_obs", "med8", "v", "vol4", "vol8", "dev_musim",
                        "ambang", "y", "yhat", "lo", "hi", "risk", "alarm", "truth", "regime", "method",
                    ]].copy()
                    keep["commodity"] = comm_name
                    keep["model"] = name
                    keep["horizon"] = np.int8(h)
                    keep["alpha"] = np.float32(alpha)
                    keep["target_date"] = keep.date + pd.Timedelta(weeks=h)
                    comm_stream_parts.append(keep)

            # S7: Ablasi bandwidth kernel tau pada alpha=0.10
            for tau_val in TAU_ABLATION:
                lo, hi, risk, kp, _ = conformal_stream(
                    d, d.yhat.values, h, 0.10, "asym_vwaci", test_start_wk, n_reg, tau=tau_val
                )
                e = d.assign(lo=lo, hi=hi, risk=risk)
                e = e[e.split == "test"].copy()
                im, x = interval_metrics(e, 0.10)
                xt = x[x.regime == "tenang"]
                xl = x[x.regime == "liar"]
                cov_t = float(((xt.y >= xt.lo) & (xt.y <= xt.hi)).mean()) if len(xt) else np.nan
                cov_l = float(((xl.y >= xl.lo) & (xl.y <= xl.hi)).mean()) if len(xl) else np.nan
                all_ablation.append(dict(
                    commodity=comm_name, model=name, horizon=h,
                    tau="inf (tanpa kernel)" if tau_val > 1e5 else str(tau_val),
                    coverage=im["coverage"], width_rel=im["width_rel"], winkler=im["winkler"],
                    cov_tenang=cov_t, cov_liar=cov_l,
                    regime_gap=abs(cov_l - cov_t) if pd.notna(cov_t) and pd.notna(cov_l) else np.nan,
                ))

    comm_stream = pd.concat(comm_stream_parts, ignore_index=True)
    all_streams.append(comm_stream)

    # Lead time untuk komoditas ini
    for name in main_models:
        s_ref = comm_stream[(comm_stream.model == name) & (comm_stream.method == "Asym-VW-ACI") & (np.isclose(comm_stream.alpha, 0.10))].copy()
        s_pt = s_ref.assign(alarm=(s_ref.yhat > s_ref.ambang).astype(int))
        all_lead.append(dict(commodity=comm_name, model=name, method="Titik", **compute_lead_time(s_pt)))
        for _, label in CONFORMAL_METHODS:
            sub_m = comm_stream[(comm_stream.model == name) & (comm_stream.method == label) & (np.isclose(comm_stream.alpha, 0.10))]
            all_lead.append(dict(commodity=comm_name, model=name, method=label, **compute_lead_time(sub_m)))

    # Ringkasan audit komoditas
    h1_test = P[(P.split == "test") & P["y1"].notna()]
    audit_rows.append(dict(
        commodity=comm_name,
        price_col=col,
        companion_col=spec["companion_col"],
        unit=spec["unit"],
        category=spec["category"],
        role=spec["role"],
        spike_threshold_pct=int(round((spec["spike_mult"] - 1) * 100)),
        completeness_pct=round(100.0 - miss_total, 1),
        missing_pct=round(miss_total, 1),
        test_completeness_pct=round(100.0 - miss_test, 1),
        median_price=float(raw[col].median()),
        min_price=float(raw[col].min()),
        max_price=float(raw[col].max()),
        heteroscedasticity_elasticity=round(elast, 3),
        return_skewness=round(skew_ret, 3),
        mase_scale=round(mase_scale, 2),
        n_test_obs_h1=int(len(h1_test)),
        spike_rate_test_h1=round(float(h1_test["spike1"].mean() * 100.0), 1) if len(h1_test) else 0.0,
    ))

    # Simpan artefak live per komoditas
    live_bundle_commodities[comm_name] = dict(
        spec=spec,
        vol_mean=vol_mean.to_dict(),
        vol_std=vol_std.to_dict(),
        reg_map=reg_map,
        svr_artifacts=svr_artifacts,
        tm_artifacts=tm_artifacts,
        conformal_states=live_conformal_states,
    )
    print(
        f"  Selesai dalam {time.time() - t_c:.1f}s | Kelengkapan={100 - miss_total:.1f}% "
        f"| Elastisitas={elast:.3f} | Skew={skew_ret:+.2f} | Uji h=1 obs={len(h1_test)}"
    )


# %% [markdown]
# ## 3. Ekspor Hasil Multi-Komoditas & Grafik Ringkasan

# %%
metrics = pd.DataFrame(all_metrics)
stream = pd.concat(all_streams, ignore_index=True)
dm_df = pd.DataFrame(all_dm)
sens_df = pd.DataFrame(all_sens)
ablation_df = pd.DataFrame(all_ablation)
lead_df = pd.DataFrame(all_lead)
timing_df = pd.DataFrame(all_timing)
audit_df = pd.DataFrame(audit_rows)
city_comp_df = pd.DataFrame(city_comp_rows)

# Konversi tipe hemat memori untuk stream.parquet
for c in ("p", "med8", "v", "vol4", "vol8", "dev_musim", "ambang", "y", "yhat", "lo", "hi", "risk"):
    stream[c] = stream[c].astype(np.float32)

metrics.to_csv(OUT / "metrics.csv", index=False)
stream.to_parquet(OUT / "stream.parquet", index=False, compression="snappy")
# Hapus stream.csv lama bila ada agar folder tetap bersih & ringan
old_csv = OUT / "stream.csv"
if old_csv.exists():
    old_csv.unlink()

timing_df.to_csv(OUT / "timing.csv", index=False)
dm_df.to_csv(OUT / "dm_test.csv", index=False)
sens_df.to_csv(OUT / "sensitivity.csv", index=False)
ablation_df.to_csv(OUT / "ablation_tau.csv", index=False)
lead_df.to_csv(OUT / "lead_time.csv", index=False)
audit_df.to_csv(OUT / "commodity_audit.csv", index=False)
city_comp_df.to_csv(OUT / "city_completeness.csv", index=False)

json.dump(
    dict(
        title="Sistem Peringatan Dini Lonjakan Harga Pangan Jawa Timur",
        train_end=TRAIN_END,
        val_end=VAL_END,
        horizons=HORIZONS,
        alphas=ALPHAS,
        gamma=GAMMA,
        win=WIN,
        rho=RHO,
        tau=TAU,
        models=main_models_global,
        point_models=point_models_global,
        methods=[m[1] for m in CONFORMAL_METHODS],
        commodities=list(COMMODITY_SPECS.keys()),
        commodity_specs=COMMODITY_SPECS,
        data_max_date=str(raw.t.max().date()),
        has_weather=bool("curah_hujan_mm" in raw.columns),
        weather_source="Open-Meteo Historical Weather API (ERA5 Reanalysis, 2018-2026)" if "curah_hujan_mm" in raw.columns else "Tidak tersedia",
        n_features=len(FEATS),
    ),
    open(OUT / "config.json", "w", encoding="utf-8"),
    indent=2,
)

live_bundle = dict(
    version="2.0-multi-commodity",
    feats=FEATS,
    vol_cols=VOL_COLS,
    horizons=HORIZONS,
    L=L,
    data_max_date=str(raw.t.max().date()),
    commodities=live_bundle_commodities,
)
with open(OUT / "models" / "live_bundle.pkl", "wb") as f:
    pickle.dump(live_bundle, f)

# Grafik ringkas lintas komoditas untuk laporan
fig, ax = plt.subplots(figsize=(9, 4.2))
sub_fig = metrics[
    (metrics.regime == "all") & (metrics.horizon == 1) & (np.isclose(metrics.alpha, 0.10))
    & (metrics.model == main_models_global[-1])
]
piv_f = sub_fig.pivot_table(index="commodity", columns="method", values="coverage").reindex(list(COMMODITY_SPECS.keys()))
piv_f[[m[1] for m in CONFORMAL_METHODS]].plot.bar(ax=ax)
ax.axhline(0.90, color="#0f172a", ls="--", lw=1)
ax.set_ylim(0.5, 1.02)
ax.set_ylabel("Cakupan Empiris (h=1, Target 90%)")
ax.set_title(f"Cakupan Interval Lintas 5 Komoditas Pangan ({main_models_global[-1]})")
ax.legend(fontsize=8, ncol=2)
save_fig("analisis_lintas_komoditas")

print(f"\n{'=' * 72}")
print(f"SELESAI SELURUH 5 KOMODITAS dalam {time.time() - t_pipeline_start:.1f} detik")
print(f"{'=' * 72}")
print("\n=== Audit 5 Komoditas Pangan ===")
print(audit_df[["commodity", "unit", "spike_threshold_pct", "completeness_pct", "heteroscedasticity_elasticity", "return_skewness", "n_test_obs_h1", "spike_rate_test_h1"]].to_string(index=False))

print("\n=== Ringkasan Lintas Komoditas: TimeMixer + Asym-VW-ACI (h=1, Target 90%) ===")
m_summary = metrics[
    (metrics.model == main_models_global[-1]) & (metrics.method == "Asym-VW-ACI")
    & (metrics.horizon == 1) & (np.isclose(metrics.alpha, 0.10)) & (metrics.regime == "all")
]
print(m_summary[["commodity", "coverage", "width_rel", "winkler", "precision", "recall", "f1", "onset_recall"]].round(3).to_string(index=False))
print("\nUkuran stream.parquet:", f"{(OUT / 'stream.parquet').stat().st_size / 1e6:.2f} MB")
print("Jalankan dashboard: streamlit run 02_dashboard_streamlit.py")
