"""Model sistem dinamik: pertumbuhan kendaraan bermotor dan kepadatan lalu lintas kota.

Stock : V (jumlah kendaraan bermotor), L (panjang jalan, km)
Flow  : registrasi kendaraan baru (inflow), penghapusan kendaraan (outflow), penambahan jalan
Loop  : R  - pertumbuhan kendaraan (registrasi proporsional terhadap V)
        B1 - batas kejenuhan kepemilikan (1 - V/K)
        B2 - kemacetan menekan registrasi baru (faktor 1/(1+alpha*max(CI-1,0)))
Integrasi numerik: metode Euler, langkah dt (tahun).
"""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

# Parameter asumsi. g dan K dikalibrasi dari data; sisanya asumsi yang harus dirujuk ke literatur.
DEFAULTS = dict(
    g=0.10,        # laju registrasi kotor (per tahun), dikalibrasi
    K=5e6,         # kapasitas daya dukung kepemilikan kendaraan (unit), dikalibrasi
    tau=15.0,      # rata-rata umur pakai kendaraan (tahun), asumsi
    alpha=0.5,     # sensitivitas registrasi terhadap kemacetan, asumsi
    c_ref=1.0,     # kepadatan acuan = kepadatan tahun dasar x c_ref (CI=1 pada tahun dasar bila c_ref=1)
    v0=40.0,       # kecepatan arus bebas (km/jam), asumsi
    bpr_a=0.15,    # parameter BPR (nilai baku)
    bpr_b=4.0,     # parameter BPR (nilai baku)
    r_L=0.01,      # laju pertambahan panjang jalan (per tahun), diestimasi dari data
    shock_year=None,  # tahun kejutan satu kali (mis. 2020); penyebabnya harus dirujuk ke sumber
    shock_frac=0.0,   # fraksi kendaraan yang berkurang pada kejutan, dikalibrasi
)

SCN0 = dict(t_start=2027.0, q=0.0, e=0.0, dr=0.0)
# q  : pengurangan registrasi baru (0-1), misalnya kuota/pajak progresif
# e  : pengurangan penggunaan kendaraan di jalan (0-1), misalnya ganjil-genap/ERP
# dr : tambahan laju pertambahan jalan (per tahun)


def simulate(p, V0, L0, t0, t1, scn=None, dt=0.1):
    p = {**DEFAULTS, **p}
    s = {**SCN0, **(scn or {})}
    steps = int(round((t1 - t0) / dt))
    per_year = int(round(1 / dt))
    D_ref = (V0 / L0) * p["c_ref"]
    V, L = float(V0), float(L0)
    rows = []
    for i in range(steps + 1):
        t = t0 + i * dt
        on = t >= s["t_start"]
        q = s["q"] if on else 0.0
        e = s["e"] if on else 0.0
        dr = s["dr"] if on else 0.0
        D = (1 - e) * V / L
        CI = D / D_ref
        speed = p["v0"] / (1 + p["bpr_a"] * CI ** p["bpr_b"])
        if i % per_year == 0:
            rows.append((int(round(t)), V, L, V / L, CI, speed))
        if p["shock_year"] and p["shock_frac"] > 0 and i == int(round((p["shock_year"] - 1 - t0) * per_year)):
            V *= (1.0 - p["shock_frac"])   # kejutan terjadi selama tahun shock_year
        f = 1.0 / (1.0 + p["alpha"] * max(CI - 1.0, 0.0))
        reg = p["g"] * V * max(1 - V / p["K"], 0.0) * (1 - q) * f
        out = V / p["tau"]
        V += dt * (reg - out)
        L += dt * (p["r_L"] + dr) * L
    return pd.DataFrame(rows, columns=["tahun", "V", "L", "kepadatan", "CI", "kecepatan"])


def mape(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.mean(np.abs((a - b) / a)) * 100)


def rmse(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def estimate_rL(data):
    d = data.sort_values("tahun")
    n = d["tahun"].iloc[-1] - d["tahun"].iloc[0]
    return float((d["jalan_km"].iloc[-1] / d["jalan_km"].iloc[0]) ** (1 / n) - 1)


def calibrate(data, fixed=None, fix_K=None, shock_year=None):
    """Kalibrasi g, K, dan (bila shock_year diisi) shock_frac dengan kuadrat terkecil pada galat relatif.
    K sulit diidentifikasi bila data belum menunjukkan kejenuhan; pada kasus itu isi fix_K dari asumsi/literatur."""
    d = data.sort_values("tahun").reset_index(drop=True)
    fixed = {**DEFAULTS, **(fixed or {})}
    fixed["r_L"] = estimate_rL(d)
    fixed["shock_year"] = shock_year
    t0, t1 = int(d["tahun"].iloc[0]), int(d["tahun"].iloc[-1])
    V0, L0 = d["kendaraan"].iloc[0], d["jalan_km"].iloc[0]
    vmax = d["kendaraan"].max()

    def unpack(x):
        K = fix_K if fix_K else x[1]
        sf = x[2] if shock_year else 0.0
        return {**fixed, "g": x[0], "K": K, "shock_frac": sf}

    def resid(x):
        sim = simulate(unpack(x), V0, L0, t0, t1)
        return (sim["V"].values - d["kendaraan"].values) / d["kendaraan"].values

    x0 = [0.1, 2 * vmax] + ([0.05] if shock_year else [])
    lo = [0.01, 1.05 * vmax] + ([0.0] if shock_year else [])
    hi = [1.0, 50 * vmax] + ([0.6] if shock_year else [])
    res = least_squares(resid, x0=x0, bounds=(lo, hi))
    out = unpack(res.x)
    out["g"], out["K"], out["shock_frac"] = float(out["g"]), float(out["K"]), float(out["shock_frac"])
    out["K_di_batas"] = bool((not fix_K) and (out["K"] >= 49.5 * vmax or out["K"] <= 1.06 * vmax))
    return out


def fit_table(data, p):
    d = data.sort_values("tahun").reset_index(drop=True)
    sim = simulate(p, d["kendaraan"].iloc[0], d["jalan_km"].iloc[0], int(d["tahun"].iloc[0]), int(d["tahun"].iloc[-1]))
    out = pd.DataFrame({"tahun": d["tahun"], "aktual": d["kendaraan"], "simulasi": sim["V"].values})
    out["galat_%"] = (out["simulasi"] - out["aktual"]) / out["aktual"] * 100
    return out


def holdout_validation(data, h=3, shock_year=None, fixed=None, fix_K=None):
    d = data.sort_values("tahun").reset_index(drop=True)
    train, test = d.iloc[:-h], d.iloc[-h:]
    p = calibrate(train, fixed=fixed, fix_K=fix_K, shock_year=shock_year)
    sim = simulate(p, train["kendaraan"].iloc[0], train["jalan_km"].iloc[0],
                   int(train["tahun"].iloc[0]), int(d["tahun"].iloc[-1]))
    sim_test = sim[sim["tahun"].isin(test["tahun"])]["V"].values
    return p, test["kendaraan"].values, sim_test, mape(test["kendaraan"], sim_test), rmse(test["kendaraan"], sim_test)


def sensitivity(p, V0, L0, t0, t1, delta=0.2, scn=None):
    base = simulate(p, V0, L0, t0, t1, scn)["CI"].iloc[-1]
    rows = []
    for k in ["g", "K", "tau", "alpha", "r_L"]:
        lo = simulate({**p, k: p[k] * (1 - delta)}, V0, L0, t0, t1, scn)["CI"].iloc[-1]
        hi = simulate({**p, k: p[k] * (1 + delta)}, V0, L0, t0, t1, scn)["CI"].iloc[-1]
        rows.append((k, (lo - base) / base * 100, (hi - base) / base * 100))
    return pd.DataFrame(rows, columns=["parameter", "perubahan_CI_%_(-20%)", "perubahan_CI_%_(+20%)"])


def verify_zero_growth(p, V0=1e6, L0=1000, years=10):
    """Uji verifikasi: bila g=0 dan tidak ada registrasi, V harus meluruh eksponensial V0*exp(-t/tau)."""
    sim = simulate({**p, "g": 0.0}, V0, L0, 2020, 2020 + years, dt=0.01)
    analytic = V0 * np.exp(-np.arange(years + 1) / p["tau"])
    return float(np.max(np.abs(sim["V"].values - analytic) / analytic) * 100)


def demo_data():
    """DATA SINTETIS UNTUK UJI KODE SAJA. BUKAN DATA NYATA. Jangan dipakai di artikel."""
    rng = np.random.default_rng(1)
    years = np.arange(2013, 2025)
    v = 1.0e6 * 1.055 ** (years - 2013) * (1 + rng.normal(0, 0.01, len(years)))
    l = 1500 * 1.012 ** (years - 2013)
    return pd.DataFrame({"tahun": years, "kendaraan": v.round(), "jalan_km": l.round(1)})
