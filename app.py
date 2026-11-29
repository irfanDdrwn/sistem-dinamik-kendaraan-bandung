import json, os
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd
import streamlit as st
import model as m

st.set_page_config(page_title="Simulasi Kendaraan dan Kepadatan Lalu Lintas", page_icon="🚗", layout="wide")
st.title("🚗 Simulasi Sistem Dinamik Kendaraan Bermotor dan Kepadatan Lalu Lintas")
st.caption("Model stock-flow: kendaraan, panjang jalan, indeks kepadatan (CI), dan kecepatan (fungsi BPR).")

if os.path.exists("params.json"):
    cfg = json.load(open("params.json"))
else:
    d = m.demo_data()
    cfg = {"params": m.calibrate(d), "V0": float(d.kendaraan.iloc[0]), "L0": float(d.jalan_km.iloc[0]),
           "t0": int(d.tahun.iloc[0]), "demo": True}
    cfg["params"].pop("K_di_batas", None)
if cfg.get("demo"):
    st.warning("Mode DEMO: data sintetis, bukan data nyata.")

p, V0, L0, t0 = cfg["params"], cfg["V0"], cfg["L0"], cfg["t0"]
data = pd.read_csv("data_kendaraan.csv") if os.path.exists("data_kendaraan.csv") else m.demo_data()
last = int(data.tahun.max())

st.sidebar.header("Skenario pembatasan")
t1 = st.sidebar.slider("Tahun akhir simulasi", last + 2, 2045, 2035)
t_start = st.sidebar.slider("Tahun kebijakan mulai", last + 1, t1, last + 1)
q = st.sidebar.slider("Pembatasan registrasi kendaraan baru (%)", 0, 60, 20) / 100
e = st.sidebar.slider("Pembatasan penggunaan kendaraan (%)", 0, 40, 15) / 100
dr = st.sidebar.slider("Tambahan laju penambahan jalan (%/tahun)", 0.0, 3.0, 0.0, 0.1) / 100
st.sidebar.header("Asumsi model")
p = {**p,
     "tau": st.sidebar.slider("Umur pakai kendaraan (tahun)", 8.0, 25.0, float(p["tau"]), 0.5),
     "alpha": st.sidebar.slider("Sensitivitas registrasi terhadap kemacetan", 0.0, 2.0, float(p["alpha"]), 0.1)}

base = m.simulate(p, V0, L0, t0, t1)
scn = m.simulate(p, V0, L0, t0, t1, dict(t_start=t_start, q=q, e=e, dr=dr))

c1, c2, c3 = st.columns(3)
c1.metric(f"Kendaraan {t1} (juta)", f"{scn.V.iloc[-1]/1e6:.2f}", f"{(scn.V.iloc[-1]-base.V.iloc[-1])/1e6:+.2f} vs baseline")
c2.metric(f"Indeks kepadatan {t1}", f"{scn.CI.iloc[-1]:.2f}", f"{scn.CI.iloc[-1]-base.CI.iloc[-1]:+.2f} vs baseline", delta_color="inverse")
c3.metric(f"Kecepatan {t1} (km/jam)", f"{scn.kecepatan.iloc[-1]:.1f}", f"{scn.kecepatan.iloc[-1]-base.kecepatan.iloc[-1]:+.1f} vs baseline")

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for a, col, title in zip(ax, ["V", "CI", "kecepatan"], ["Kendaraan (unit)", "Indeks kepadatan (CI)", "Kecepatan (km/jam)"]):
    a.plot(base.tahun, base[col], "k--", label="Baseline")
    a.plot(scn.tahun, scn[col], "k-", label="Skenario")
    a.set_title(title); a.grid(True)
    a.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    a.tick_params(axis='x', labelsize=8)
if "V" in data.columns or "kendaraan" in data.columns:
    ax[0].plot(data.tahun, data.kendaraan, "ko", ms=4, label="Data")
ax[0].legend(fontsize=7)
plt.tight_layout()
st.pyplot(fig)

st.dataframe(scn.round(2).rename(columns={"V": "kendaraan", "L": "jalan_km"}), use_container_width=True)
st.download_button("Unduh hasil (CSV)", scn.to_csv(index=False), "hasil_simulasi.csv")
