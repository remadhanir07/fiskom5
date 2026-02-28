import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==========================================================
# KONFIGURASI HALAMAN
# ==========================================================
st.set_page_config(page_title="Dashboard Analisis Tes", layout="wide")
st.title("📊 Dashboard Analisis Hasil Tes 50 Siswa - 20 Soal")
st.markdown("Analisis butir soal dan performa siswa berbasis Classical Test Theory")

# ==========================================================
# LOAD DATA
# ==========================================================
df = pd.read_excel("data_simulasi_50_siswa_20_soal.xlsx")

# Pastikan hanya data numerik (20 soal)
data = df.apply(pd.to_numeric, errors="coerce")

# ==========================================================
# 1️⃣ STATISTIK NILAI SISWA
# ==========================================================
st.header("1️⃣ Statistik Hasil Tes")

df["Total_Skor"] = data.sum(axis=1)
mean_score = df["Total_Skor"].mean()
std_score = df["Total_Skor"].std()
max_score = df["Total_Skor"].max()
min_score = df["Total_Skor"].min()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Rata-rata", f"{mean_score:.2f}")
col2.metric("Standar Deviasi", f"{std_score:.2f}")
col3.metric("Skor Maksimum", max_score)
col4.metric("Skor Minimum", min_score)

fig_hist, ax_hist = plt.subplots()
ax_hist.hist(df["Total_Skor"], bins=10)
ax_hist.set_title("Distribusi Skor Siswa")
ax_hist.set_xlabel("Total Skor")
ax_hist.set_ylabel("Frekuensi")
st.pyplot(fig_hist)

st.divider()

# ==========================================================
# 2️⃣ ANALISIS TINGKAT KESUKARAN (p)
# ==========================================================
st.header("2️⃣ Analisis Tingkat Kesukaran")

p_value = data.mean()
fig_p, ax_p = plt.subplots(figsize=(8,4))
ax_p.bar(p_value.index, p_value.values)
ax_p.set_ylim(0,1)
ax_p.set_ylabel("Proporsi Benar (p)")
ax_p.set_title("Tingkat Kesukaran Soal")
st.pyplot(fig_p)

st.dataframe(p_value.to_frame("Indeks Kesukaran"))

st.divider()

# ==========================================================
# 3️⃣ DAYA PEMBEDA (Upper-Lower 27%)
# ==========================================================
st.header("3️⃣ Analisis Daya Pembeda")

sorted_df = df.sort_values("Total_Skor", ascending=False)
n = int(0.27 * len(df))

upper = sorted_df.head(n)
lower = sorted_df.tail(n)

D = upper.iloc[:, :20].mean() - lower.iloc[:, :20].mean()

fig_d, ax_d = plt.subplots(figsize=(8,4))
ax_d.bar(D.index, D.values)
ax_d.set_ylabel("Daya Pembeda (D)")
ax_d.set_title("Indeks Daya Pembeda")
st.pyplot(fig_d)

st.dataframe(D.to_frame("Daya Pembeda"))

st.divider()

# ==========================================================
# 4️⃣ RELIABILITAS KR-20
# ==========================================================
st.header("4️⃣ Reliabilitas Tes (KR-20)")

k = data.shape[1]
var_total = df["Total_Skor"].var()
p = data.mean()
q = 1 - p

kr20 = (k / (k - 1)) * (1 - (np.sum(p*q) / var_total))

st.metric("Koefisien KR-20", f"{kr20:.3f}")

st.divider()

# ==========================================================
# 5️⃣ KORELASI ANTAR SOAL
# ==========================================================
st.header("5️⃣ Korelasi Antar Soal")

corr = data.corr()

fig_corr, ax_corr = plt.subplots(figsize=(8,6))
im = ax_corr.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(im)
ax_corr.set_title("Heatmap Korelasi Antar Soal")
st.pyplot(fig_corr)

st.divider()

# ==========================================================
# 6️⃣ SEGMENTASI SISWA
# ==========================================================
st.header("6️⃣ Segmentasi Kemampuan Siswa")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(data)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
cluster = kmeans.fit_predict(X_scaled)

df["Cluster"] = cluster

cluster_mean = df.groupby("Cluster")["Total_Skor"].mean().sort_values(ascending=False)

st.subheader("Rata-rata Skor per Cluster")
st.dataframe(cluster_mean)

fig_cluster, ax_cluster = plt.subplots()
ax_cluster.bar(cluster_mean.index.astype(str), cluster_mean.values)
ax_cluster.set_xlabel("Cluster")
ax_cluster.set_ylabel("Rata-rata Skor")
st.pyplot(fig_cluster)

st.success("Dashboard Analisis Tes Siap Digunakan 🎯")