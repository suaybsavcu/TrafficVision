"""TrafficVision - Streamlit canlı istatistik dashboard'u.

Çalıştırma: streamlit run app.py
Veritabanı yolu main.py ile aynı şekilde çözülür (bkz. storage.py);
farklı bir dosya için: TRAFFICVISION_DB=yol/kayit.db streamlit run app.py
"""
import sqlite3

import pandas as pd
import plotly.express as px
import streamlit as st

from storage import resolve_db_path
from timeutil import local_datetimes

DB_PATH = resolve_db_path()

st.set_page_config(page_title="TrafficVision Dashboard", page_icon="🚦", layout="wide")
st.title("🚦 TrafficVision — Trafik Analiz Paneli")


def load_data() -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame(columns=["id", "timestamp", "vehicle_class", "speed_kmh", "direction"])
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM counts", conn)
    conn.close()
    if not df.empty:
        df["datetime"] = local_datetimes(df["timestamp"])
        df["hour"] = df["datetime"].dt.hour
    return df


df = load_data()

if df.empty:
    st.info("Henüz veri yok. Önce `python main.py --source <video>` ile analiz çalıştırın.")
else:
    speeds = df["speed_kmh"].dropna()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Toplam Araç", len(df))
    col2.metric("Ortalama Hız (km/h)", f"{speeds.mean():.1f}" if not speeds.empty else "—")
    col3.metric("Maks. Hız (km/h)", f"{speeds.max():.1f}" if not speeds.empty else "—")
    col4.metric("Hızı Ölçülemeyen", int(df["speed_kmh"].isna().sum()))

    st.subheader("Saatlik Yoğunluk")
    hourly = df.groupby("hour").size().reset_index(name="count")
    fig1 = px.bar(hourly, x="hour", y="count", labels={"hour": "Saat", "count": "Araç Sayısı"})
    st.plotly_chart(fig1, use_container_width=True)

    if "direction" in df.columns and df["direction"].notna().any():
        st.subheader("Yön Dağılımı")
        by_dir = (df.dropna(subset=["direction"])
                  .groupby(["direction", "vehicle_class"]).size().reset_index(name="count"))
        fig_dir = px.bar(by_dir, x="direction", y="count", color="vehicle_class",
                         labels={"direction": "Yön (down / up)", "count": "Araç Sayısı",
                                 "vehicle_class": "Sınıf"})
        st.plotly_chart(fig_dir, use_container_width=True)

    st.subheader("Hız Dağılımı")
    fig2 = px.histogram(df.dropna(subset=["speed_kmh"]), x="speed_kmh", nbins=20, labels={"speed_kmh": "Hız (km/h)"})
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Ham Veri")
    st.dataframe(df.sort_values("timestamp", ascending=False), use_container_width=True)
