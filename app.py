import json
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from flask import Flask, render_template, request
from sklearn.cluster import KMeans
from sklearn.preprocessing import RobustScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CSV_PATH = DATA_DIR / "2016-2025.csv"
GEO_PATH = DATA_DIR / "indonesia-38-provinces.geojson"

app = Flask(__name__)

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun",
               "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

def load_and_prepare():
    df = pd.read_csv(CSV_PATH)
    df["time"] = pd.to_datetime(df["time"], errors="coerce", utc=True)
    df["mag"] = pd.to_numeric(df["mag"], errors="coerce")
    df["depth"] = pd.to_numeric(df["depth"], errors="coerce")
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df.dropna(subset=["time", "mag", "latitude", "longitude"]).copy()

    # Sejalan dengan notebook EDA: negara diambil dari bagian akhir kolom place.
    df["negara"] = df["place"].astype(str).str.extract(r", ([^,]+)$")[0]
    ind = df[df["negara"].str.strip().eq("Indonesia")].copy()
    ind["tahun"] = ind["time"].dt.year
    ind["bulan"] = ind["time"].dt.month

    provinces = gpd.read_file(GEO_PATH).to_crs("EPSG:4326")
    points = gpd.GeoDataFrame(
        ind,
        geometry=gpd.points_from_xy(ind["longitude"], ind["latitude"]),
        crs="EPSG:4326"
    )

    # Cocokkan titik yang berada di dalam batas provinsi terlebih dahulu.
    inside = gpd.sjoin(
        points, provinces[["PROVINSI", "geometry"]],
        how="left", predicate="within"
    )
    inside = inside[~inside.index.duplicated()].copy()
    inside["status_lokasi"] = "dalam batas provinsi"

    # Untuk titik di laut/luar batas, cari poligon provinsi terdekat.
    outside = inside[inside["PROVINSI"].isna()].drop(
        columns=["PROVINSI", "index_right", "status_lokasi"], errors="ignore"
    )
    if len(outside):
        nearest = gpd.sjoin_nearest(
            outside.to_crs(3857),
            provinces[["PROVINSI", "geometry"]].to_crs(3857),
            how="left",
            distance_col="jarak_m"
        )
        nearest = nearest[~nearest.index.duplicated()].copy()
        nearest["jarak_km"] = nearest["jarak_m"] / 1000
        nearest["status_lokasi"] = "laut, provinsi terdekat"
        limit_km = 200
        far = nearest["jarak_km"] > limit_km
        nearest.loc[far, "status_lokasi"] = "laut lepas"
        nearest.loc[far, "PROVINSI"] = "Laut Lepas"
        nearest = nearest.to_crs("EPSG:4326")

        matched = pd.concat([
            inside[inside["PROVINSI"].notna()].drop(columns=["index_right"], errors="ignore"),
            nearest.drop(columns=["index_right", "jarak_m"], errors="ignore")
        ], axis=0)
    else:
        matched = inside[inside["PROVINSI"].notna()].drop(
            columns=["index_right"], errors="ignore"
        )

    matched = pd.DataFrame(matched.drop(columns=["geometry"], errors="ignore"))
    return matched, provinces

DATA, PROVINCES = load_and_prepare()
PROVINCE_NAMES = sorted(PROVINCES["PROVINSI"].dropna().unique().tolist())
YEARS = sorted(DATA["tahun"].dropna().astype(int).unique().tolist())

def make_chart(fig, height=360):
    # Gunakan ukuran responsif dan tinggi konsisten agar grafik tidak saling menumpuk.
    fig.update_layout(
        template="plotly_white",
        autosize=True,
        height=height,
        margin=dict(l=45, r=25, t=65, b=45),
        font=dict(family="Arial, sans-serif", size=12, color="#34445e"),
        title=dict(font=dict(size=16), x=0.03, xanchor="left"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig.to_html(
        full_html=False, include_plotlyjs="cdn",
        config={"displayModeBar": False, "responsive": True}
    )

def filtered_data():
    year = request.args.get("year", "all")
    province = request.args.get("province", "all")
    d = DATA.copy()
    if year != "all":
        try:
            d = d[d["tahun"] == int(year)]
        except ValueError:
            pass
    if province != "all":
        d = d[d["PROVINSI"] == province]
    return d, year, province

@app.route("/")
def index():
    d, selected_year, selected_province = filtered_data()
    total = int(len(d))
    avg_mag = float(d["mag"].mean()) if total else 0
    avg_depth = float(d["depth"].mean()) if total and d["depth"].notna().any() else 0
    max_mag = float(d["mag"].max()) if total else 0

    yearly = d.groupby("tahun").size().reindex(YEARS, fill_value=0).reset_index()
    yearly.columns = ["Tahun", "Jumlah"]
    fig_year = px.line(yearly, x="Tahun", y="Jumlah", markers=True,
                       title="Tren Gempa Tahunan")
    year_chart = make_chart(fig_year, height=350)

    monthly = d.groupby("bulan").size().reindex(range(1, 13), fill_value=0).reset_index()
    monthly.columns = ["Bulan", "Jumlah"]
    monthly["Nama Bulan"] = monthly["Bulan"].map(lambda x: MONTH_NAMES[int(x)-1])
    fig_month = px.bar(monthly, x="Nama Bulan", y="Jumlah",
                       title="Gempa per Bulan")
    month_chart = make_chart(fig_month, height=350)

    top = d[d["PROVINSI"].isin(PROVINCE_NAMES)].groupby("PROVINSI").size().nlargest(10).sort_values().reset_index()
    top.columns = ["Provinsi", "Jumlah"]
    fig_top = px.bar(top, x="Jumlah", y="Provinsi", orientation="h",
                      title="10 Provinsi Teratas")
    top_chart = make_chart(fig_top, height=420)

    # Peta choropleth provinsi. Jumlah dihitung berdasarkan atribusi lokasi dari EDA.
    freq = d[d["PROVINSI"].isin(PROVINCE_NAMES)].groupby("PROVINSI").size().reset_index(name="jumlah")
    map_data = PROVINCES.merge(freq, on="PROVINSI", how="left")
    map_data["jumlah"] = map_data["jumlah"].fillna(0)
    geojson = json.loads(PROVINCES.to_json())
    fig_map = px.choropleth(
        map_data, geojson=geojson, locations="PROVINSI",
        featureidkey="properties.PROVINSI", color="jumlah",
        color_continuous_scale="OrRd", hover_name="PROVINSI",
        hover_data={"jumlah": True, "PROVINSI": False},
        title="Frekuensi Gempa per Provinsi"
    )
    # Jangan fit hanya ke satu lokasi yang sedang dipilih pada filter.
    # Tetapkan rentang koordinat Indonesia agar seluruh 38 provinsi terlihat.
    fig_map.update_geos(
        visible=False,
        projection_type="mercator",
        projection_scale=1,
        center={"lon": 118, "lat": -2},
        lonaxis_range=[94, 142],
        lataxis_range=[-12, 8],
        showcountries=False,
        showcoastlines=False,
        showland=True,
        landcolor="#f7f9fc"
    )
    fig_map.update_layout(
        height=560,
        margin=dict(l=0, r=0, t=60, b=0),
        coloraxis_colorbar=dict(title="Jumlah", thickness=14, len=0.75)
    )
    map_chart = make_chart(fig_map, height=560)

    # Clustering menggunakan fitur dan transformasi yang sama dengan notebook.
    cluster_table = (
        DATA[DATA["PROVINSI"].isin(PROVINCE_NAMES)]
        .groupby("PROVINSI")
        .agg(jumlah_gempa=("mag", "count"),
             rata_magnitudo=("mag", "mean"),
             rata_kedalaman=("depth", "mean"),
             gempa_m5=("mag", lambda x: (x >= 5).sum()))
        .reset_index()
    )
    cluster_table = cluster_table.dropna().copy()
    if len(cluster_table) >= 3:
        features = cluster_table[["jumlah_gempa", "rata_magnitudo", "rata_kedalaman", "gempa_m5"]].copy()
        features["jumlah_gempa"] = np.log1p(features["jumlah_gempa"])
        features["gempa_m5"] = np.log1p(features["gempa_m5"])
        scaled = RobustScaler().fit_transform(features)
        cluster_table["Cluster"] = KMeans(n_clusters=3, random_state=42, n_init=20).fit_predict(scaled)
        cluster_counts = cluster_table["Cluster"].value_counts().sort_index().reset_index()
        cluster_counts.columns = ["Cluster", "Jumlah Provinsi"]
        fig_cluster = px.bar(cluster_counts, x="Cluster", y="Jumlah Provinsi",
                             title="Jumlah Provinsi pada Setiap Cluster",
                             color="Cluster", color_continuous_scale="Teal")
        cluster_chart = make_chart(fig_cluster, height=360)
    else:
        cluster_chart = "<p>Data provinsi belum cukup untuk clustering.</p>"

    # Tabel ringkas data terbaru sesuai filter.
    table_cols = ["time", "PROVINSI", "place", "mag", "depth", "status_lokasi"]
    table = d.sort_values("time", ascending=False)[table_cols].head(100).copy()
    table["time"] = table["time"].dt.strftime("%d-%m-%Y %H:%M")
    table = table.rename(columns={"time": "Waktu", "PROVINSI": "Provinsi",
                                  "place": "Lokasi", "mag": "Magnitudo",
                                  "depth": "Kedalaman (km)", "status_lokasi": "Status Lokasi"})
    table_html = table.to_html(index=False, classes="data-table", border=0, na_rep="-")

    return render_template(
        "index.html", total=f"{total:,}".replace(",", "."),
        avg_mag=f"{avg_mag:.2f}", avg_depth=f"{avg_depth:.1f}",
        max_mag=f"{max_mag:.1f}", year_chart=year_chart,
        month_chart=month_chart, top_chart=top_chart,
        map_chart=map_chart, cluster_chart=cluster_chart,
        years=YEARS, provinces=PROVINCE_NAMES,
        selected_year=selected_year, selected_province=selected_province,
        table_html=table_html
    )

if __name__ == "__main__":
    app.run(debug=True)
