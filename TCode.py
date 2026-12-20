import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates 

warnings.filterwarnings("ignore")

# ==============================================================================
# BƯỚC 1: KHAI BÁO CẤU HÌNH VÀ ĐỌC DỮ LIỆU TỪ 4 TRẠM QUAN TRẮC
# ==============================================================================
STATIONS_CONFIG = {
    "Luu Quang Vu (HN)": {
        "filepath": "d:\\Dataset\\46,Lưu Quang Vũ 2026.csv",
        "city": "Hà Nội",
        "color": "#1f77b4",
    },
    "Dragon (HN)": {
        "filepath": "d:\\Dataset\\Dragon Hà Nội.csv",
        "city": "Hà Nội",
        "color": "#ff7f0e",
    },
    "Minh Khai - Bac Tu Liem (HN)": {
        "filepath": "d:\\Dataset\\Minh Khai-Bắc Từ Liêm 2026.csv",
        "city": "Hà Nội",
        "color": "#2ca02c",
    },
    "CMT8 (HCM)": {
        "filepath": "d:\\Dataset\\CMT8,HCM.csv",
        "city": "TP. Hồ Chí Minh",
        "color": "#d62728",
    },
}

DAY_NAMES_VI = {
    0: "Thứ 2",
    1: "Thứ 3",
    2: "Thứ 4",
    3: "Thứ 5",
    4: "Thứ 6",
    5: "Thứ 7",
    6: "Chủ nhật",
}


def load_station_datasets(config: dict) -> dict:
    """Đọc dữ liệu từ danh sách tệp CSV của 4 trạm quan trắc không khí."""
    print("=" * 80)
    print("BƯỚC 1: ĐỌC DỮ LIỆU TỪ CÁC TRẠM QUAN TRẮC")
    print("=" * 80)
    datasets = {}
    for station_name, info in config.items():
        path = info["filepath"]
        if not os.path.exists(path):
            raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu: {path}")
        df = pd.read_csv(path)
        df["station"] = station_name
        df["city"] = info["city"]
        datasets[station_name] = df
        print(f"[OK] Đã đọc trạm '{station_name}' ({info['city']}): {df.shape[0]} dòng, {df.shape[1]} cột.")
    return datasets


# ==============================================================================
# BƯỚC 2: KHÁM PHÁ DỮ LIỆU BAN ĐẦU (EXPLORATORY DATA ANALYSIS - EDA)
# ==============================================================================
def explore_datasets(datasets: dict) -> None:
    """Kiểm tra cấu trúc, kiểu dữ liệu, giá trị thiếu và thống kê mô tả sơ bộ."""
    print("\n" + "=" * 80)
    print("BƯỚC 2: KHÁM PHÁ DỮ LIỆU (EDA)")
    print("=" * 80)
    for station_name, df in datasets.items():
        print(f"\n--- Trạm: {station_name} ---")
        print(f"Kích thước dữ liệu: {df.shape}")
        print(f"Các chỉ số (parameter) đo được: {df['parameter'].unique().tolist()}")

        missing_counts = df.isnull().sum()
        missing_cols = missing_counts[missing_counts > 0]
        if len(missing_cols) > 0:
            print("Các cột có dữ liệu bị thiếu (NaN):")
            for col, cnt in missing_cols.items():
                pct = (cnt / len(df)) * 100
                print(f"  - {col}: {cnt} dòng ({pct:.2f}%)")
        else:
            print("Không có dữ liệu bị thiếu.")

        # Thống kê mô tả bằng NumPy & Pandas cho từng chỉ số tại trạm
        summary = df.groupby(["parameter", "unit"])["value"].agg(
            so_luong="count",
            gia_tri_thieu=lambda s: s.isnull().sum(),
            trung_binh="mean",
            do_lech_chuan="std",
            trung_vi="median",
            nho_nhat="min",
            lon_nhat="max",
        )
        print("Thống kê mô tả theo từng thông số:")
        print(summary.round(2))


# ==============================================================================
# BƯỚC 3: LÀM SẠCH DỮ LIỆU (DATA CLEANING & PREPROCESSING)
# ==============================================================================
def clean_datasets(datasets: dict, missing_strategy: str = "mean") -> dict:
    """
    Làm sạch dữ liệu cho từng trạm:
    1. Xóa các cột rỗng hoàn toàn (100% NaN như country_iso, isMobile, isMonitor).
    2. Chuẩn hóa cột thời gian địa phương (datetimeLocal) và trích xuất giờ, thứ, ngày, tháng.
    3. Loại bỏ các bản ghi trùng lặp theo (parameter, datetimeLocal) và giá trị âm vô lý.
    4. Xử lý dữ liệu bị thiếu ở cột 'value' bằng cách điền giá trị trung bình theo từng chất
       (hoặc xóa dòng thiếu nếu missing_strategy == 'drop').
    """
    print("\n" + "=" * 80)
    print(f"BƯỚC 3: LÀM SẠCH DỮ LIỆU (Chiến lược xử lý thiếu: '{missing_strategy}')")
    print("=" * 80)
    cleaned_datasets = {}

    for station_name, raw_df in datasets.items():
        df = raw_df.copy()
        initial_rows = len(df)

        # 3.1. Xóa các cột bị thiếu 100% dữ liệu
        empty_cols = [col for col in df.columns if df[col].isnull().all()]
        df.drop(columns=empty_cols, inplace=True)

        # 3.2. Chuyển đổi cột thời gian và trích xuất các đặc trưng thời gian
        df["datetimeLocal"] = pd.to_datetime(df["datetimeLocal"])
        df.sort_values(by=["parameter", "datetimeLocal"], inplace=True)
        df["hour"] = df["datetimeLocal"].dt.hour
        df["dayofweek"] = df["datetimeLocal"].dt.dayofweek
        df["day_name"] = df["dayofweek"].map(DAY_NAMES_VI)
        df["date"] = df["datetimeLocal"].dt.date
        df["month"] = df["datetimeLocal"].dt.month

        # 3.3. Loại bỏ bản ghi trùng lặp và giá trị nồng độ âm bất thường (nếu có)
        dup_count = df.duplicated(subset=["parameter", "datetimeLocal"]).sum()
        if dup_count > 0:
            df.drop_duplicates(subset=["parameter", "datetimeLocal"], keep="first", inplace=True)

        neg_mask = df["value"] < 0
        if neg_mask.sum() > 0:
            df.loc[neg_mask, "value"] = np.nan

        # 3.4. Xử lý các giá trị thiếu ở cột 'value'
        missing_before = df["value"].isnull().sum()
        if missing_strategy == "drop":
            df.dropna(subset=["value"], inplace=True)
        elif missing_strategy == "mean":
            df["value"] = df.groupby("parameter")["value"].transform(
                lambda s: s.fillna(np.nanmean(s.values))
            )
            df.dropna(subset=["value"], inplace=True)

        missing_after = df["value"].isnull().sum()
        df.reset_index(drop=True, inplace=True)
        cleaned_datasets[station_name] = df

        print(
            f"[OK] {station_name}: Xóa cột rỗng {empty_cols} | "
            f"Thiếu trước: {missing_before} -> sau: {missing_after} | "
            f"Số dòng: {initial_rows} -> {len(df)}"
        )

    return cleaned_datasets


# ==============================================================================
# BƯỚC 4: PHÂN TÍCH & TRỰC QUAN HÓA TRẢ LỜI CÁC CÂU HỎI NGHIÊN CỨU
# ==============================================================================
def analyze_pollutant_co_variation(cleaned_datasets: dict) -> None:
    """
    Câu hỏi 1: Ở mỗi trạm, các chất gây ô nhiễm có biến động đồng thời không?
    - Tính ma trận tương quan Pearson giữa các chất ô nhiễm tại từng trạm.
    - Vẽ Heatmap tương quan (với trạm đa chỉ số) và chuỗi thời gian (với trạm đơn chỉ số).
    """
    print("\n" + "=" * 80)
    print("CÂU HỎI 1: PHÂN TÍCH SỰ BIẾN ĐỘNG ĐỒNG THỜI GIỮA CÁC CHẤT Ở MỖI TRẠM")
    print("=" * 80)

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    axes = axes.flatten()

    for idx, (station_name, df) in enumerate(cleaned_datasets.items()):
        ax = axes[idx]
        pivot_df = df.pivot_table(index="datetimeLocal", columns="parameter", values="value", aggfunc="mean")
        # Chỉ xét các chất gây ô nhiễm (loại trừ nhiệt độ, độ ẩm ở trạm CMT8)
        pollutant_cols = [c for c in pivot_df.columns if c not in ["temperature", "relativehumidity"]]
        sub_df = pivot_df[pollutant_cols]

        print(f"\n>>> Trạm: {station_name} | Các chất phân tích: {pollutant_cols}")
        if len(pollutant_cols) < 2:
            # Trường hợp trạm Dragon chỉ đo duy nhất PM2.5
            col = pollutant_cols[0]
            series = sub_df[col].dropna()
            ax.plot(series.index, series.values, color="#ff7f0e", alpha=0.45, label="PM2.5 theo giờ")
            ax.set_title(f"{station_name}\n(Chỉ quan trắc 1 thông số: PM2.5)", fontsize=11, fontweight="bold")
            ax.set_ylabel("Nồng độ (µg/m³)")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
            ax.legend(loc="upper right")
            ax.grid(True, linestyle="--", alpha=0.4)
            print(f"  - Trạm chỉ có 1 chỉ số ({col}), không tính tương quan chéo")
        else:
            corr_matrix = sub_df.corr(method="pearson")
            print("  - Ma trận hệ số tương quan Pearson:")
            print(corr_matrix.round(3))

            im = ax.imshow(corr_matrix.values, cmap="RdYlBu_r", vmin=-1, vmax=1)
            ax.set_xticks(np.arange(len(pollutant_cols)))
            ax.set_yticks(np.arange(len(pollutant_cols)))
            ax.set_xticklabels([c.upper() for c in pollutant_cols], fontsize=9)
            ax.set_yticklabels([c.upper() for c in pollutant_cols], fontsize=9)
            ax.set_title(f"Tương quan các chất - {station_name}", fontsize=11, fontweight="bold")

            for i in range(len(pollutant_cols)):
                for j in range(len(pollutant_cols)):
                    val = corr_matrix.values[i, j]
                    text_color = "white" if abs(val) > 0.55 else "black"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=9)

            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.suptitle("CÂU HỎI 1: TƯƠNG QUAN BIẾN ĐỘNG ĐỒNG THỜI CÁC CHẤT Ô NHIỄM TẠI TỪNG TRẠM", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig("q1_tuong_quan_cac_chat.png")
    plt.show()
    print("\n[Biểu đồ] Đã lưu biểu đồ Câu hỏi 1: 'q1_tuong_quan_cac_chat.png'")


def analyze_intra_station_temporal_patterns(cleaned_datasets: dict) -> None:
    """
    Câu hỏi 2: Có sự chênh lệch giữa các giờ trong ngày, các ngày trong tuần ở mỗi trạm không?
    - Tính nồng độ trung bình và độ lệch chuẩn theo giờ (0-23h) và thứ trong tuần (T2-CN).
    - Vẽ biểu đồ đường theo giờ và biểu đồ cột theo ngày trong tuần cho từng trạm.
    """
    print("\n" + "=" * 80)
    print("CÂU HỎI 2: CHÊNH LỆCH THEO GIỜ TRONG NGÀY VÀ NGÀY TRONG TUẦN Ở MỖI TRẠM")
    print("=" * 80)

    fig, axes = plt.subplots(4, 2, figsize=(15, 16))

    for idx, (station_name, df) in enumerate(cleaned_datasets.items()):
        color = STATIONS_CONFIG[station_name]["color"]
        pm25_df = df[df["parameter"] == "pm25"]

        # 2.1. Thống kê theo giờ trong ngày (0h - 23h)
        hourly_stats = pm25_df.groupby("hour")["value"].agg(["mean", "std"]).reindex(range(24))
        peak_hour = hourly_stats["mean"].idxmax()
        low_hour = hourly_stats["mean"].idxmin()

        # 2.2. Thống kê theo ngày trong tuần (0: Thứ 2 -> 6: Chủ nhật)
        daily_stats = pm25_df.groupby("dayofweek")["value"].agg(["mean", "std"]).reindex(range(7))
        peak_day = DAY_NAMES_VI[daily_stats["mean"].idxmax()]
        low_day = DAY_NAMES_VI[daily_stats["mean"].idxmin()]

        print(f"\n>>> Trạm: {station_name} (Chỉ số PM2.5)")
        print(
            f"  - Theo giờ: Cao điểm lúc {peak_hour}h ({hourly_stats.loc[peak_hour, 'mean']:.2f} µg/m³), "
            f"Thấp điểm lúc {low_hour}h ({hourly_stats.loc[low_hour, 'mean']:.2f} µg/m³), "
            f"Chênh lệch: {hourly_stats['mean'].max() - hourly_stats['mean'].min():.2f} µg/m³"
        )
        print(
            f"  - Theo thứ: Cao nhất vào {peak_day} ({daily_stats['mean'].max():.2f} µg/m³), "
            f"Thấp nhất vào {low_day} ({daily_stats['mean'].min():.2f} µg/m³), "
            f"Chênh lệch: {daily_stats['mean'].max() - daily_stats['mean'].min():.2f} µg/m³"
        )

        # Biểu đồ cột trái: Diễn biến theo 24 giờ
        ax_hour = axes[idx, 0]
        hours = np.arange(24)
        ax_hour.plot(hours, hourly_stats["mean"], marker="o", color=color, linewidth=2, label="PM2.5 trung bình")
        ax_hour.fill_between(
            hours,
            np.maximum(0, hourly_stats["mean"] - hourly_stats["std"]),
            hourly_stats["mean"] + hourly_stats["std"],
            color=color,
            alpha=0.15,
            label="±1 Độ lệch chuẩn",
        )
        ax_hour.set_title(f"{station_name} - PM2.5 theo giờ trong ngày", fontsize=10, fontweight="bold")
        ax_hour.set_xlabel("Giờ trong ngày (0h - 23h)")
        ax_hour.set_ylabel("PM2.5 (µg/m³)")
        ax_hour.set_xticks(range(0, 24, 2))
        ax_hour.grid(True, linestyle="--", alpha=0.4)
        ax_hour.legend(loc="upper right", fontsize=8)

        # Biểu đồ cột phải: Diễn biến theo ngày trong tuần
        ax_day = axes[idx, 1]
        day_labels = [DAY_NAMES_VI[d] for d in range(7)]
        bars = ax_day.bar(day_labels, daily_stats["mean"], color=color, alpha=0.8, edgecolor="black")
        ax_day.set_ylim(0, daily_stats["mean"].max() * 1.18)
        ax_day.set_title(f"{station_name} - PM2.5 theo ngày trong tuần", fontsize=10, fontweight="bold")
        ax_day.set_ylabel("PM2.5 (µg/m³)")
        ax_day.grid(True, axis="y", linestyle="--", alpha=0.4)

        for bar in bars:
            h = bar.get_height()
            ax_day.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=8)

    plt.suptitle("CÂU HỎI 2: BIẾN ĐỘNG PM2.5 THEO GIỜ VÀ NGÀY TRONG TUẦN TẠI TỪNG TRẠM", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig("q2_chenh_lech_gio_ngay_tung_tram.png")
    plt.show()
    plt.close()
    print("\n[Biểu đồ] Đã lưu biểu đồ Câu hỏi 2: 'q2_chenh_lech_gio_ngay_tung_tram.png'")
# ==============================================================================
# HÀM CHÍNH ĐIỀU PHỐI CHƯƠNG TRÌNH
# ==============================================================================
def main():
    # 1. Đọc dữ liệu
    raw_datasets = load_station_datasets(STATIONS_CONFIG)

    # 2. Khám phá dữ liệu
    explore_datasets(raw_datasets)

    # 3. Làm sạch dữ liệu (điền giá trị trung bình cho các giá trị nồng độ bị thiếu)
    cleaned_datasets = clean_datasets(raw_datasets, missing_strategy="mean")

    # 4. Phân tích và trực quan hóa trả lời 2 câu hỏi
    analyze_pollutant_co_variation(cleaned_datasets)
    analyze_intra_station_temporal_patterns(cleaned_datasets)
    compare_stations_across_time(cleaned_datasets)

    print("\n" + "=" * 80)
    print("HOÀN TẤT QUÁ TRÌNH PHÂN TÍCH VÀ XUẤT BIỂU ĐỒ!")
    print("=" * 80)


if __name__ == "__main__":
    main()