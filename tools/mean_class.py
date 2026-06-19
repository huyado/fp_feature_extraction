import pandas as pd
import matplotlib.pyplot as plt

# ==============================
# PATH
# ==============================
CSV_PATH = r"D:/University/10 semester/Final project/Code/feature_extraction/data/raw_keypoints/full_dataset.csv"

# FPS của video
FPS = 30

# ==============================
# LABEL MAP
# ==============================
label_map = {
    0: "walking",
    1: "standing",
    2: "standing_up",
    3: "sitting",
    4: "sitting_down",
    5: "lying",
    6: "falling"
}

# ==============================
# LOAD DATA
# ==============================
df = pd.read_csv(CSV_PATH, low_memory=False)

print("Dataset shape:", df.shape)
print("Total videos:", df["video"].nunique())

# ==============================
# TÍNH SỐ FRAME CỦA MỖI VIDEO
# ==============================
video_lengths = (
    df.groupby(["video", "label"])
    .size()
    .reset_index(name="num_frames")
)

# đổi label số thành tên lớp
video_lengths["class_name"] = video_lengths["label"].map(label_map)

# đổi sang thời gian (giây)
video_lengths["duration_sec"] = video_lengths["num_frames"] / FPS

# ==============================
# TÍNH TRUNG BÌNH THEO LỚP
# ==============================
class_avg = (
    video_lengths.groupby("class_name")
    .agg(
        avg_frames=("num_frames", "mean"),
        avg_seconds=("duration_sec", "mean")
    )
    .reset_index()
)

# sắp xếp theo thứ tự label_map
class_order = [label_map[i] for i in sorted(label_map.keys())]
class_avg["class_name"] = pd.Categorical(class_avg["class_name"], categories=class_order, ordered=True)
class_avg = class_avg.sort_values("class_name")

print("\n===== ĐỘ DÀI TRUNG BÌNH THEO LỚP =====")
print(class_avg)

# ==============================
# VẼ BIỂU ĐỒ 1: FRAME TRUNG BÌNH
# ==============================
plt.figure(figsize=(10, 6))
bars = plt.bar(class_avg["class_name"], class_avg["avg_frames"])

plt.title("Độ dài trung bình của mỗi lớp dữ liệu (khung hình)")
plt.xlabel("Lớp dữ liệu")
plt.ylabel("Số khung hình trung bình")
plt.xticks(rotation=30)

# hiện giá trị trên cột
for bar in bars:
    y = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, y + 1, f"{y:.1f}",
             ha='center', va='bottom')

plt.tight_layout()
plt.show()

# ==============================
# VẼ BIỂU ĐỒ 2: THỜI GIAN TRUNG BÌNH
# ==============================
plt.figure(figsize=(10, 6))
bars = plt.bar(class_avg["class_name"], class_avg["avg_seconds"])

plt.title("Độ dài trung bình của mỗi lớp dữ liệu (giây)")
plt.xlabel("Lớp dữ liệu")
plt.ylabel("Thời gian trung bình (giây)")
plt.xticks(rotation=30)

# hiện giá trị trên cột
for bar in bars:
    y = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, y + 0.01, f"{y:.2f}",
             ha='center', va='bottom')

plt.tight_layout()
plt.show()