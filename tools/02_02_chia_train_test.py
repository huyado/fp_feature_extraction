import os
import pandas as pd
from sklearn.model_selection import train_test_split

INPUT_CSV = r"D:/University/10th semester/Final project/Code/pose_estimate/data/raw_keypoints/HUY_HAR.csv"
OUTPUT_DIR = r"D:/University/10th semester/Final project/Code/pose_estimate/data/domain_split/huy_har"
TRAIN_CSV = os.path.join(OUTPUT_DIR,"HUY_HAR_train.csv")
TEST_CSV = os.path.join(OUTPUT_DIR,"HUY_HAR_test.csv")
SUMMARY_CSV = os.path.join(OUTPUT_DIR,"HUY_HAR_split_summary.csv")

TEST_SIZE = 0.2
RANDOM_STATE = 42
LABEL_MAP = {
    0: "walking",
    1: "standing",
    2: "standing up",
    3: "sitting",
    4: "sitting down",
    5: "lying",
    6: "falling"
}

os.makedirs(OUTPUT_DIR, exist_ok=True)
df = pd.read_csv(INPUT_CSV, low_memory=False)
print("Dataset shape:", df.shape)
print("Total videos:", df["video"].nunique())
required_cols = ["video", "label"]
for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"CSV thiếu cột bắt buộc: {col}")

keypoint_cols = []
for i in range(33):
    keypoint_cols.extend([
        f"x{i}",
        f"y{i}",
        f"z{i}"
    ])

missing_keypoint_cols = [
    col for col in keypoint_cols
    if col not in df.columns
]

if missing_keypoint_cols:
    raise ValueError(
        f"CSV thiếu các cột keypoint: {missing_keypoint_cols}"
    )

video_label_check = (df.groupby("video")["label"].nunique().reset_index(name="num_labels"))
multi_label_videos = video_label_check[video_label_check["num_labels"] > 1]

if len(multi_label_videos) > 0:
    print("\nCác video có nhiều hơn 1 nhãn:")
    print(multi_label_videos.head(20))

    raise ValueError(
        "Dataset này có video chứa nhiều nhãn. "
        "Với thí nghiệm HUY_HAR isolated, cần dùng file đã tách video theo từng hành động."
    )

video_df = (
    df.groupby("video")
    .agg(
        label=("label", "first"),
        num_frames=("label", "size")
    )
    .reset_index()
)

video_df["class_name"] = video_df["label"].map(LABEL_MAP)

print("\n===== VIDEO LEVEL DATA =====")
print(video_df.head())

print("\nVideo distribution by class:")
print(video_df["label"].value_counts().sort_index())

video_count_by_label = video_df["label"].value_counts()
rare_labels = video_count_by_label[
    video_count_by_label < 2
]

if len(rare_labels) > 0:
    print("\nCác lớp có ít hơn 2 video:")
    print(rare_labels)
    raise ValueError(
        "Không thể chia stratify vì có lớp có ít hơn 2 video."
    )

train_videos, test_videos = train_test_split(
    video_df,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=video_df["label"]
)

train_video_names = set(train_videos["video"])
test_video_names = set(test_videos["video"])

# Kiểm tra không trùng video
overlap_videos = train_video_names.intersection(test_video_names)

if len(overlap_videos) > 0:
    raise ValueError(
        f"Có video bị trùng giữa train và test: {overlap_videos}"
    )

train_df = df[df["video"].isin(train_video_names)].copy()
test_df = df[df["video"].isin(test_video_names)].copy()

# Reset index cho sạch file
train_df = train_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

train_df.to_csv(TRAIN_CSV, index=False)
test_df.to_csv(TEST_CSV, index=False)

print("\n===== SAVED DATASET =====")
print("Train CSV:", TRAIN_CSV)
print("Test CSV :", TEST_CSV)

print("\nTrain shape:", train_df.shape)
print("Test shape :", test_df.shape)

print("\nTrain videos:", train_df["video"].nunique())
print("Test videos :", test_df["video"].nunique())

def make_summary(split_name, data_df):
    summary = (
        data_df.groupby("label")
        .agg(
            num_frames=("label", "size"),
            num_videos=("video", "nunique")
        )
        .reset_index()
    )

    summary["class_name"] = summary["label"].map(LABEL_MAP)
    summary["split"] = split_name

    return summary[
        [
            "split",
            "label",
            "class_name",
            "num_videos",
            "num_frames"
        ]
    ]

train_summary = make_summary("train",train_df)
test_summary = make_summary("test",test_df)
summary_df = pd.concat([train_summary,test_summary],ignore_index=True)
summary_df.to_csv(SUMMARY_CSV,index=False)

print("\n===== SPLIT SUMMARY =====")
print(summary_df)
print("\nSummary CSV:", SUMMARY_CSV)

print("\n===== FINAL CHECK =====")
print("Train label distribution:")
print(train_df["label"].value_counts().sort_index())
print("\nTest label distribution:")
print(test_df["label"].value_counts().sort_index())
print("\nNo video overlap:", len(overlap_videos) == 0)