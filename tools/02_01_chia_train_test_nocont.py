import pandas as pd
from sklearn.model_selection import train_test_split

csv_path = r"D:/University/10th semester/Final project/Code/feature_extraction/output/processed/DVFHAR_HUYHAR.csv"
train_csv = r"D:/University/10th semester/Final project/Code/feature_extraction/output/processed/train_isolated_DVFHAR_11HUYHAR.csv"
test_csv = r"D:/University/10th semester/Final project/Code/feature_extraction/output/processed/test_isolated_DVFHAR_11HUYHAR.csv"
reserved_continuous_csv = r"D:/University/10th semester/Final project/Code/feature_extraction/output/processed/test_continuous.csv"

LABEL_COL = "label"
VIDEO_COL = "video"
df = pd.read_csv(csv_path, low_memory=False)
continuous_test_videos = [
    "p01_full_cam1",
    "p02_full_cam1",
    "p03_full_cam1",
    "p07_full_cam1",
    "p04_full_cam2"
]

mask_continuous = df[VIDEO_COL].astype(str).str.lower().apply(
    lambda x: any(video.lower() in x for video in continuous_test_videos)
)

df_continuous = df[mask_continuous].copy()
df_remaining = df[~mask_continuous].copy()
video_label_df = (
    df_remaining
    .groupby(VIDEO_COL)[LABEL_COL]
    .agg(lambda x: x.mode()[0])
    .reset_index()
)

video_label_count = (
    df_remaining
    .groupby(VIDEO_COL)[LABEL_COL]
    .nunique()
    .reset_index(name="num_labels")
)

multi_label_videos = video_label_count[video_label_count["num_labels"] > 1]
if len(multi_label_videos) > 0:
    print(multi_label_videos.head(20))
    print("\nCảnh báo: Có video chứa nhiều nhãn. Code vẫn chạy, nhưng nhãn đại diện sẽ lấy theo mode.")

train_video_df, test_video_df = train_test_split(
    video_label_df,
    test_size=0.2,
    random_state=22,
    shuffle=True,
    stratify=video_label_df[LABEL_COL]
)

train_videos = train_video_df[VIDEO_COL].values
test_videos = test_video_df[VIDEO_COL].values

train_df = df_remaining[df_remaining[VIDEO_COL].isin(train_videos)].copy()
test_df = df_remaining[df_remaining[VIDEO_COL].isin(test_videos)].copy()

overlap_train_test = set(train_videos) & set(test_videos)
overlap_train_cont = set(train_videos) & set(df_continuous[VIDEO_COL].unique())
overlap_test_cont = set(test_videos) & set(df_continuous[VIDEO_COL].unique())

print("\nCHECK VIDEO LEAKAGE")
print("Overlap train/test:", len(overlap_train_test))
print("Overlap train/continuous:", len(overlap_train_cont))
print("Overlap test/continuous:", len(overlap_test_cont))

print("\nTRAIN")
print("Videos:", len(train_videos))
print("Rows:", len(train_df))

print("\nTEST")
print("Videos:", len(test_videos))
print("Rows:", len(test_df))

print("\nCONTINUOUS RESERVED")
print("Videos:", df_continuous[VIDEO_COL].nunique())
print("Rows:", len(df_continuous))

print("\nTRAIN VIDEO PER CLASS")
print(train_video_df[LABEL_COL].value_counts().sort_index())

print("\nTEST VIDEO PER CLASS")
print(test_video_df[LABEL_COL].value_counts().sort_index())

print("\nTRAIN ROWS PER CLASS")
print(train_df[LABEL_COL].value_counts().sort_index())

print("\nTEST ROWS PER CLASS")
print(test_df[LABEL_COL].value_counts().sort_index())

print("\nCONTINUOUS ROWS PER CLASS")
print(df_continuous[LABEL_COL].value_counts().sort_index())

train_df.to_csv(train_csv, index=False)
test_df.to_csv(test_csv, index=False)
df_continuous.to_csv(reserved_continuous_csv, index=False)

print("\nSaved:")
print(train_csv)
print(test_csv)
print(reserved_continuous_csv)