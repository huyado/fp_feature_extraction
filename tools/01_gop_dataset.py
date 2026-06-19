import pandas as pd

dataset_01 = (r"D:/University/10th semester/Final project/Code/feature_extraction/output/processed/DVFHAR_full.csv")
dataset_02 = (r"D:/University/10th semester/Final project/Code/feature_extraction/output/feature_extraction/HUYHAR.csv")
output_path = (r"D:/University/10th semester/Final project/Code/feature_extraction/output/processed/DVFHAR_HUYHAR.csv")

df_isolated = pd.read_csv(dataset_01)
df_my = pd.read_csv(dataset_02)

print("Isolated dataset:", df_isolated.shape)
print("My dataset:", df_my.shape)

selected_labels = [0,1,2,3,4,5,6]
df_selected = df_isolated[df_isolated["label"].isin(selected_labels)]
print("\nSelected data:", df_selected.shape)

df_merged = pd.concat([df_my,df_selected],ignore_index=True)
print("\nMerged dataset:", df_merged.shape)

df_merged.to_csv(output_path,index=False)
print("\nDON")
print("Saved:", output_path)
print("\nLABEL DISTRIBUTION")
print(
    df_merged["label"]
    .value_counts()
    .sort_index()
)