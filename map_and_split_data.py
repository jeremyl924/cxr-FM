import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

NPZ_FILE, CSV_FILE, OUTPUT_DIR = "nih_cxr_embeddings.npz", "sample_labels.csv", "splits"
LABEL_COL, RANDOM_SEED = "Finding Labels", 42
TRAIN_FRAC = 0.70

out_dir = Path(OUTPUT_DIR)
out_dir.mkdir(exist_ok=True)

npz = np.load(NPZ_FILE, allow_pickle=True)
emb_all, ids_all = npz["embeddings"], npz["image_ids"]

df = pd.read_csv(CSV_FILE)
df["image_id"] = df["Image Index"].str.replace(r"\.(png|jpg|jpeg)$", "", regex=True)

mapping_df = pd.DataFrame({"image_id": ids_all, "emb_idx": np.arange(len(ids_all))})
merged = mapping_df.merge(df, on="image_id")

embeddings = emb_all[merged["emb_idx"].values]
image_ids = merged["image_id"].values

labels_df = merged[LABEL_COL].fillna("No Finding").str.get_dummies(sep="|")
label_matrix = labels_df.values
label_names = labels_df.columns.values

indices = np.arange(len(image_ids))
idx_train, idx_temp = train_test_split(indices, train_size=TRAIN_FRAC, random_state=RANDOM_SEED)
idx_val, idx_test = train_test_split(idx_temp, train_size=0.5, random_state=RANDOM_SEED)

splits = {"train": idx_train, "val": idx_val, "test": idx_test}

for name, idx in splits.items():
    np.savez_compressed(
        out_dir / f"{name}.npz",
        embeddings=embeddings[idx],
        image_ids=image_ids[idx],
        labels=label_matrix[idx],
        label_names=label_names
    )

merged["split"] = ""
for name, idx in splits.items():
    merged.loc[idx, "split"] = name

merged.drop(columns=["emb_idx", "Image Index"]).to_csv(out_dir / "split_labels.csv", index=False)
print(f"Done. Files saved to {OUTPUT_DIR}/")