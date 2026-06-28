import glob
import pandas as pd

GOLD = "/app/datamart/gold"

feature_files = sorted(glob.glob(f"{GOLD}/feature_store/*.parquet"))
label_files = sorted(glob.glob(f"{GOLD}/label_store/*.parquet"))

print(f"feature partitions: {len(feature_files)}")
print(f"label partitions:   {len(label_files)}")

if feature_files:
    feat = pd.concat([pd.read_parquet(f) for f in feature_files], ignore_index=True)
    feat['snapshot_date'] = pd.to_datetime(feat['snapshot_date'])
    print(f"\nfeature_store: {len(feat)} rows, {feat['customer_id'].nunique()} unique customers")
    print(f"dates: {sorted(feat['snapshot_date'].dt.date.unique())}")
else:
    print("feature_store is empty!")

if label_files:
    lab = pd.concat([pd.read_parquet(f) for f in label_files], ignore_index=True)
    lab['snapshot_date'] = pd.to_datetime(lab['snapshot_date'])
    print(f"\nlabel_store: {len(lab)} rows, {lab['customer_id'].nunique()} unique customers")
    print(f"dates: {sorted(lab['snapshot_date'].dt.date.unique())}")
    print(f"label distribution:\n{lab['label'].value_counts()}")
else:
    print("label_store is empty!")

if feature_files and label_files:
    overlap_ids = set(feat['customer_id']) & set(lab['customer_id'])
    print(f"\ncustomer_id overlap: {len(overlap_ids)}")
    joined = feat.merge(lab[['customer_id', 'snapshot_date', 'label']], on=['customer_id', 'snapshot_date'])
    print(f"inner join on [customer_id, snapshot_date]: {len(joined)} rows")
