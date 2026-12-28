import hashlib
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/DATASET")
OUT_CSV = Path("features/clean_manifest.csv")
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)


def get_md5(filepath: Path) -> str:
    return hashlib.md5(filepath.read_bytes()).hexdigest()


def main():
    records = []
    train_hashes = {}

    for cls in ["O", "R"]:
        folder = DATA_DIR / "TRAIN" / cls
        for img_path in sorted(folder.iterdir()):
            if img_path.is_file():
                h = get_md5(img_path)
                train_hashes.setdefault(h, []).append(str(img_path))
                records.append({
                    "path": str(img_path),
                    "split": "TRAIN",
                    "label": cls,
                    "md5": h,
                    "is_leak": False
                })

    leaked_examples = []
    leak_count = 0
    for cls in ["O", "R"]:
        folder = DATA_DIR / "TEST" / cls
        for img_path in sorted(folder.iterdir()):
            if img_path.is_file():
                h = get_md5(img_path)
                is_leak = h in train_hashes
                if is_leak:
                    leak_count += 1
                    if len(leaked_examples) < 5:
                        leaked_examples.append((str(img_path), train_hashes[h][0]))
                records.append({
                    "path": str(img_path),
                    "split": "TEST",
                    "label": cls,
                    "md5": h,
                    "is_leak": is_leak
                })

    df = pd.DataFrame(records)
    print("\n--- DATASET AUDIT REPORT ---")
    print(f"Total TRAIN images: {(df['split'] == 'TRAIN').sum()}")
    print(f"Total TEST images:  {(df['split'] == 'TEST').sum()}")
    print(f"Exact TEST duplicates found in TRAIN (LEAKS): {leak_count}")

    if leaked_examples:
        print("\nSample proof (TEST file == TRAIN file):")
        for test_p, train_p in leaked_examples:
            print(f"  {test_p}  ==  {train_p}")

    clean_df = df[~df["is_leak"]].copy()
    clean_df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved clean manifest to: {OUT_CSV}")
    print(f"Clean TRAIN: {(clean_df['split'] == 'TRAIN').sum()} | Clean TEST: {(clean_df['split'] == 'TEST').sum()}")


if __name__ == "__main__":
    main()