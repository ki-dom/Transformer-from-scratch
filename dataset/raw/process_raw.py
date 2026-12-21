from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parent
OUT_DIR = RAW_DIR.parent / "processed"
MAX_LEN = 100
SPLITS = ("train", "valid", "test")


def process_split(split):
    src_path = RAW_DIR / f"{split}.parquet"
    dst_path = OUT_DIR / f"{split}.parquet"

    df = pd.read_parquet(src_path)
    zh_len = df["translation"].map(lambda x: len(x["zh"]))
    en_len = df["translation"].map(lambda x: len(x["en"]))
    filtered = df[(zh_len <= MAX_LEN) & (en_len <= MAX_LEN)].reset_index(drop=True)
    print(f"{split}: {len(df)} -> {len(filtered)}")
    filtered.to_parquet(dst_path, index=False)
    print(f"saved {dst_path}")


if __name__ == "__main__":
    print(Path(__file__))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        process_split(split)
