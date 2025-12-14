import json
import argparse
from pathlib import Path

import pandas as pd


def main(data_dir: str, out_dir: str):
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)

    processed_dir = out_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    # --- We work only with our own dataset (Neptun code) ---
    neptun_code = "YH6M5S"

    # IMPORTANT:
    # Docker run:
    #   -v C:\Users\Adam\Desktop\bullflagdetector:/app/data
    # Inside container this becomes:
    #   /app/data/YH6M5S/...
    base_dir = data_dir / neptun_code

    print(f"[DATA] Using dataset from: {base_dir}")

    if not base_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {base_dir}")

    # --- Load label file ---
    label_file = base_dir / f"{neptun_code}_labels.json"
    if not label_file.exists():
        raise FileNotFoundError(f"Label JSON file not found: {label_file}")

    with open(label_file, "r", encoding="utf-8") as f:
        labels = json.load(f)

    # --- Find annotated CSV (from Label Studio metadata) ---
    task = labels[0]
    uploaded = task["file_upload"]
    csv_name = uploaded.split("-", 1)[-1]
    price_csv = base_dir / csv_name

    if not price_csv.exists():
        raise FileNotFoundError(f"Annotated CSV not found: {price_csv}")

    print(f"[DATA] Using annotated time series: {price_csv.name}")

    # --- Load CSV (Unix ms → datetime) ---
    df = pd.read_csv(price_csv)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")

    print(f"[DATA] Loaded time series with {len(df)} rows")

    samples = []

    # --- Extract annotated segments ---
    for ann in task.get("annotations", []):
        for res in ann.get("result", []):
            value = res.get("value", {})

            start_str = value.get("start")
            end_str = value.get("end")
            tags = value.get("timeserieslabels", [])

            if not start_str or not end_str:
                continue

            start = pd.to_datetime(start_str)
            end = pd.to_datetime(end_str)

            segment = df[
                (df["timestamp"] >= start) &
                (df["timestamp"] <= end)
            ].copy()

            if segment.empty:
                continue

            samples.append({
                "start": start_str,
                "end": end_str,
                "label": "_".join(tags),
                "length": len(segment)
            })

            fname = f"segment_{len(samples):03d}.csv"
            segment.to_csv(processed_dir / fname, index=False)

    # --- Save metadata ---
    meta = {
        "neptun_code": neptun_code,
        "base_csv": price_csv.name,
        "num_segments": len(samples),
        "segments": samples
    }

    with open(processed_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[DATA] Saved {len(samples)} segments")
    print(f"[DATA] Metadata written to {processed_dir / 'meta.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    main(args.data_dir, args.out_dir)
