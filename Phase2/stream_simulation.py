"""
Stage 2: Real-Time IoT Energy Consumption Stream Simulation
Loads the approved Phase 2 pipeline artifact and replays data/test_stream.csv
row by row without ever passing target_next_10min as a model input.
"""

import argparse
import csv
import math
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def parse_args():
    """Parse command-line options for the stream simulation."""
    parser = argparse.ArgumentParser(
        description="Simulate streaming 10-minute appliance energy predictions."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/best_phase2_pipeline.joblib",
        help="Path to the saved Phase 2 joblib model artifact.",
    )
    parser.add_argument(
        "--stream-path",
        type=str,
        default="data/test_stream.csv",
        help="Path to the chronological test stream CSV file.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Delay in seconds between streamed rows (default: 0.5, use 0.0 for fast testing).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional limit on number of rows to process (default: all rows).",
    )
    return parser.parse_args()


def run_simulation(model_path, stream_path, delay=0.5, max_rows=None):
    """Run row-by-row inference and compute final regression metrics."""
    # 1. Load the saved model artifact
    artifact_file = Path(model_path)
    if not artifact_file.exists():
        raise FileNotFoundError(f"Model artifact not found: {artifact_file}")

    artifact = joblib.load(artifact_file)
    pipeline = artifact["pipeline"]
    feature_names = list(artifact["feature_names"])
    target_name = artifact.get("target_name", "target_next_10min")
    expected_rows = artifact.get("test_rows", 3947)

    # Verify exact 30 features from the saved artifact
    if len(feature_names) != 30:
        raise ValueError(f"Expected 30 features in artifact, found {len(feature_names)}")
    if target_name in feature_names:
        raise ValueError(f"Target column '{target_name}' must never be in model features!")

    print("=" * 78)
    print("IoT Appliance Energy Stream Simulation (Stage 2)")
    print("=" * 78)
    print(f"Loaded Model   : {artifact.get('model_name', 'Pipeline')} (alpha={artifact.get('best_alpha')})")
    print(f"Model Artifact : {artifact_file}")
    print(f"Stream Source  : {stream_path}")
    print(f"Input Features : {len(feature_names)} exact features loaded from artifact")
    print(f"Target Column  : {target_name} (excluded from model inputs)")
    print(f"Stream Delay   : {delay:.2f} seconds per observation")
    print("-" * 78)
    print(f"{'Row':>5} | {'Timestamp':<19} | {'Actual (Wh)':>11} | {'Predicted (Wh)':>14} | {'Abs Error (Wh)':>14}")
    print("-" * 78)

    # 2. Read data/test_stream.csv row by row
    stream_file = Path(stream_path)
    if not stream_file.exists():
        raise FileNotFoundError(f"Stream CSV file not found: {stream_file}")

    actual_values = []
    predicted_values = []
    rows_processed = 0

    with stream_file.open(mode="r", encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)

        for row_idx, row in enumerate(reader, start=1):
            if max_rows is not None and rows_processed >= max_rows:
                break

            timestamp = row["date"]

            # 3 & 4. Build input strictly from the 30 artifact features (never target_next_10min)
            feature_row = [[float(row[col]) for col in feature_names]]
            X_single = pd.DataFrame(feature_row, columns=feature_names)

            # Predict next 10-minute consumption
            predicted_wh = float(pipeline.predict(X_single)[0])

            # 4. Access target_next_10min ONLY AFTER prediction for evaluation
            actual_wh = float(row[target_name])
            abs_error = abs(actual_wh - predicted_wh)

            actual_values.append(actual_wh)
            predicted_values.append(predicted_wh)
            rows_processed += 1

            # 6. Display timestamp, actual value, predicted value, and absolute error
            print(
                f"{row_idx:5d} | {timestamp:<19} | {actual_wh:11.2f} | "
                f"{predicted_wh:14.2f} | {abs_error:14.2f}"
            )

            # 5. Simulate arrival delay between sensor readings
            if delay > 0:
                time.sleep(delay)

    # 7 & 8. Calculate final MAE, MSE, RMSE, and R² safely
    print("-" * 78)
    if rows_processed == 0:
        print("No rows were processed. Metrics cannot be computed.")
        return

    y_true = np.array(actual_values, dtype=float)
    y_pred = np.array(predicted_values, dtype=float)

    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(math.sqrt(mse))

    # Handle R² safely when fewer than 2 predictions are available
    if rows_processed < 2:
        r2_display = "N/A (requires at least 2 predictions)"
    else:
        r2 = float(r2_score(y_true, y_pred))
        r2_display = f"{r2:.4f}"

    # 9. Verify row count against expected 3,947 rows
    row_check_status = (
        f"VERIFIED ({rows_processed:,} / {expected_rows:,} rows processed)"
        if rows_processed == expected_rows
        else f"PARTIAL RUN ({rows_processed:,} / {expected_rows:,} rows processed)"
    )

    print("Final Stream Evaluation Summary")
    print("-" * 78)
    print(f"Row Verification : {row_check_status}")
    print(f"MAE              : {mae:.4f} Wh")
    print(f"MSE              : {mse:.4f} Wh²")
    print(f"RMSE             : {rmse:.4f} Wh")
    print(f"R²               : {r2_display}")
    print("=" * 78)


if __name__ == "__main__":
    args = parse_args()
    run_simulation(
        model_path=args.model_path,
        stream_path=args.stream_path,
        delay=args.delay,
        max_rows=args.max_rows,
    )
