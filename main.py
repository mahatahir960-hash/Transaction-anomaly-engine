"""Small reproducible portfolio project using synthetic, non-sensitive data."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

def detect(seed=42):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(300, 3))
    x[-8:] += 7
    labels = IsolationForest(contamination=0.04, random_state=seed).fit_predict(x)
    return pd.DataFrame(x, columns=["amount", "frequency", "velocity"]).assign(anomaly=labels == -1)

def run():
    frame = detect()
    print(f"Flagged {frame.anomaly.sum()} / {len(frame)} observations")
    print(frame[frame.anomaly].head().to_string(index=False))

if __name__ == "__main__":
    run()
