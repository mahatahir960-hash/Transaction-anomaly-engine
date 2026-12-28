"""Project-specific feature engineering over a pandas DataFrame."""
import numpy as np
import pandas as pd

def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    d=frame.copy()
    if d.empty: return d
    d["amount_to_baseline"] = d.amount / d.baseline_amount.clip(lower=1)
    d["anomaly_score"] = (0.65*((d.amount_to_baseline-1).clip(0,8)/8) + 0.35*d.txns_1h.clip(0,15)/15).clip(0,1)
    d["is_anomaly"] = d.anomaly_score >= .55
    return d
