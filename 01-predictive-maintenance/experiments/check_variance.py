"""
experiments/check_variance.py
Calculates the variance and standard deviation of the capped FD001 training targets.
"""
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "01-predictive-maintenance"))

from src.data.cmapss_loader import load_cmapss_subset

def main():
    data_dir = REPO_ROOT / "data/raw/cmapss"
    train_df, _, _ = load_cmapss_subset(subset="FD001", data_dir=data_dir, max_rul=125.0)
    
    y = train_df["rul"].to_numpy()
    
    variance = np.var(y)
    std_dev = np.std(y)
    
    print(f"Capped Training Variance:           {variance:.4f}")
    print(f"Capped Training Standard Deviation: {std_dev:.4f}")

if __name__ == "__main__":
    main()