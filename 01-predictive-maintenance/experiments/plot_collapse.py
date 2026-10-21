"""
experiments/plot_collapse.py
Generates a scatter plot comparing the collapsed LSTM (flat prediction) 
vs the working scaled LSTM to visually explain the target-scaling fix.
"""
import sys
from pathlib import Path
import numpy as np
import polars as pl
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "01-predictive-maintenance"))

from src.data.cmapss_loader import load_cmapss_subset

def generate_scatter_plot():
    data_dir = REPO_ROOT / "data/raw/cmapss"
    
    # Load uncapped test truth to get the full 7-145 cycle range for the X-axis
    _, _, test_truth = load_cmapss_subset(data_dir=data_dir, subset="FD001", max_rul=1000.0)
    
    if isinstance(test_truth, pl.DataFrame):
        y_true = test_truth["rul"].to_numpy()
    else:
        y_true = np.array(test_truth).flatten()
        
    # 1. Load the working model's predictions (Scaled Run, Seed 42)
    preds_scaled_path = REPO_ROOT / "01-predictive-maintenance/predictions/lstm_fd001_seed_42.npy"
    if not preds_scaled_path.exists():
        print(f"Error: Could not find {preds_scaled_path}")
        return
    preds_scaled = np.load(preds_scaled_path)
    
    # 2. Reconstruct the broken model's predictions (Recorded at 79.9896)
    preds_broken = np.full_like(y_true, 79.9896)

    # 3. Create the Plot
    plt.figure(figsize=(10, 8))
    
    # Diagonal Reference Line
    max_val = max(y_true.max(), preds_scaled.max()) + 10
    plt.plot([0, max_val], [0, max_val], color='black', linestyle='--', alpha=0.5, label='Perfect prediction')
    
    # Broken Model Scatter
    plt.scatter(
        y_true, preds_broken, 
        color='#e74c3c', alpha=0.7, edgecolor='white', s=60,
        label='Broken LSTM (Unscaled targets)\n*Reconstructed from the recorded constant 79.9896'
    )
    
    # Working Model Scatter
    plt.scatter(
        y_true, preds_scaled, 
        color='#2ecc71', alpha=0.7, edgecolor='white', s=60,
        label='Scaled-target run (one seed, uncommitted code)'
    )
    
    plt.xlabel('True Remaining Useful Life (Cycles)', fontsize=12, fontweight='bold')
    plt.ylabel('Predicted Remaining Useful Life', fontsize=12, fontweight='bold')
    plt.title('Two LSTM runs, same 100 test engines: before and after dividing targets by 125', fontsize=14, fontweight='bold', pad=15)
    
    # Formatting
    plt.xlim(0, max_val)
    plt.ylim(0, max_val)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.legend(loc='upper left', fontsize=11, framealpha=0.9)
    
    # Save the figure
    out_dir = REPO_ROOT / "01-predictive-maintenance/figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "lstm_collapse_scatter.png"
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Plot successfully saved to: {out_path}")

if __name__ == "__main__":
    generate_scatter_plot()