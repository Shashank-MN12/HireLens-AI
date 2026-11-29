import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.training import run_experiment

if __name__ == "__main__":
    import pandas as pd
    result = run_experiment()
    print(f"Grouped holdout: {result['train_rows']} train / {result['test_rows']} test rows")
    print(f"Role groups overlap: {result['groups_overlap']}")
    print(f"Selected by macro-F1: {result['selected_model']}")
    print(pd.DataFrame(result["metrics"]).round(3).to_string(index=False))
