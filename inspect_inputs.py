"""Prints structure of inputs and src signatures (no heavy imports). Paste output back."""
import ast, glob
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parent
S3 = R / "outputs" / "stage3"
print("== test1_all_runs.csv"); d = pd.read_csv(S3 / "summary" / "test1_all_runs.csv", nrows=3); print(list(d.columns)); print(d.head(2).to_string())
print("\n== LGBM test3 predictions.npz")
z = np.load(S3 / "test3" / "B" / "LGBM" / "predictions.npz", allow_pickle=True)
print({k: (z[k].shape, str(z[k].dtype)) for k in z.keys()})
print("\n== files in test3\\B\\LGBM:", [p.name for p in (S3 / "test3" / "B" / "LGBM").iterdir()])
print("\n== final_hyperparameters_test3.csv"); print(pd.read_csv(S3 / "summary" / "final_hyperparameters_test3.csv").to_string())
print("\n== processed CSV columns")
print(list(pd.read_csv(R / "data" / "processed" / "nhamcs_ed_processed.csv.gz", nrows=2).columns))
print("\n== src signatures")
for f in sorted(glob.glob(str(R / "src" / "*.py"))):
    print("--", Path(f).name)
    for n in ast.parse(Path(f).read_text(encoding="utf-8")).body:
        if isinstance(n, ast.FunctionDef):
            print("  def", n.name + "(" + ", ".join(a.arg for a in n.args.args) + ")")
        elif isinstance(n, ast.ClassDef):
            print("  class", n.name, [m.name for m in n.body if isinstance(m, ast.FunctionDef)])
for f in ("run_test3.py",):
    print("\n==", f); print((R / f).read_text(encoding="utf-8"))
