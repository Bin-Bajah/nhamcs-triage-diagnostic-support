"""Prints the best ensemble (RF, XGB, LGBM, STACK) = highest mean Test 1 macro F1 on Feature Set B."""
import os, glob, json
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sc = {}
for m in ("RF", "XGB", "LGBM", "STACK"):
    f = [json.load(open(p))["f1_macro"] for p in glob.glob(f"outputs/stage2/test1/B/{m}/run*/metrics.json")]
    if len(f) == 10: sc[m] = sum(f) / 10
if len(sc) < 4: raise SystemExit("Test 1 (10 runs) must be finished for RF, XGB, LGBM and STACK first")
print(max(sc, key=sc.get))
