# Stage 3. Safe to stop and re-run: finished runs are skipped. Run from the project folder with the venv active.
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$sw = [Diagnostics.Stopwatch]::StartNew()
# 1) Test 1, Feature Set B, the four new models (SVM and MLP are already done)
foreach ($m in "RF","XGB","LGBM","STACK") { python run_test1.py $m B 0 9 }
# 2) best ensemble by Test 1 macro F1 (Feature Set B)
$best = (python best_model.py).Trim(); Write-Host "Best ensemble: $best"
# 3) Test 1, Feature Set A: SVM, MLP, best ensemble
foreach ($m in "SVM","MLP",$best) { python run_test1.py $m A 0 9 }
# 4) Test 3 (temporal) then Test 2 (geographic), Feature Set B, all six models
foreach ($m in "SVM","MLP","RF","XGB","LGBM","STACK") { python run_test3.py $m B }
foreach ($m in "SVM","MLP","RF","XGB","LGBM","STACK") { python run_test2.py $m B }
# 5) Test 3, Feature Set A: SVM, MLP, best ensemble
foreach ($m in "SVM","MLP",$best) { python run_test3.py $m A }
# 6) summaries
python aggregate_stage3.py
Write-Host ("Stage 3 finished in {0:N0} minutes" -f $sw.Elapsed.TotalMinutes)
