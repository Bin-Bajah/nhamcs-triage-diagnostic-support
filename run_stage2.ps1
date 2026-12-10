# Runs Stage 1 and Stage 2 end to end. Safe to stop and re-run: finished Test 1 runs are skipped.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
python run_stage1.py                      # cohort, target, variable-use table, flowchart   (about 1 minute)
foreach ($m in "SVM","MLP") {
    python run_test1.py $m B 0 9          # Test 1: 10 runs per model                         (about 5 min per model)
}
python aggregate_test1.py B               # summary tables and figures
python leakage_checks.py                  # leakage evidence
Write-Host "Done. Results are in outputs\stage1 and outputs\stage2"
