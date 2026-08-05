$Python = "python"
$Script = ".\backtester.py"

$Periods = @(
    @{Start="2018-01-01"; End="2019-01-01"},
    @{Start="2019-01-01"; End="2020-01-01"},
    @{Start="2020-01-01"; End="2021-01-01"},
    @{Start="2021-01-01"; End="2022-01-01"},
    @{Start="2022-01-01"; End="2023-01-01"},
    @{Start="2023-01-01"; End="2024-01-01"},
    @{Start="2024-01-01"; End="2025-01-01"},
    @{Start="2025-01-01"; End="2026-07-01"}
)

# Phase 1
$Spacing = @(10,20,30,40,50)
$Lower = @(500,1000,1500)
$Upper = @(3000,4000,5000)

$outFile = "phase1_results.txt"

if(Test-Path $outFile){
    Remove-Item $outFile
}

$total=0

foreach($p in $Periods){
foreach($l in $Lower){
foreach($u in $Upper){
foreach($s in $Spacing){

$total++

Write-Host ""
Write-Host "Running Test $total"

$cmd = @(
    $Script,
    "--start",$p.Start,
    "--end",$p.End,
    "--lower",$l,
    "--upper",$u,
    "--spacing",$s,
    "--size","50",
    "--snapshot_every","60",
    "--no_progress",
    "--no_charts"
)

$result = & $Python @cmd 2>&1

Add-Content $outFile ""
Add-Content $outFile "================================================"
Add-Content $outFile "Test $total"
Add-Content $outFile "Period: $($p.Start) -> $($p.End)"
Add-Content $outFile "Lower=$l Upper=$u Spacing=$s"

$result |
Where-Object {
    $_ -match "Net Profit" `
    -or $_ -match "Return %" `
    -or $_ -match "Max Drawdown" `
    -or $_ -match "Sharpe" `
    -or $_ -match "Profit Factor" `
    -or $_ -match "Recovery Factor" `
    -or $_ -match "Final Equity"
} | Add-Content $outFile

Write-Host "Finished Test $total"

}}}}