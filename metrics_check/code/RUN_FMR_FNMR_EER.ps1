param(
    [string]$ProjectDir = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..')),
    [double]$Tau = 0.35
)
$ErrorActionPreference = 'Stop'
$pythonExe = Join-Path $ProjectDir 'streamlit_app\.venv\Scripts\python.exe'
$scriptPath = Join-Path $PSScriptRoot 'streamlit_app\evaluation\patient_metrics.py'
$inputDir = Join-Path $ProjectDir 'evaluation_results'
foreach ($path in @($pythonExe, $scriptPath,
    (Join-Path $inputDir 'probe_results_single_frame.csv'),
    (Join-Path $inputDir 'probe_results_5frame_aggregated.csv'))) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Required file not found: $path. Read HUONG_DAN_FMR_FNMR_EER.md."
    }
}
$outputParent = Join-Path $ProjectDir 'metrics_check\results'
New-Item -ItemType Directory -Path $outputParent -Force | Out-Null
$outputDir = Join-Path $outputParent ("fmr_fnmr_eer_" + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
& $pythonExe $scriptPath scores --results $inputDir --mode both --tau $Tau --out $outputDir
if ($LASTEXITCODE -ne 0) {
    throw "Measurement failed (exit $LASTEXITCODE). Read the error above; no result should be treated as valid."
}
Write-Host ''
Write-Host 'Scope: stored nearest scores only; excludes margin and liveness.'
Write-Host "Results: $outputDir"
Invoke-Item -LiteralPath $outputDir
