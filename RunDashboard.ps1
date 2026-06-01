# RunDashboard.ps1
# PowerShell script to select a dashcam video, run the CrashFree pipeline, and open the dashboard.
# Place this script in the project root (same folder as pipeline.py).

Add-Type -AssemblyName System.Windows.Forms
$dialog = New-Object System.Windows.Forms.OpenFileDialog
$dialog.Filter = "Video Files (*.mp4;*.avi;*.mov)|*.mp4;*.avi;*.mov|All files (*.*)|*.*"
$dialog.Title = "Select a dashcam video for analysis"
$dialog.InitialDirectory = (Resolve-Path .).Path

if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
    $videoPath = $dialog.FileName
    Write-Host "Running pipeline on: $videoPath" -ForegroundColor Cyan
    # Ensure we are in the project directory
    $projDir = Split-Path -Parent $MyInvocation.MyCommand.Path
    Set-Location $projDir
    # Run the Python pipeline (captures output)
    python pipeline.py --video "$videoPath"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Pipeline failed with exit code $LASTEXITCODE" -ForegroundColor Red
        exit $LASTEXITCODE
    }
    # Open the generated dashboard HTML in the default browser
    $dashboard = Join-Path $projDir "output\dashboard.html"
    if (Test-Path $dashboard) {
        Write-Host "Opening dashboard..." -ForegroundColor Green
        Start-Process $dashboard
    } else {
        Write-Host "Dashboard not found at $dashboard" -ForegroundColor Yellow
    }
} else {
    Write-Host "No video selected - exiting." -ForegroundColor Yellow
}
