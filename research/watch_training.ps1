# Follow the MEDSYS cardiac training live in its own window.
#   powershell -NoExit -ExecutionPolicy Bypass -File research\watch_training.ps1
# Shows the stages, each epoch's losses, Dice per structure and time, milestones and early stopping.
param([string]$Log = (Join-Path $PSScriptRoot '..\data\nnunet\train_cardiac.log'))
$Host.UI.RawUI.WindowTitle = 'MEDSYS cardiac training'
Write-Host "MEDSYS cardiac training - following $Log" -ForegroundColor Cyan
Write-Host "Labels: 1 muscle, 2 left atrium, 3 left ventricle, 4 right atrium, 5 right ventricle, 6 aorta, 7 pulmonary artery" -ForegroundColor DarkGray
Write-Host "(close this window any time; training keeps running)`n" -ForegroundColor DarkGray
$pattern = 'Epoch \d+|train_loss|val_loss|Pseudo dice|Epoch time|Yayy|Milestone|Early stop|Mean Validation Dice|^\[\d{4}-|plan:|Error|Traceback'
Get-Content -LiteralPath $Log -Wait -Tail 40 | ForEach-Object {
    if ($_ -match $pattern) {
        $line = $_ -replace '^\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d)\.\d+: ', '$1  '
        $line = $line -replace 'np\.float32\(([\d.]+)\)', '$1'
        if ($_ -match 'Milestone|Yayy|Mean Validation') { Write-Host $line -ForegroundColor Green }
        elseif ($_ -match 'Error|Traceback|stopped') { Write-Host $line -ForegroundColor Red }
        elseif ($_ -match 'Epoch \d+$') { Write-Host "`n$line" -ForegroundColor Cyan }
        else { Write-Host $line }
    }
}
