param(
    [datetime]$Start = [datetime]'2022-01-01',
    [datetime]$End = [datetime]'2026-06-29',
    [int]$SleepMilliseconds = 300
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$chunkDirectory = Join-Path $root 'data\raw\market_index\apx_day_ahead_chunks'
$logPath = Join-Path $env:TEMP 'gb-bm-apx-mid-history.log'
$endpoint = 'https://data.elexon.co.uk/bmrs/api/v1/datasets/MID/stream'

New-Item -ItemType Directory -Force -Path $chunkDirectory | Out-Null

function Write-Log([string]$Message) {
    $line = "$(Get-Date -Format 'yyyy-MM-ddTHH:mm:ss') $Message"
    Add-Content -LiteralPath $logPath -Value $line
    Write-Host $line
}

function Save-JsonAtomically($Data, [string]$Path) {
    $staging = "$Path.new"
    $json = $Data | ConvertTo-Json -Depth 8 -Compress
    [System.IO.File]::WriteAllText($staging, $json, [System.Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $staging -Destination $Path -Force
}

Write-Log "starting APX MID download from $($Start.ToString('yyyy-MM-dd')) through $($End.ToString('yyyy-MM-dd'))"
for ($day = $Start.Date; $day -le $End.Date; $day = $day.AddDays(1)) {
    $chunk = Join-Path $chunkDirectory "delivery_$($day.ToString('yyyy-MM-dd')).json"
    if ((Test-Path -LiteralPath $chunk) -and ((Get-Item -LiteralPath $chunk).Length -gt 0)) {
        continue
    }
    $from = $day.ToString('yyyy-MM-dd')
    $to = $day.AddDays(1).ToString('yyyy-MM-dd')
    $uri = "$endpoint`?from=$from&to=$to&format=json"
    try {
        $response = Invoke-RestMethod -Uri $uri -TimeoutSec 120
        $rows = @($response | ForEach-Object { $_ })
        Save-JsonAtomically -Data $rows -Path $chunk
        $apx = @($rows | Where-Object { $_.dataProvider -eq 'APXMIDP' -and $_.settlementDate -eq $from })
        Write-Log "fetched $from raw_rows=$($rows.Count) apx_delivery_rows=$($apx.Count)"
    }
    catch {
        Write-Log "failed $from error=$($_.Exception.Message)"
        throw
    }
    Start-Sleep -Milliseconds $SleepMilliseconds
}
Write-Log 'completed'
