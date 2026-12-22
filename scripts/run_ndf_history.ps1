param(
    [datetime]$Start = [datetime]'2022-01-01T00:00:00Z',
    [datetime]$End = [datetime]'2026-04-29T00:00:00Z',
    [int]$SleepMilliseconds = 350
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$chunkDirectory = Join-Path $root 'data\raw\demand_forecast\ndf_publish_chunks'
$logPath = Join-Path $env:TEMP 'gb-bm-ndf-history.log'
$endpoint = 'https://data.elexon.co.uk/bmrs/api/v1/datasets/NDF'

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

Write-Log "starting NDF publish-time download from $($Start.ToString('yyyy-MM-dd')) through $($End.ToString('yyyy-MM-dd'))"

for ($day = $Start.Date; $day -le $End.Date; $day = $day.AddDays(1)) {
    $name = "publish_$($day.ToString('yyyy-MM-dd')).json"
    $chunk = Join-Path $chunkDirectory $name
    if ((Test-Path -LiteralPath $chunk) -and ((Get-Item -LiteralPath $chunk).Length -gt 0)) {
        continue
    }

    $from = $day.ToString('yyyy-MM-ddT00:00:00Z')
    $to = $day.ToString('yyyy-MM-ddT23:59:59Z')
    $uri = "$endpoint`?publishDateTimeFrom=$([uri]::EscapeDataString($from))&publishDateTimeTo=$([uri]::EscapeDataString($to))&format=json"

    try {
        $response = Invoke-RestMethod -Uri $uri -TimeoutSec 120
        $rows = @($response.data)
        Save-JsonAtomically -Data $rows -Path $chunk
        Write-Log "fetched $($day.ToString('yyyy-MM-dd')) rows=$($rows.Count)"
    }
    catch {
        Write-Log "failed $($day.ToString('yyyy-MM-dd')) error=$($_.Exception.Message)"
        throw
    }

    Start-Sleep -Milliseconds $SleepMilliseconds
}

Write-Log 'completed'
