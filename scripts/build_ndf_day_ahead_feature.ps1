$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$chunkDirectory = Join-Path $root 'data\raw\demand_forecast\ndf_publish_chunks'
$auditPath = Join-Path $root 'results\54_ndf_publish_archive_audit.csv'
$outputDirectory = Join-Path $root 'data\processed'
$outputPath = Join-Path $outputDirectory 'ndf_day_ahead_demand.csv'

if (-not (Test-Path -LiteralPath $auditPath)) {
    throw "Missing archive audit: $auditPath"
}

New-Item -ItemType Directory -Force -Path $outputDirectory | Out-Null
$audit = Import-Csv -LiteralPath $auditPath | Where-Object {
    [int]$_.retained_settlement_periods -in 46, 48, 50
}

$rowsOut = foreach ($entry in $audit) {
    $publicationDate = [datetime]::ParseExact($entry.publication_date_utc, 'yyyy-MM-dd', $null)
    $targetDate = $entry.target_date
    $cutoff = [datetime]::Parse($entry.target_local_midnight_utc).ToUniversalTime()
    $chunk = Join-Path $chunkDirectory "publish_$($publicationDate.ToString('yyyy-MM-dd')).json"
    $rows = @(Get-Content -LiteralPath $chunk -Raw | ConvertFrom-Json)
    $latest = @(
        $rows |
            Where-Object {
                $_.settlementDate -eq $targetDate -and
                ([datetime]$_.publishTime).ToUniversalTime() -lt $cutoff
            } |
            Group-Object settlementPeriod |
            ForEach-Object {
                $_.Group |
                    Sort-Object { ([datetime]$_.publishTime).ToUniversalTime() } |
                    Select-Object -Last 1
            }
    )

    foreach ($row in $latest) {
        [pscustomobject]@{
            settlementDate = $targetDate
            settlementPeriod = [int]$row.settlementPeriod
            ndf_demand_mw = [double]$row.demand
            publishTime_used = ([datetime]$row.publishTime).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
            target_local_midnight_utc = $cutoff.ToString('yyyy-MM-ddTHH:mm:ssZ')
        }
    }
}

$rowsOut |
    Sort-Object settlementDate, settlementPeriod |
    Export-Csv -LiteralPath $outputPath -NoTypeInformation

$written = Import-Csv -LiteralPath $outputPath
$days = @($written.settlementDate | Sort-Object -Unique)
Write-Host "Wrote $($written.Count) rows across $($days.Count) target dates -> $outputPath"
Write-Host "Coverage: $($days[0]) to $($days[-1])"
