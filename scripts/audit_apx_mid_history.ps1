$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$chunkDirectory = Join-Path $root 'data\raw\market_index\apx_day_ahead_chunks'
$resultsDirectory = Join-Path $root 'results'
$auditPath = Join-Path $resultsDirectory '64_apx_mid_archive_audit.csv'
$summaryPath = Join-Path $resultsDirectory '64_apx_mid_archive_audit_summary.md'

if (-not (Test-Path -LiteralPath $chunkDirectory)) { throw "Missing APX chunk directory: $chunkDirectory" }
New-Item -ItemType Directory -Force -Path $resultsDirectory | Out-Null
$files = @(Get-ChildItem -LiteralPath $chunkDirectory -Filter 'delivery_*.json' | Sort-Object Name)
if (-not $files) { throw 'No APX MID chunks found.' }

$london = [System.TimeZoneInfo]::FindSystemTimeZoneById('GMT Standard Time')
$allApx = foreach ($file in $files) {
    $raw = @(Get-Content -LiteralPath $file.FullName -Raw | ConvertFrom-Json)
    foreach ($row in ($raw | Where-Object { $_.dataProvider -eq 'APXMIDP' })) {
        $utc = ([datetime]$row.startTime).ToUniversalTime()
        [pscustomobject]@{
            start_time_utc = $utc.ToString('yyyy-MM-ddTHH:mm:ssZ')
            local_delivery_date = ([System.TimeZoneInfo]::ConvertTimeFromUtc($utc, $london)).ToString('yyyy-MM-dd')
            settlement_date_source = $row.settlementDate
            settlement_period_source = $row.settlementPeriod
            price = $row.price
            volume = $row.volume
        }
    }
}
$duplicateGroups = @($allApx | Group-Object start_time_utc | Where-Object Count -gt 1)
$conflictingDuplicates = @($duplicateGroups | Where-Object {
    @($_.Group | Select-Object settlement_date_source, settlement_period_source, price, volume -Unique).Count -gt 1
})
$apxRows = @($allApx | Group-Object start_time_utc | ForEach-Object { $_.Group | Select-Object -First 1 })

$audit = foreach ($dailyGroup in ($apxRows | Group-Object local_delivery_date | Sort-Object Name)) {
    $deliveryDate = $dailyGroup.Name
    $apx = @($dailyGroup.Group)
    $duplicates = @($apx | Group-Object start_time_utc | Where-Object Count -gt 1)
    [pscustomobject]@{
        delivery_date = $deliveryDate
        raw_rows = $null
        apx_delivery_rows = $apx.Count
        distinct_settlement_periods = $apx.Count
        duplicate_date_period_keys = $duplicates.Count
        missing_price_rows = @($apx | Where-Object { $null -eq $_.price }).Count
        zero_price_rows = @($apx | Where-Object { $_.price -eq 0 }).Count
        missing_volume_rows = @($apx | Where-Object { $null -eq $_.volume }).Count
        first_start_time = ($apx.start_time_utc | Sort-Object | Select-Object -First 1)
        last_start_time = ($apx.start_time_utc | Sort-Object | Select-Object -Last 1)
    }
}
$audit | Export-Csv -LiteralPath $auditPath -NoTypeInformation
$periodCounts = $audit | Group-Object distinct_settlement_periods | Sort-Object Name | ForEach-Object { "$($_.Name): $($_.Count) days" }
$missing = @($audit | Where-Object { $_.missing_price_rows -gt 0 -or $_.duplicate_date_period_keys -gt 0 }).Count
@(
    '# APX day-ahead Market Index Data archive audit',
    '',
    "- Raw chunks audited: $($files.Count)",
    "- Delivery-date coverage: $($audit[0].delivery_date) to $($audit[-1].delivery_date)",
    "- APX period-count distribution: $($periodCounts -join ', ')",
    "- Days with missing APX prices or duplicate date-period keys: $missing",
    "- Exact UTC-boundary duplicates removed from derived audit view: $($duplicateGroups.Count)",
    "- Conflicting UTC-boundary duplicates: $($conflictingDuplicates.Count)",
    '',
    'Rule: retain APXMIDP records by converting the source startTime from UTC to Europe/London, then group into local delivery dates. This restores the two half-hours that the API labels under the prior UTC settlement date during British Summer Time. Exact repeated UTC boundary records are retained once in the derived audit view; raw chunks remain unchanged.',
    '',
    'Timing limitation: MID stream records do not expose a publication timestamp. APX is treated only as a candidate day-ahead source until the day-ahead publication convention is documented separately. This audit does not build a feature table or run a model.'
) | Set-Content -LiteralPath $summaryPath
Write-Host "Wrote $auditPath"
Write-Host "Wrote $summaryPath"
