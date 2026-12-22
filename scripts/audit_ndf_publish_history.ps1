$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$chunkDirectory = Join-Path $root 'data\raw\demand_forecast\ndf_publish_chunks'
$resultsDirectory = Join-Path $root 'results'
$auditPath = Join-Path $resultsDirectory '54_ndf_publish_archive_audit.csv'
$summaryPath = Join-Path $resultsDirectory '54_ndf_publish_archive_audit_summary.md'
$london = [System.TimeZoneInfo]::FindSystemTimeZoneById('GMT Standard Time')

if (-not (Test-Path -LiteralPath $chunkDirectory)) {
    throw "Missing NDF chunk directory: $chunkDirectory"
}

New-Item -ItemType Directory -Force -Path $resultsDirectory | Out-Null
$files = Get-ChildItem -LiteralPath $chunkDirectory -Filter 'publish_*.json' | Sort-Object Name
if (-not $files) {
    throw 'No NDF publication chunks found.'
}

$audit = foreach ($file in $files) {
    $publishDate = [datetime]::ParseExact($file.BaseName.Replace('publish_', ''), 'yyyy-MM-dd', $null)
    $targetDate = $publishDate.AddDays(1)
    $targetText = $targetDate.ToString('yyyy-MM-dd')
    $localMidnight = [datetime]::SpecifyKind($targetDate, [DateTimeKind]::Unspecified)
    $cutoff = [System.TimeZoneInfo]::ConvertTimeToUtc($localMidnight, $london)
    $rows = @(Get-Content -LiteralPath $file.FullName -Raw | ConvertFrom-Json)
    $targetRows = @($rows | Where-Object { $_.settlementDate -eq $targetText })
    $admissible = @($targetRows | Where-Object { ([datetime]$_.publishTime).ToUniversalTime() -lt $cutoff })
    $latest = @($admissible | Group-Object settlementPeriod | ForEach-Object {
        $_.Group | Sort-Object { ([datetime]$_.publishTime).ToUniversalTime() } | Select-Object -Last 1
    })

    [pscustomobject]@{
        publication_date_utc = $publishDate.ToString('yyyy-MM-dd')
        target_date = $targetText
        target_local_midnight_utc = $cutoff.ToString('yyyy-MM-ddTHH:mm:ssZ')
        raw_rows = $rows.Count
        target_rows = $targetRows.Count
        admissible_rows = $admissible.Count
        retained_settlement_periods = $latest.Count
        earliest_retained_publish_time = if ($latest) { ($latest.publishTime | Sort-Object | Select-Object -First 1) } else { $null }
        latest_retained_publish_time = if ($latest) { ($latest.publishTime | Sort-Object | Select-Object -Last 1) } else { $null }
        missing_required_fields = (@('demand', 'publishTime', 'settlementDate', 'settlementPeriod') | Where-Object { -not ($rows[0].PSObject.Properties.Name -contains $_) }) -join ';'
    }
}

$audit | Export-Csv -LiteralPath $auditPath -NoTypeInformation
$missingTargets = @($audit | Where-Object { $_.retained_settlement_periods -eq 0 }).Count
$periodCounts = $audit | Group-Object retained_settlement_periods | Sort-Object Name | ForEach-Object { "$($_.Name): $($_.Count) days" }
$fieldFailures = @($audit | Where-Object { $_.missing_required_fields }).Count

@(
    '# NDF publication-time archive audit',
    '',
    "- Raw chunks audited: $($audit.Count)",
    "- Publication-date coverage: $($audit[0].publication_date_utc) to $($audit[-1].publication_date_utc)",
    "- Target-date coverage: $($audit[0].target_date) to $($audit[-1].target_date)",
    "- Target days with no retained D-1 rows: $missingTargets",
    "- Files missing required fields: $fieldFailures",
    "- Retained settlement-period counts: $($periodCounts -join ', ')",
    '',
    'Rule: for each target delivery date, retain the latest NDF value for each settlement period published strictly before 00:00 Europe/London on that date. This is a provenance audit only. It does not build a feature table or run a model.'
) | Set-Content -LiteralPath $summaryPath

Write-Host "Wrote $auditPath"
Write-Host "Wrote $summaryPath"
