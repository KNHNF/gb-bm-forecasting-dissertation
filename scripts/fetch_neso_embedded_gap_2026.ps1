param(
    [string]$StartDate = '2026-03-22',
    [string]$EndDate = '2026-04-23',
    [int]$PageSize = 20000
)

$ErrorActionPreference = 'Stop'
$resource = 'd6375700-69c2-4c25-8bde-883a205d742e'
$repo = Split-Path -Parent $PSScriptRoot
$rawDir = Join-Path $repo 'data\raw\embedded_wind_solar'
$safeStart = $StartDate.Replace('-', '')
$safeEnd = $EndDate.Replace('-', '')
$output = Join-Path $rawDir "embedded_gap_${safeStart}_${safeEnd}_neso_datastore.csv"
$checkpoint = "$output.checkpoint.json"

New-Item -ItemType Directory -Force -Path $rawDir | Out-Null
if (Test-Path $checkpoint) {
    $state = Get-Content -Raw $checkpoint | ConvertFrom-Json
} else {
    $state = [pscustomobject]@{ offset = 0; wroteHeader = $false }
}

while ($true) {
    $sql = "SELECT * FROM `"$resource`" WHERE `"SETTLEMENT_DATE`" >= '$StartDate' AND `"SETTLEMENT_DATE`" <= '$EndDate' ORDER BY `"_id`" LIMIT $PageSize OFFSET $($state.offset)"
    $uri = 'https://api.neso.energy/api/3/action/datastore_search_sql?sql=' + [uri]::EscapeDataString($sql)
    $response = Invoke-RestMethod -Uri $uri
    $rows = @($response.result.records)
    if ($rows.Count -eq 0) { break }
    $rows | ConvertTo-Csv -NoTypeInformation | Select-Object -Skip $(if ($state.wroteHeader) { 1 } else { 0 }) | Add-Content -LiteralPath $output
    $state.offset += $rows.Count
    $state.wroteHeader = $true
    $state | ConvertTo-Json | Set-Content -LiteralPath $checkpoint
    Write-Host "fetched $($state.offset) records" -ForegroundColor Cyan
    if ($rows.Count -lt $PageSize) { break }
    Start-Sleep -Milliseconds 250
}

Remove-Item -LiteralPath $checkpoint -Force -ErrorAction SilentlyContinue
Write-Host "completed $output" -ForegroundColor Green
