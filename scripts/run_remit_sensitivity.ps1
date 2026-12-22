param(
    [switch]$Restart
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$checkpoint = Join-Path $env:TEMP "gb-bm-remit-sensitivity-checkpoint.clixml"
$log = Join-Path $env:TEMP "gb-bm-remit-sensitivity.log"
$start = [datetime]"2022-07-06T00:00:00Z"
$end = [datetime]"2026-04-23T00:00:00Z"

function Save-Checkpoint($value) {
    $staging = "$checkpoint.new"
    $value | Export-Clixml $staging
    Move-Item -LiteralPath $staging -Destination $checkpoint -Force
}

if ($Restart -or -not (Test-Path $checkpoint)) {
    $state = [pscustomobject]@{
        NextDate = $start
        Messages = New-Object System.Collections.Generic.List[object]
    }
} else {
    try {
        $state = Import-Clixml $checkpoint
        $state.Messages = New-Object System.Collections.Generic.List[object]($state.Messages)
    } catch {
        $corrupt = "$checkpoint.corrupt-$(Get-Date -Format 'yyyyMMddHHmmss')"
        Move-Item -LiteralPath $checkpoint -Destination $corrupt
        $state = [pscustomobject]@{
            NextDate = $start
            Messages = New-Object System.Collections.Generic.List[object]
        }
        "$(Get-Date -Format s) replaced incomplete checkpoint: $corrupt" | Add-Content $log
    }
}

while ($state.NextDate -lt $end) {
    $from = [uri]::EscapeDataString($state.NextDate.ToString("yyyy-MM-ddTHH:mm:ssZ"))
    $to = [uri]::EscapeDataString($state.NextDate.AddDays(1).ToString("yyyy-MM-ddTHH:mm:ssZ"))
    $url = "https://data.elexon.co.uk/bmrs/api/v1/datasets/REMIT?publishDateTimeFrom=$from&publishDateTimeTo=$to"
    $response = Invoke-RestMethod -Uri $url -TimeoutSec 90
    foreach ($message in $response.data) {
        $state.Messages.Add($message)
    }
    $state.NextDate = $state.NextDate.AddDays(1)
    if (($state.NextDate - $start).Days % 25 -eq 0) {
        Save-Checkpoint $state
        "$(Get-Date -Format s) fetched through $($state.NextDate.ToString('yyyy-MM-dd'))" | Add-Content $log
    }
}

Save-Checkpoint $state
$env:REMIT_SOURCE_STDIN = "1"
$state.Messages | ConvertTo-Json -Depth 8 -Compress |
    & (Join-Path $repo "venv\Scripts\python.exe") (Join-Path $repo "src\53_margin_remit_sensitivity.py")
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Remove-Item -LiteralPath $checkpoint -Force
"$(Get-Date -Format s) completed" | Add-Content $log
