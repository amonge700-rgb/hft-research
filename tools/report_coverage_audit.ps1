param(
    [string]$RepositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
)

$tracked = git -C $RepositoryRoot ls-files 'experiments/*'
if ($LASTEXITCODE -ne 0) {
    throw 'git ls-files failed'
}

$roots = $tracked |
    ForEach-Object { ($_ -split '/')[1] } |
    Where-Object { $_ } |
    Sort-Object -Unique

$rows = foreach ($name in $roots) {
    $path = Join-Path $RepositoryRoot (Join-Path 'experiments' $name)
    $entry = @(
        Get-ChildItem -LiteralPath $path -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -in @('README.md', 'REPORT.md') }
    )
    $reportFiles = @(
        Get-ChildItem -LiteralPath $path -File -Recurse -ErrorAction SilentlyContinue |
        Where-Object {
            $_.Extension -in @('.md', '.pdf', '.tex') -and
            $_.Name -match '(?i)(readme|report|报告|总结|status|contract)'
        }
    )
    [pscustomobject]@{
        Experiment = $name
        RootEntry = if ($entry.Count -gt 0) { 'yes' } else { 'no' }
        ReportLikeFiles = $reportFiles.Count
    }
}

$rows | Format-Table -AutoSize
Write-Output ("Tracked experiment roots: {0}" -f $rows.Count)
Write-Output ("Roots with README.md or REPORT.md: {0}" -f @($rows | Where-Object RootEntry -eq 'yes').Count)

if (@($rows | Where-Object RootEntry -eq 'no').Count -gt 0) {
    exit 1
}
