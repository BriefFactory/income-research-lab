param(
    [Parameter(Mandatory=$true)][ValidateSet('select','allocate','sustain','inspect-release')][string]$Command,
    [Parameter(Mandatory=$true)][string]$InputPath,
    [Parameter(Mandatory=$true)][string]$OutputPath
)
$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Create the Python 3.12 environment first. See README.md.'
}
& $python -B (Join-Path $PSScriptRoot 'income_lab.py') $Command --input $InputPath --output $OutputPath
exit $LASTEXITCODE
