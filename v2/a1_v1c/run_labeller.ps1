$root = 'C:\Users\stavi\Projects\v2m\v1c'
Set-Location $root
New-Item -ItemType Directory -Force -Path (Join-Path $root 'logs') | Out-Null
"=== labeller $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Out-File -FilePath (Join-Path $root 'logs\labeller_stdout.txt') -Encoding utf8
& py -3.12 -u labeller.py --own-list data\own_sources.json --budget-own 0.6 --budget-moisesdb 1.0 --excerpt 150 *>> (Join-Path $root 'logs\labeller_stdout.txt')
"=== labeller done $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') exit $LASTEXITCODE" | Out-File -FilePath (Join-Path $root 'logs\labeller_stdout.txt') -Append -Encoding utf8
