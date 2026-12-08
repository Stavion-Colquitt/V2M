# V2M v2 attempt 3 (a3): 3 arms x 3 seeds back to back, human-notesA1 dev reference.
# GPU 0 = RTX 4060 only. Detached via launch_a3.ps1 so it survives the helper job.
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\stavi\Projects\v2m\v2\a3'
$logs = Join-Path $root 'logs'
New-Item -ItemType Directory -Force -Path $logs | Out-Null
$status = Join-Path $logs 'chain_status.txt'
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'
Set-Location $root

function Note($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Out-File -FilePath $status -Append -Encoding utf8 }

function RunPy($tag, $argList, $logName) {
    $out = Join-Path $logs $logName
    $err = Join-Path $logs ($logName -replace '\.log$', '.err.log')
    $t0 = Get-Date
    Note "$tag START py $($argList -join ' ')"
    $p = Start-Process -FilePath 'py' -ArgumentList $argList -NoNewWindow -PassThru `
         -RedirectStandardOutput $out -RedirectStandardError $err
    $p.WaitForExit()
    $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 2)
    if ((Test-Path $err) -and ((Get-Item $err).Length -gt 0)) {
        Note "$tag EXIT code=$($p.ExitCode) minutes=$mins (stderr non-empty, see $err)"
    } else {
        Note "$tag EXIT code=$($p.ExitCode) minutes=$mins"
    }
}

$arms = @(
    @{ t = 'A'; src = 'vocadito' },
    @{ t = 'B'; src = 'vocadito,moisesdb' },
    @{ t = 'C'; src = 'vocadito,own' }
)
$seeds = @(1234, 1235, 1236)

$tAll = Get-Date
Note 'chain START (a3: human notesA1 dev reference)'
foreach ($a in $arms) {
    foreach ($s in $seeds) {
        $tag = "$($a.t)_s$s"
        $runName = "v2m_v2a3_$($a.t)_s$s"
        RunPy $tag @('-3.12', '-u', 'train_v1c.py', '--epochs', '120', '--patience', '15',
                     '--seed', "$s", '--run-name', $runName, '--sources', $a.src) "$tag.log"
    }
}
$total = [math]::Round(((Get-Date) - $tAll).TotalMinutes, 2)
Note "chain DONE total $total min"
py -3.12 -u summarize_a3.py *>> (Join-Path $logs 'summarize.log')
Note 'summary.json written'
