# V2M v2 attempt 2 (ablation): smoke then arms A/B/C back to back. GPU 0 = RTX 4060 only.
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\stavi\Projects\v2m\v2\a2'
$logs = Join-Path $root 'logs'
New-Item -ItemType Directory -Force -Path $logs | Out-Null
$status = Join-Path $logs 'chain_status.txt'
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'
Set-Location $root
Remove-Item (Join-Path $root 'done.flag') -ErrorAction SilentlyContinue

function Note($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Out-File -FilePath $status -Append -Encoding utf8 }

function RunPy($tag, $argList, $logName) {
    $out = Join-Path $logs $logName
    $err = Join-Path $logs ($tag + '.err.log')
    $t0 = Get-Date
    Note "arm $tag START py $($argList -join ' ')"
    $p = Start-Process -FilePath 'py' -ArgumentList $argList -NoNewWindow -PassThru `
         -RedirectStandardOutput $out -RedirectStandardError $err
    $p.WaitForExit()
    $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 2)
    if ((Test-Path $err) -and ((Get-Item $err).Length -gt 0)) {
        "" | Out-File -FilePath $out -Append -Encoding utf8
        "--- stderr ---" | Out-File -FilePath $out -Append -Encoding utf8
        Get-Content $err | Out-File -FilePath $out -Append -Encoding utf8
    }
    Note "arm $tag EXIT $($p.ExitCode) minutes=$mins"
}

$tAll = Get-Date
Note "chain START"
RunPy 'SMOKE' @('-3.12','-u','train_v1c.py','--smoke','--smoke-steps','150','--sources','vocadito','--run-name','smoke_a2') 'smoke_A.log'
RunPy 'A' @('-3.12','-u','train_v1c.py','--epochs','120','--patience','15','--seed','1234','--run-name','v2m_v2a2_A','--sources','vocadito') 'A.log'
RunPy 'B' @('-3.12','-u','train_v1c.py','--epochs','120','--patience','15','--seed','1234','--run-name','v2m_v2a2_B','--sources','vocadito,moisesdb') 'B.log'
RunPy 'C' @('-3.12','-u','train_v1c.py','--epochs','120','--patience','15','--seed','1234','--run-name','v2m_v2a2_C','--sources','vocadito,own') 'C.log'
Note "chain DONE total $([math]::Round(((Get-Date) - $tAll).TotalMinutes, 2)) min"
New-Item -ItemType File -Force -Path (Join-Path $root 'done.flag') | Out-Null
