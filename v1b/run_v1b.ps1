# Run the V2M v1b training (detached, survives the helper job). GPU 0 = RTX 4060 only.
$root = 'C:\Users\stavi\Projects\v2m\v1b'
$logs = Join-Path $root 'logs'
$runLog = Join-Path $logs 'train_v1b_stdout.log'
$pidFile = Join-Path $logs 'v1b_pids.txt'
New-Item -ItemType Directory -Force -Path $logs | Out-Null

$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'
Set-Location $root

$epochs = '800'
if ($args.Count -ge 1) { $epochs = $args[0] }
$extra = @()
if ($args.Count -ge 2 -and $args[1] -eq 'resume') { $extra = @('--resume') }

$pyArgs = @('-3.12', '-u', 'train_v1b.py', '--epochs', $epochs, '--run-name', 'v2m_v1b') + $extra
"=== V2M v1b LAUNCH $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') py $($pyArgs -join ' ') (runner PID $PID)" |
    Out-File -FilePath $runLog -Append -Encoding utf8

$p = Start-Process -FilePath 'py' -ArgumentList $pyArgs -NoNewWindow -PassThru `
     -RedirectStandardOutput (Join-Path $logs 'train_v1b_py.out') `
     -RedirectStandardError (Join-Path $logs 'train_v1b_py.err')
"python pid=$($p.Id) start=$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Out-File -FilePath $pidFile -Append -Encoding utf8
$p.WaitForExit()
"python pid=$($p.Id) exited code=$($p.ExitCode) at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" |
    Out-File -FilePath $pidFile -Append -Encoding utf8
"=== V2M v1b EXIT $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') code $($p.ExitCode)" | Out-File -FilePath $runLog -Append -Encoding utf8
