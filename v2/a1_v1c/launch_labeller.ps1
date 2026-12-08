$root = 'C:\Users\stavi\Projects\v2m\v1c'
$cmd = "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$root\run_labeller.ps1`""
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = $root }
"launcher $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') returnValue=$($r.ReturnValue) runner_pid=$($r.ProcessId)" |
    Out-File -FilePath (Join-Path $root 'logs\launch_labeller.txt') -Append -Encoding utf8
"returnValue=$($r.ReturnValue) runner_pid=$($r.ProcessId)"
