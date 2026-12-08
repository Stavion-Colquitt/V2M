# Launch run_a3_chain.ps1 fully detached + hidden through WMI so it survives the helper job.
$root = 'C:\Users\stavi\Projects\v2m\v2\a3'
$argstr = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$root\run_a3_chain.ps1`""
$cmd = "powershell.exe $argstr"
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = $cmd
    CurrentDirectory = $root
}
"launcher $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') returnValue=$($r.ReturnValue) runner_pid=$($r.ProcessId)" |
    Out-File -FilePath (Join-Path $root 'logs\launch_a3.txt') -Append -Encoding utf8
"returnValue=$($r.ReturnValue) runner_pid=$($r.ProcessId)"
