# Launch run_v1b.ps1 fully detached + hidden through WMI so it survives the helper job.
# Usage: powershell -File launch_v1b.ps1 [epochs] [resume]
param([string]$Epochs = '800', [string]$Mode = '')
$root = 'C:\Users\stavi\Projects\v2m\v1b'
$argstr = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$root\run_v1b.ps1`" $Epochs $Mode"
$cmd = "powershell.exe $argstr"
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = $cmd
    CurrentDirectory = $root
}
"launcher $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') returnValue=$($r.ReturnValue) runner_pid=$($r.ProcessId) args=$argstr" |
    Out-File -FilePath (Join-Path $root 'logs\launch_v1b.txt') -Append -Encoding utf8
"returnValue=$($r.ReturnValue) runner_pid=$($r.ProcessId)"
