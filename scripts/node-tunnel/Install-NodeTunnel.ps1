<#
  Install (or remove) the node tunnel on this GPU PC for the current user.
  Copies node-tunnel.ps1 to %LOCALAPPDATA%\DFlash Console\node-tunnel\ and adds a
  hidden HKCU Run entry, then starts it now. No admin rights, no window.

    .\Install-NodeTunnel.ps1                     # share with oman-linux on its port 18901
    .\Install-NodeTunnel.ps1 -Uninstall          # stop and remove
#>
param(
  [string]$SshHost = 'oman-linux',
  [int]$RemotePort = 18901,
  [switch]$Uninstall
)

$dir = Join-Path $env:LOCALAPPDATA 'DFlash Console\node-tunnel'
$name = "DFlash node tunnel ($SshHost)"
$runKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run'

function Stop-Tunnel {
  Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" |
    Where-Object { $_.CommandLine -like '*node-tunnel.ps1*' -and $_.CommandLine -like "*$SshHost*" } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
  Get-CimInstance Win32_Process -Filter "Name='ssh.exe'" |
    Where-Object { $_.CommandLine -like "*-R 127.0.0.1:${RemotePort}:*" } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
}

if ($Uninstall) {
  Stop-Tunnel
  Remove-ItemProperty -Path $runKey -Name $name -ErrorAction SilentlyContinue
  Write-Output "removed: $name"
  exit 0
}

New-Item -ItemType Directory -Force -Path $dir | Out-Null
Copy-Item -Force (Join-Path $PSScriptRoot 'node-tunnel.ps1') (Join-Path $dir 'node-tunnel.ps1')
$script = Join-Path $dir 'node-tunnel.ps1'
$cmd = "conhost.exe --headless powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$script`" -SshHost $SshHost -RemotePort $RemotePort"
Set-ItemProperty -Path $runKey -Name $name -Value $cmd
Stop-Tunnel
Start-Process -FilePath 'conhost.exe' -WindowStyle Hidden -ArgumentList @(
  '--headless', 'powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-WindowStyle', 'Hidden',
  '-File', "`"$script`"", '-SshHost', $SshHost, '-RemotePort', $RemotePort
)
Write-Output "installed: $name -> $cmd"
