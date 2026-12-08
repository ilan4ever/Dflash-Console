<#
  Share this PC's DFlash Console with another machine as a node (reverse SSH tunnel).

  Runs on the GPU machine (e.g. DEVELOPER). It keeps one SSH session to the
  calling machine (e.g. oman-linux) that maps the caller's 127.0.0.1:<RemotePort>
  to this PC's Console on 127.0.0.1:<ConsolePort>. Nothing is opened to the
  network: only the caller's own loopback sees the port. When this PC is off,
  the port on the caller is closed and its Console reports the node offline;
  after a restart this loop reconnects by itself.

  Started hidden at logon by Install-NodeTunnel.ps1 (HKCU Run, no window).
  See docs/NODES.md.
#>
param(
  [string]$SshHost = 'oman-linux',
  [int]$RemotePort = 18901,
  [int]$ConsolePort = 8900,
  [int]$RetrySeconds = 15
)

$ErrorActionPreference = 'Continue'
$ssh = Join-Path $env:WINDIR 'System32\OpenSSH\ssh.exe'
$logDir = Join-Path $env:LOCALAPPDATA 'DFlash Console\node-tunnel'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir "tunnel-$SshHost.log"

# One copy per target host.
$mutex = New-Object System.Threading.Mutex($false, "Global\DFlashNodeTunnel-$SshHost-$RemotePort")
if (-not $mutex.WaitOne(0)) { exit 0 }

function Write-Log([string]$text) {
  $line = '{0:yyyy-MM-dd HH:mm:ss} {1}' -f (Get-Date), $text
  Add-Content -Path $log -Value $line -Encoding utf8
  if ((Get-Item $log).Length -gt 1MB) { Move-Item -Force $log "$log.old" }
}

$common = @('-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3')
Write-Log "start: $SshHost 127.0.0.1:$RemotePort -> this PC 127.0.0.1:$ConsolePort"
while ($true) {
  # A session cut by a power-off can leave the old listener behind on the
  # caller until its TCP times out; free the port before binding it again.
  & $ssh @common $SshHost "fuser -k -n tcp $RemotePort >/dev/null 2>&1; true" 2>$null | Out-Null
  $started = Get-Date
  & $ssh -N @common -o ExitOnForwardFailure=yes -R "127.0.0.1:${RemotePort}:127.0.0.1:${ConsolePort}" $SshHost 2>&1 |
    ForEach-Object { Write-Log "ssh: $_" }
  $secs = [int]((Get-Date) - $started).TotalSeconds
  Write-Log "tunnel ended after ${secs}s (exit $LASTEXITCODE); retry in ${RetrySeconds}s"
  Start-Sleep -Seconds $RetrySeconds
}
