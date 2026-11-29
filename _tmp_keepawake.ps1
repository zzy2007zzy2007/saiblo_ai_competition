# Keep the box awake: ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED, refreshed every 30 s.
$ErrorActionPreference = "Continue"
$LOG = Join-Path $PSScriptRoot "training_history\logs\_keepawake.log"
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public class AwakeK {
  [DllImport("kernel32.dll", SetLastError = true)]
  public static extern uint SetThreadExecutionState(uint esFlags);
}
"@
$flags = [uint32]2147483651   # 0x80000003
for ($i = 0; $i -lt 2000; $i++) {
    $r = [AwakeK]::SetThreadExecutionState($flags)
    if ($i % 40 -eq 0) { "$(Get-Date -f 'HH:mm:ss') keep-awake tick $i (ret=$r)" | Add-Content -Path $LOG }
    Start-Sleep -Seconds 30
}
