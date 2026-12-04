<#
Registers a Windows scheduled task on the RESEARCH machine that runs a stage B session
on a fixed schedule (proposal: "Monthly research sessions, each with a time cap and a
dollar cap"; given the $250/yr break-even at $5k, the default here is quarterly).

Each run: one drill round (planted bad strategies through every defence), then a
research session with the given idea and dollar caps, then the pending queue. The
monthly cap in research/agent/config.py still applies on top.

Run it yourself in PowerShell from the repo root (no admin needed for your own user):
    powershell -ExecutionPolicy Bypass -File deploy\windows\schedule_research.ps1
    powershell -ExecutionPolicy Bypass -File deploy\windows\schedule_research.ps1 -Months 1 -Ideas 10 -BudgetUsd 5
    powershell -ExecutionPolicy Bypass -File deploy\windows\schedule_research.ps1 -Weeks 2 -Ideas 10 -BudgetUsd 5
      (fortnightly, owner's choice 2026-11-29; -DayOfWeek SAT by default)
Remove it:
    schtasks /Delete /TN "Quant research session" /F

Needs: ANTHROPIC_API_KEY set as a user environment variable (setx), the `anthropic`
package, Docker in WSL with the sandbox image built. The task runs only while you're
logged on, so it can reach WSL.
#>
param(
    [int]$Months = 3,            # 1 = monthly, 3 = quarterly
    [int]$Weeks = 0,             # >0 = every N weeks instead (2 = fortnightly); overrides -Months
    [string]$DayOfWeek = "SAT",
    [int]$Ideas = 10,
    [double]$BudgetUsd = 6,      # owner: $6 from 2026-12-02 (includes the web market scan)
    [int]$Day = 1,
    [string]$Time = "09:00",
    [string]$Python = "C:\Python313\python.exe"
)

$repo = (Resolve-Path "$PSScriptRoot\..\..").Path
$wrapper = Join-Path $repo "deploy\windows\research_session.cmd"
$log = Join-Path $repo "research\agent\state\scheduled_runs.log"

# The repo path has spaces, and PowerShell 5.1 mangles nested quotes passed to native programs,
# so build schtasks' command line by hand (\" = a literal quote inside /TR) and pass it verbatim.
$tr = "\`"$wrapper\`" $Ideas $BudgetUsd \`"$Python\`""
if ($Weeks -gt 0) {
    $sched = "/SC WEEKLY /MO $Weeks /D $DayOfWeek"; $every = "every $Weeks week(s) on $DayOfWeek"
} else {
    $sched = "/SC MONTHLY /MO $Months /D $Day"; $every = "every $Months month(s) on day $Day"
}
$argLine = "/Create /F /TN `"Quant research session`" $sched /ST $Time /TR `"$tr`""
$p = Start-Process -FilePath schtasks.exe -ArgumentList $argLine -NoNewWindow -Wait -PassThru
if ($p.ExitCode -eq 0) {
    # A laptop may be off, asleep or on battery at the start time: run as soon as possible
    # afterwards, on battery too, and allow up to 14 hours (sessions cap themselves at 12).
    $s = (Get-ScheduledTask -TaskName "Quant research session").Settings
    $s.StartWhenAvailable = $true
    $s.DisallowStartIfOnBatteries = $false
    $s.StopIfGoingOnBatteries = $false
    $s.ExecutionTimeLimit = "PT14H"
    # Wake a sleeping laptop at the start time (owner 2026-12-04); research_run.py then keeps it
    # awake until the run ends. A laptop that is shut down can't be woken.
    $s.WakeToRun = $true
    Set-ScheduledTask -TaskName "Quant research session" -Settings $s | Out-Null
    Write-Host "Scheduled: $every at $Time, $Ideas ideas, `$$BudgetUsd cap. Log: $log"
}
