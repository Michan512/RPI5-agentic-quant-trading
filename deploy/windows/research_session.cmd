@echo off
rem Scheduled stage B run (registered by schedule_research.ps1).
rem Usage: research_session.cmd <ideas> <budget_usd> [python]
setlocal
set IDEAS=%~1
set BUDGET=%~2
set PY=%~3
if "%PY%"=="" set PY=C:\Python313\python.exe
cd /d "%~dp0..\.."
if not exist research\agent\state mkdir research\agent\state
set LOG=research\agent\state\scheduled_runs.log
echo ===== %date% %time% ===== >> "%LOG%"
rem Fresh prices, drill, session, pending queue: run by research_run.py, which keeps the
rem laptop awake until the last step finishes (owner 2026-12-04).
"%PY%" deploy\windows\research_run.py %IDEAS% %BUDGET% >> "%LOG%" 2>&1
endlocal
