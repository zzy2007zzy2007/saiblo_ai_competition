@echo off
rem ---------------------------------------------------------------------------
rem  Training progress panel (left numeric table + right charts, auto-refresh).
rem  Double-click to run, or from a terminal:
rem      code\progress_panel.bat
rem      code\progress_panel.bat training_history\ppo_v3_e3_long
rem      code\progress_panel.bat --port 8800 --no-open
rem  Closing this window stops the panel. It is READ-ONLY: it never touches
rem  training, so closing/opening it is always safe.
rem  (ASCII only on purpose: batch files are parsed in the OEM code page, so
rem   non-ASCII comments can break under a different code page.)
rem ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0.."
set PYTHONIOENCODING=utf-8

rem prefer python from PATH, fall back to the local conda env
set PY=python
where python >nul 2>nul || set PY=D:\anaconda3\envs\pytorch-gpu\python.exe

"%PY%" code\check_progress_web.py %*
if errorlevel 1 pause
endlocal
