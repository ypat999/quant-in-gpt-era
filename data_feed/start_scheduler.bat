@echo off
chcp 65001 >nul
setlocal
set "ROOT=%~dp0.."
if not defined QUANT_LAB_PYTHON set "QUANT_LAB_PYTHON=python"
set "PYTHONPATH=%ROOT%\src"
echo Using interpreter: %QUANT_LAB_PYTHON%
"%QUANT_LAB_PYTHON%" "%~dp0scheduler.py"
exit /b %ERRORLEVEL%
