@echo off
setlocal
if defined BTR_PYTHON (
  "%BTR_PYTHON%" "%~dp0toolbox" %*
) else (
  python "%~dp0toolbox" %*
)
