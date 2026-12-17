@echo off
setlocal
if defined BTR_PYTHON (
  "%BTR_PYTHON%" "%~dp0mem" %*
) else (
  python "%~dp0mem" %*
)
