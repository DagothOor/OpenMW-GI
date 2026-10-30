@echo off
chcp 65001 >nul
setlocal
rem Окно бейкера в браузере: http://127.0.0.1:8765 (открывается само).
rem Это окно консоли не закрывать, пока работаете в бейкере.
set "HERE=%~dp0"
set "PATH=%HERE%python;%HERE%python\Library\bin;%PATH%"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONHOME="
"%HERE%python\python.exe" "%HERE%baker\gui.py"
echo.
pause
