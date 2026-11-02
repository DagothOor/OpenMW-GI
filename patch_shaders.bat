@echo off
chcp 65001 >nul
setlocal
rem Обновляет уже запечённые шейдеры до текущего шаблона без нового запекания
rem (код теней ламп, вывод). Запечённые данные не трогает.
set "OUT=D:\SteamLibrary\steamapps\common\Morrowind\mods\InteriorGI"

set "HERE=%~dp0"
set "PATH=%HERE%python;%HERE%python\Library\bin;%PATH%"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONHOME="
"%HERE%python\python.exe" "%HERE%baker\patch_shaders.py" --out "%OUT%"
echo.
pause
