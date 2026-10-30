@echo off
chcp 65001 >nul
setlocal
rem ======== настройки ========
set "CFG=C:\Users\beatb\OneDrive\Документы\My Games\OpenMW\openmw.cfg"
rem куда писать исправленные копии моделей
set "OUT=E:\SteamLibrary\steamapps\common\Morrowind\mods\VertexColorFix"
rem папки модов, которые только перепаковывают ванильные модели (их модели тоже обрабатываются);
rem несколько: VANILLA=--vanilla-dir "папка1" --vanilla-dir "папка2"
set VANILLA=--vanilla-dir "E:\SteamLibrary\steamapps\common\Morrowind\mods\optimization patch"
rem ===========================

set "HERE=%~dp0"
set "PATH=%HERE%python;%HERE%python\Library\bin;%PATH%"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONHOME="
start "" /b /wait /low "%HERE%python\python.exe" "%HERE%baker\vcfix.py" --cfg "%CFG%" --out "%OUT%" %VANILLA%
echo.
pause
