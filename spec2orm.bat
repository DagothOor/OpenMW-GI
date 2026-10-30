@echo off
chcp 65001 >nul
setlocal
rem ORM-карты (R затенение, G шероховатость, B металличность) для всех текстур,
rem у которых есть _spec, но нет _orm. Шероховатость берётся из альфы _spec.
rem ======== настройки ========
set "CFG=C:\Users\beatb\OneDrive\Документы\My Games\OpenMW\openmw.cfg"
set "OUT=E:\SteamLibrary\steamapps\common\Morrowind\mods\ORMfromSpec"
rem ===========================

set "HERE=%~dp0"
set "PATH=%HERE%python;%HERE%python\Library\bin;%PATH%"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONHOME="
start "" /b /wait /low "%HERE%python\python.exe" "%HERE%baker\spec2orm.py" --cfg "%CFG%" --out "%OUT%"
echo.
pause
