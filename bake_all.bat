@echo off
chcp 65001 >nul
setlocal
rem ======== настройки ========
rem openmw.cfg и папка мода, куда пишется результат
set "CFG=C:\Users\beatb\OneDrive\Документы\My Games\OpenMW\openmw.cfg"
set "OUT=E:\SteamLibrary\steamapps\common\Morrowind\mods\InteriorGI"
rem какие помещения: несколько масок через ; (balmora*;hlormaren*), * для всей игры
rem уже запечённые помещения пропускаются (их шейдеры обновляет patch_shaders.bat);
rem чтобы перепечь заново, удалите строку SKIP ниже или оставьте её пустой: set "SKIP="
set "CELLS=vivec*"
set "SKIP=--skip-existing"
rem папка с albedo без AO только для запекания (пусто = текстуры игры)
set "ALBEDO="
rem суффикс в именах этих файлов, например _albedo (пусто = имена как у игры)
set "ALBEDO_SUFFIX="
rem ===========================

set "HERE=%~dp0"
rem своя копия Python в папке python, системный не нужен
set "PATH=%HERE%python;%HERE%python\Library\bin;%PATH%"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONHOME="
set "EXTRA="
if defined ALBEDO set EXTRA=--albedo-dir "%ALBEDO%" --albedo-suffix "%ALBEDO_SUFFIX%"
rem низкий приоритет: компьютер остаётся отзывчивым, запекание берёт свободное время процессора
start "" /b /wait /low "%HERE%python\python.exe" "%HERE%baker\bake_interiors.py" --cfg "%CFG%" --out "%OUT%" --cells "%CELLS%" %SKIP% %EXTRA%
echo.
pause
