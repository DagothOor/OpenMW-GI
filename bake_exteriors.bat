@echo off
chcp 65001 >nul
setlocal
rem ======== настройки ========
rem openmw.cfg и папка мода, куда пишется результат
set "CFG=C:\Users\beatb\OneDrive\Документы\My Games\OpenMW\openmw.cfg"
set "OUT=E:\SteamLibrary\steamapps\common\Morrowind\mods\InteriorGI"
rem что запекать:
rem   --region Имя      прямоугольник вокруг всех внешних ячеек с этим именем (город с улицами и водой)
rem   --pad N           расширить каждый --region на N ячеек во все стороны
rem   --box x0,y0,x1,y1 прямоугольник ячеек по координатам (номера ячеек, не единицы игры)
rem   --grid x,y        одна ячейка
rem несколько: REGIONS=--region Balmora --region Caldera --pad 1
rem Вивек: все кантоны и Храм (ячейки X 2..5, Y -14..-9) плюс одна ячейка вокруг
rem "REGIONS=--box 1,-15,6,-8"
set "REGIONS=--region Caldera"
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
start "" /b /wait /low "%HERE%python\python.exe" "%HERE%baker\bake_exteriors.py" --cfg "%CFG%" --out "%OUT%" %REGIONS% %EXTRA%
echo.
pause
