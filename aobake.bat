@echo off
chcp 65001 >nul
setlocal
rem Запекание AO в цвета вершин моделей (вместо Blender).
rem ======== настройки ========
set "CFG=C:\Users\beatb\OneDrive\Документы\My Games\OpenMW\openmw.cfg"
rem куда писать модели с AO
set "OUT=E:\SteamLibrary\steamapps\common\Morrowind\mods\AOBaked"
rem папки модов, все модели которых обработать (--src "папка", можно несколько)
set SOURCES=--src "E:\SteamLibrary\steamapps\common\Morrowind\mods\Vurt's\ascadian" --src "E:\SteamLibrary\steamapps\common\Morrowind\mods\Vurt's\bitter coast" --src "E:\SteamLibrary\steamapps\common\Morrowind\mods\Vurt's\mournhold" --src "E:\SteamLibrary\steamapps\common\Morrowind\mods\Vurt's\solstheim"
rem папки с оригинальными моделями (покраска автора без AO), ищутся по имени файла (--base "папка", можно несколько).
rem Для моделей, у которых оригинала нет, текущий цвет вершин сохраняется целиком и умножается на AO.
rem Если в таких моделях уже запечено старое AO, добавьте --replace-paint: тогда от их цвета остаётся только оттенок.
set BASE=--base "E:\SteamLibrary\steamapps\common\Morrowind\mods\Vurt's\ascadian\Meshes\f\Новая папка"
rem ванильные модели по маске пути в игре (--vanilla "meshes/x/ex_hlaalu_stair*", можно несколько); пусто = не брать
set VANILLA=
rem папки модов, которые только перепаковывают ванильные модели: их модели тоже считаются ванильными
rem (у ванильных перед запеканием убирается нарисованное затенение, у моделей модов покраска сохраняется)
set VANILLA_DIRS=--vanilla-dir "E:\SteamLibrary\steamapps\common\Morrowind\mods\optimization patch"
rem лучей на вершину, отражений внутри модели
set "RAYS=256"
set "BOUNCES=3"
rem ===========================

set "HERE=%~dp0"
set "PATH=%HERE%python;%HERE%python\Library\bin;%PATH%"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONHOME="
start "" /b /wait /low "%HERE%python\python.exe" "%HERE%baker\aobake.py" --cfg "%CFG%" --out "%OUT%" %SOURCES% %BASE% %VANILLA% %VANILLA_DIRS% --rays %RAYS% --bounces %BOUNCES%
echo.
pause
