InteriorGI — запекание освещения интерьеров OpenMW

Всё нужное уже внутри: своя копия Python 3.12 с numpy, numba, Pillow
(папка python), программа запекания (папка baker). Ничего ставить не надо.

1. Откройте bake_all.bat Блокнотом и при необходимости поправьте строки
   в блоке "настройки" (CFG, OUT, CELLS, ALBEDO, ALBEDO_SUFFIX).
2. Перед первым запуском удалите в mods\InteriorGI папки shaders и
   textures\interiorgi (там старый пробный результат).
3. Дважды щёлкните bake_all.bat.
4. Проверка в игре: перезапустить игру, в консоли  coc "Hlormaren, Dome"
5. Для всей игры: CELLS=*  и запустить ещё раз. Последний запуск всегда с *,
   потому что список помещений мода пишется по последнему запуску.

Помещения, запечённые старой версией (до физического освещения),
запекаются заново автоматически, удалять ничего не нужно.

Прерванный запуск продолжается с места остановки (готовые помещения
пропускаются). Чтобы пересчитать всё, снова удалите папки из п.2.

Python: conda-forge (PSF license), numpy/numba/llvmlite (BSD), Pillow (HPND),
es3lib (GPL-3).

Физическое освещение движка (нужно для мода):
  в resources\shaders игры лежат исправленные шейдеры Wareya PBR 0.51
  (objects.frag, terrain.frag, groundcover.frag/.vert, lib\light\lighting_pbr.glsl).
  Оригиналы сохранены в resources\shaders_vanilla_backup — чтобы вернуть
  ванильный вид, скопируйте их обратно и удалите lighting_pbr.glsl.
  settings.cfg, [Shaders]:  force per pixel lighting = true,
  clamp lighting = false, light bounds multiplier = 2,
  minimum interior brightness = 0
