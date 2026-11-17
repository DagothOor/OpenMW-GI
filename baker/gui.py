"""InteriorGI: окно управления бейкером и утилитами.

Запускает маленький веб-сервер только на этом компьютере (127.0.0.1) и
открывает страницу в браузере. Страница собирает настройки, запускает нужный
скрипт бейкера и показывает его вывод. Настройки сохраняются в gui_settings.json
рядом с этим файлом. Только стандартная библиотека Python.
"""
import json
import os
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS = os.path.join(HERE, "gui_settings.json")
PORT = 8765

DEFAULTS = {
    "cfg": r"C:\Users\racer\Documents\My Games\OpenMW\openmw.cfg",
    "out": r"D:\SteamLibrary\steamapps\common\Morrowind\mods\InteriorGI",
    "albedo": "", "albedo_suffix": "",
    "cells": "vivec*", "skip_existing": True, "phys_flames": True,
    "regions": "", "boxes": "1,-15,6,-8", "grids": "", "pad": "0",
    "spacing": "128", "rays": "128", "bounces": "3", "suns": "9", "hor": "32", "hor_fmt": "moments", "terr_spacing": "128",
    "vc_out": r"D:\SteamLibrary\steamapps\common\Morrowind\mods\VertexColorFix",
    "vanilla_dirs": r"D:\SteamLibrary\steamapps\common\Morrowind\mods\optimization patch",
    "ao_out": r"D:\SteamLibrary\steamapps\common\Morrowind\mods\AOBaked",
    "ao_src": "D:\\SteamLibrary\\steamapps\\common\\Morrowind\\mods\\Vurt's\\ascadian\n"
              "D:\\SteamLibrary\\steamapps\\common\\Morrowind\\mods\\Vurt's\\bitter coast",
    "ao_base": "D:\\SteamLibrary\\steamapps\\common\\Morrowind\\mods\\Vurt's\\ascadian\\Meshes\\f\\Новая папка",
    "ao_vanilla": "", "ao_rays": "256", "ao_bounces": "3", "ao_maxdist": "64", "ao_replace": False,
    "orm_out": r"D:\SteamLibrary\steamapps\common\Morrowind\mods\ORMfromSpec",
    "alb_lift": True, "alb_strength": "0.6",
    "alb_table_on": True, "alb_table": os.path.join(HERE, "albedo_table.csv"),
    "material_maps": "off",
    "int_area": False,
    "game": r"D:\SteamLibrary\steamapps\common\Morrowind",
    "game_maps": "spec",
}


def load_settings():
    s = dict(DEFAULTS)
    try:
        with open(SETTINGS, encoding="utf-8") as f:
            s.update(json.load(f))
    except (OSError, ValueError):
        pass
    return s


def save_settings(s):
    with open(SETTINGS, "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=1)


def lines(text):
    return [t.strip() for t in str(text).replace(";", "\n").splitlines() if t.strip()]


def build_command(job, s):
    """Command line for a job (list of arguments)."""
    py = [sys.executable, "-u"]
    albedo = ["--albedo-dir", s["albedo"], "--albedo-suffix", s["albedo_suffix"]] if s.get("albedo") else []
    if not s.get("alb_lift", True):
        albedo.append("--no-albedo-lift")
    albedo += ["--albedo-strength", str(s.get("alb_strength") or "0.6").replace(",", ".")]
    if s.get("alb_table_on", True) and s.get("alb_table"):
        albedo += ["--albedo-table", s["alb_table"]]
    albedo += ["--material-maps", s.get("material_maps") or "off"]
    if job == "interiors":
        cells = "*" if s.get("int_area") else s["cells"]   # area mode: the map decides, not the masks
        cmd = py + [os.path.join(HERE, "bake_interiors.py"), "--cfg", s["cfg"], "--out", s["out"], "--cells", cells]
        if s.get("skip_existing"):
            cmd.append("--skip-existing")
        if s.get("grey_bake"):
            cmd.append("--grey")
        if s.get("int_area"):
            boxes = lines(s["boxes"])
            if not boxes:
                raise ValueError("выбрано «только интерьеры из прямоугольников», но на карте ничего не выбрано")
            for b in boxes:
                cmd += ["--box=" + b.replace(" ", "")]
        if not s.get("phys_flames", True):
            cmd.append("--designer-lights")
        return cmd + albedo
    if job == "exteriors":
        cmd = py + [os.path.join(HERE, "bake_exteriors.py"), "--cfg", s["cfg"], "--out", s["out"],
                    "--spacing", s["spacing"], "--rays", s["rays"], "--bounces", s["bounces"], "--suns", s["suns"], "--horizon-spacing", s.get("hor", "32"),
                    "--horizon-format", s.get("hor_fmt") or "moments",
                    "--pad", s["pad"]]
        for r in lines(s["regions"]):
            cmd += ["--region", r]
        for b in lines(s["boxes"]):
            cmd += ["--box=" + b.replace(" ", "")]
        for g in lines(s["grids"]):
            cmd += ["--grid=" + g.replace(" ", "")]
        return cmd + albedo
    if job == "terrain":
        return py + [os.path.join(HERE, "terrain_bake.py"), "--cfg", s["cfg"], "--out", s["out"],
                     "--spacing", s.get("terr_spacing") or "128"]
    if job == "patch":
        return py + [os.path.join(HERE, "patch_shaders.py"), "--out", s["out"]]
    if job == "vcfix":
        cmd = py + [os.path.join(HERE, "vcfix.py"), "--cfg", s["cfg"], "--out", s["vc_out"]]
        for d in lines(s["vanilla_dirs"]):
            cmd += ["--vanilla-dir", d]
        return cmd
    if job == "aobake":
        cmd = py + [os.path.join(HERE, "aobake.py"), "--cfg", s["cfg"], "--out", s["ao_out"],
                    "--rays", s["ao_rays"], "--bounces", s["ao_bounces"], "--max-dist", s["ao_maxdist"]]
        for d in lines(s["ao_src"]):
            cmd += ["--src", d]
        for d in lines(s["ao_base"]):
            cmd += ["--base", d]
        for v in lines(s["ao_vanilla"]):
            cmd += ["--vanilla", v]
        for d in lines(s["vanilla_dirs"]):
            cmd += ["--vanilla-dir", d]
        if s.get("ao_replace"):
            cmd.append("--replace-paint")
        return cmd
    if job == "game_maps":
        return py + [os.path.join(HERE, "material_mode.py"), "--cfg", s["cfg"], "--game", s["game"],
                     "--mode", s.get("game_maps") or "spec"]
    if job == "spec2orm":
        return py + [os.path.join(HERE, "spec2orm.py"), "--cfg", s["cfg"], "--out", s["orm_out"]]
    raise ValueError(job)


class Runner:
    """One job at a time; its output is kept for the page."""

    def __init__(self):
        self.proc = None
        self.job = ""
        self.log = []
        self.lock = threading.Lock()
        self.started = 0.0

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, job, s):
        if self.running():
            return "уже идёт задача: " + self.job
        cmd = build_command(job, s)
        flags = 0
        if os.name == "nt":
            flags = 0x00004000 | 0x00000200  # BELOW_NORMAL_PRIORITY_CLASS | CREATE_NEW_PROCESS_GROUP
        env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONIOENCODING="utf-8")
        with self.lock:
            self.log = ["> " + " ".join('"%s"' % c if " " in c else c for c in cmd[2:])]
        self.job = job
        self.started = time.time()
        self.proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     env=env, creationflags=flags, encoding="utf-8", errors="replace")
        threading.Thread(target=self._read, daemon=True).start()
        return ""

    def _read(self):
        p = self.proc
        for line in p.stdout:
            with self.lock:
                self.log.append(line.rstrip("\n"))
                if len(self.log) > 5000:
                    del self.log[:1000]
        code = p.wait()
        with self.lock:
            self.log.append(f"— готово, код {code}, {(time.time() - self.started) / 60:.1f} мин —")

    def stop(self):
        if self.running():
            self.proc.terminate()

    def state(self, since):
        with self.lock:
            return {"running": self.running(), "job": self.job, "lines": self.log[since:], "total": len(self.log)}


RUNNER = Runner()

PAGE = r"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>InteriorGI</title>
<style>
:root{--bg:#1d1f22;--fg:#e4e4e4;--mut:#9aa0a6;--card:#26292d;--acc:#d9a441;--bd:#3a3e44}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,Segoe UI,sans-serif}
header{padding:14px 20px;border-bottom:1px solid var(--bd)}h1{margin:0;font-size:18px}
main{display:grid;grid-template-columns:minmax(380px,560px) 1fr;gap:16px;padding:16px 20px}
section{background:var(--card);border:1px solid var(--bd);border-radius:8px;padding:12px 14px;margin-bottom:12px}
h2{font-size:15px;margin:0 0 8px}label{display:block;margin:6px 0 2px;color:var(--mut);font-size:12px}
input[type=text],textarea,select{width:100%;box-sizing:border-box;background:#17191b;color:var(--fg);border:1px solid var(--bd);border-radius:5px;padding:5px 7px;font:13px Consolas,monospace}
textarea{height:46px;resize:vertical}.row{display:flex;gap:8px}.row>div{flex:1}
button{background:var(--acc);color:#1d1f22;border:0;border-radius:5px;padding:6px 14px;font-weight:600;cursor:pointer;margin-top:8px}
button.sec{background:#3a3e44;color:var(--fg)}button:disabled{opacity:.4;cursor:default}
.hint{color:var(--mut);font-size:12px;margin-top:4px}
#log{background:#111214;border:1px solid var(--bd);border-radius:8px;padding:10px;height:calc(40vh - 60px);min-height:160px;overflow:auto;white-space:pre-wrap;font:12px Consolas,monospace}
#status{color:var(--mut);margin-bottom:6px}
#mapbox{position:relative;height:56vh;min-height:320px;background:#0d1a26;border:1px solid var(--bd);border-radius:8px;overflow:hidden}
#map{width:100%;height:100%;display:block;cursor:crosshair}
#maptip{color:var(--mut);font-size:12px;margin:4px 0 2px;min-height:16px}
.legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12px;color:var(--mut);margin-top:4px}
.legend i{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:5px;vertical-align:-2px}
@media(max-width:900px){main{grid-template-columns:1fr}#log{height:50vh}}
</style></head><body>
<header><h1>InteriorGI — бейкер</h1></header>
<main><div>
<section><h2>Общее</h2>
<label>openmw.cfg</label><input type=text id=cfg>
<label>Папка мода (результат запекания)</label><input type=text id=out>
<div class=row><div><label>Albedo без AO (необязательно)</label><input type=text id=albedo></div>
<div><label>Суффикс albedo</label><input type=text id=albedo_suffix></div></div></section>

<section><h2>Отражающая способность при запекании</h2>
<div class=hint>Только для отражённого света в запечке; на экране текстуры не меняются. После изменения нужна перезапечка.</div>
<label><input type=checkbox id=alb_table_on> таблица материалов по именам текстур</label>
<input type=text id=alb_table>
<div class=hint>Текстура из таблицы получает отражающую способность своего материала (средняя по текстуре, рисунок сохраняется).</div>
<label><input type=checkbox id=alb_lift> кривая поправки для текстур не из таблицы</label>
<div class=row><div><label>Сила кривой: среднее → сила × √среднего</label><input type=text id=alb_strength></div>
<div><label>Карты материалов</label><select id=material_maps>
<option value=off>откл.</option><option value=orm>ORM (_orm: металл без диффузного отражения)</option>
<option value=gloss>_spec OpenMW (доля блика как в обычном OpenMW)</option></select></div></div></section>

<section><h2>Интерьеры</h2>
<label>Маски ячеек через ; (balmora*;vivec*), * — вся игра</label><input type=text id=cells>
<label><input type=checkbox id=int_area> интерьеры по карте: все, вход в которые в выбранных прямоугольниках (маски выше тогда не действуют)</label>
<div id=intsel class=hint></div>
<label><input type=checkbox id=skip_existing> пропускать уже запечённые</label>
<label><input type=checkbox id=grey_bake> отладочный режим: все поверхности серые (альбедо 0,5) — для сравнения с эталоном; на карте отмечается синим, «пропускать уже запечённые» такие ячейки перепекает обычным запеканием</label>
<label><input type=checkbox id=phys_flames> физическая яркость огня (свечи, лампы, факелы, костры в канделах); выкл. = как задал автор</label>
<button onclick="run('interiors')">Запечь интерьеры</button>
<button class=sec onclick="run('patch')">Обновить шейдеры запечённых</button>
<div class=hint>«Обновить шейдеры» переносит новый код в уже запечённые ячейки без перезапекания.</div></section>

<section><h2>Экстерьеры</h2>
<label>Регионы по имени ячеек (по одному в строке)</label><textarea id=regions></textarea>
<label>Прямоугольники ячеек x0,y0,x1,y1 (по одному в строке)</label><textarea id=boxes></textarea>
<label>Отдельные ячейки x,y</label><textarea id=grids></textarea>
<div class=row><div><label>Расширить регион, ячеек</label><input type=text id=pad></div>
<div><label>Шаг проб</label><input type=text id=spacing></div>
<div><label>Лучей</label><input type=text id=rays></div>
<div><label>Отражений</label><input type=text id=bounces></div>
<div><label>Положений солнца</label><input type=text id=suns></div>
<div><label>Шаг карты теней от солнца (0 = без неё)</label><input type=text id=hor></div>
<div><label>Формат карты теней от солнца</label><select id=hor_fmt>
<option value=moments>моменты восхода и захода (4 байта, как биты)</option>
<option value=sdf>расстояние до края (вчетверо больше)</option>
<option value=bits>биты (старый, шаг 16)</option></select></div></div>
<button onclick="run('exteriors')">Запечь экстерьеры</button>
<h2>Тени от гор вдали</h2>
<div class=hint>Для каждой вершины ландшафта всего мира — когда солнце выходит из-за рельефа и когда за него уходит. Работает дальше карты теней движка там, где нет своей карты теней от солнца. Только ландшафт, без объектов. Шейдеры обновляются сами.</div>
<div class=row><div><label>Шаг, единиц</label><select id=terr_spacing>
<option value=128>128 (каждая вершина ландшафта)</option>
<option value=256>256 (вчетверо меньше памяти)</option></select></div></div>
<button onclick="run('terrain')">Запечь тени ландшафта</button></section>

<section><h2>Модели</h2>
<label>Папки модов, которые только перепаковывают ванильные модели (MOP)</label><textarea id=vanilla_dirs></textarea>
<label>vcfix: куда писать</label><input type=text id=vc_out>
<button onclick="run('vcfix')">Снять ванильное затенение (vcfix)</button>
<label>aobake: папки модов (по одной в строке)</label><textarea id=ao_src></textarea>
<label>aobake: оригиналы с покраской автора</label><textarea id=ao_base></textarea>
<label>aobake: ванильные модели по маске (meshes/x/ex_hlaalu_stair*)</label><textarea id=ao_vanilla></textarea>
<label>aobake: куда писать</label><input type=text id=ao_out>
<div class=row><div><label>Лучей</label><input type=text id=ao_rays></div>
<div><label>Отражений</label><input type=text id=ao_bounces></div>
<div><label>Дальность лучей</label><input type=text id=ao_maxdist></div></div>
<label><input type=checkbox id=ao_replace> в моделях без оригинала заменять старую яркость (там старое AO)</label>
<button onclick="run('aobake')">Запечь AO в вершины</button>
<div class=hint>Дальность 64 — половина шага проб: дальнее затенение уже в пробах.</div></section>

<section><h2>Текстуры</h2>
<label>Папка игры (с openmw.exe и resources)</label><input type=text id=game>
<label>Карты материалов в игре</label><select id=game_maps>
<option value=spec>_spec OpenMW (RGB сила блика, альфа блеск) — блик как в обычном OpenMW</option>
<option value=orm>ORM (_orm: R затенение, G шероховатость, B металл)</option></select>
<button onclick="run('game_maps')">Применить в игре</button>
<div class=hint>Меняет «specular map pattern» в settings.cfg и чтение карт в шейдере игры. Игра должна быть закрыта: при выходе она перезаписывает settings.cfg. Для ORM текстуры без _orm остаются без карт: их делает кнопка ниже.</div>
<label>spec2orm: куда писать</label><input type=text id=orm_out>
<button onclick="run('spec2orm')">Сделать ORM из _spec</button></section>
</div>
<div>
<section><h2>Карта экстерьеров</h2>
<div id=mapbox><canvas id=map></canvas></div>
<div id=maptip>—</div>
<div class=legend><span><i style="background:#3fae5a"></i>запечено, шейдер актуален</span>
<span><i style="background:#e0902a"></i>запечено, шейдер не обновлён (нужно «Обновить шейдеры»)</span>
<span><i style="background:#d04040"></i>нужно запечь заново</span>
<span><i style="background:#a35fd0;border-radius:6px"></i>интерьер запечён старой версией бейкера (нужно перепечь)</span>
<span><i style="background:#3f7fd0;border-radius:6px"></i>интерьер запечён в отладочном режиме (всё серое)</span>
<span><i style="background:transparent;border:2px dashed #f2d74e;width:8px;height:8px"></i>выбрано для запекания</span>
<span><i style="background:#cfd3d8;border-radius:6px"></i>точка в углу ячейки: интерьеры с входом здесь (цвет как выше, светлая — есть незапечённые; видна при приближении)</span></div>
<div id=intstate class=hint></div>
<div class=hint>Левая кнопка: протянуть — выбрать прямоугольник ячеек (попадает в «Прямоугольники ячеек»); щелчок по выбранному — убрать. Колесо — масштаб, правая кнопка — сдвиг.</div>
<button class=sec onclick="loadMap(true)">Обновить карту</button> <button class=sec onclick="clearBoxes()">Снять выбор</button>
</section>
<div id=status>—</div><button class=sec id=stop onclick="stopJob()">Остановить</button>
<div id=log></div></div></main>
<script>
const F=['cfg','out','albedo','albedo_suffix','cells','skip_existing','phys_flames','regions','boxes','grids','pad','spacing','rays','bounces','suns','hor','hor_fmt','terr_spacing','vc_out','vanilla_dirs','ao_out','ao_src','ao_base','ao_vanilla','ao_rays','ao_bounces','ao_maxdist','ao_replace','orm_out','alb_lift','alb_strength','alb_table_on','alb_table','material_maps','int_area','game','game_maps','grey_bake'];
let total=0,wasRunning=false;
function vals(){const o={};for(const k of F){const e=document.getElementById(k);o[k]=e.type=='checkbox'?e.checked:e.value}return o}
async function init(){const s=await (await fetch('/settings')).json();for(const k of F){const e=document.getElementById(k);if(e.type=='checkbox')e.checked=!!s[k];else e.value=s[k]??''}
document.getElementById('boxes').addEventListener('input',draw);loadMap(false);poll()}
// ---------------- exterior map ----------------
const M={cells:[],byKey:{},names:[],regions:[],img:null,bx:[0,0,0,0],cx:0,cy:0,sc:8,drag:null,pan:null,loaded:false};
const STC={current:'#3fae5a',outdated:'#e0902a',broken:'#d04040',missing:'#d04040',grey:'#3f7fd0',olddata:'#a35fd0'};
const STN={olddata:'запечено старой версией бейкера (нет долей ламп, AO, глубоких карт теней) — нужно перепечь',grey:'отладочное запекание: всё серое',current:'шейдер актуален',outdated:'шейдер не обновлён — нужно «Обновить шейдеры»',broken:'нужно запечь заново (в шейдере нет данных запекания)',missing:'шейдер не найден — нужно запечь заново'};
async function loadMap(force){
 const tip=document.getElementById('maptip');tip.textContent='Загрузка карты…';
 try{const q='/mapdata?cfg='+encodeURIComponent(document.getElementById('cfg').value)+'&out='+encodeURIComponent(document.getElementById('out').value);
 const d=await (await fetch(q)).json();
 if(d.error){tip.textContent='Карта: '+d.error;return}
 M.cells=d.world.cells;M.regions=d.baked.regions;M.byKey={};M.ints=d.world.interiors||[];M.states=d.baked.states||{};M.cellInt={};
 M.ints.forEach((it,i)=>{for(const g of it[2])(M.cellInt[g[0]+','+g[1]]=M.cellInt[g[0]+','+g[1]]||[]).push(i)});
 let x0=1e9,y0=1e9,x1=-1e9,y1=-1e9;const nm={};
 for(const c of M.cells){M.byKey[c[0]+','+c[1]]=c;x0=Math.min(x0,c[0]);y0=Math.min(y0,c[1]);x1=Math.max(x1,c[0]);y1=Math.max(y1,c[1]);
  if(c[2]){(nm[c[2]]=nm[c[2]]||[]).push(c)}}
 M.names=Object.entries(nm).map(([n,a])=>[n,a.reduce((s,c)=>s+c[0],0)/a.length+0.5,a.reduce((s,c)=>s+c[1],0)/a.length+0.5,a.length]).sort((p,q)=>q[3]-p[3]);
 M.bx=[x0,y0,x1,y1];buildImage();
 if(!M.loaded||force){M.cx=(x0+x1+1)/2;M.cy=(y0+y1+1)/2;fit()}M.loaded=true;
 const it=d.baked.interiors;document.getElementById('intstate').textContent='Интерьеры: '+it.current+' актуальны, '+it.outdated+' с необновлённым шейдером, '+it.broken+' нужно запечь заново'+(it.olddata?', '+it.olddata+' запечены старой версией (нужно перепечь)':'')+(it.grey?', '+it.grey+' отладочных (серых)':'')+'.';
 tip.textContent='—';draw()}catch(e){tip.textContent='Карта: '+e}}
function buildImage(){const [x0,y0,x1,y1]=M.bx;const W=(x1-x0+1)*9,H=(y1-y0+1)*9;
 const cv=document.createElement('canvas');cv.width=W;cv.height=H;const g=cv.getContext('2d');const im=g.createImageData(W,H);
 for(const c of M.cells){if(!c[3])continue;const b=atob(c[3]);
  for(let r=0;r<9;r++)for(let q=0;q<9;q++){let h=b.charCodeAt(r*9+q);if(h>127)h-=256;
   const px=(c[0]-x0)*9+q,py=(y1-c[1])*9+(8-r),o=(py*W+px)*4;
   if(h<0){const k=Math.max(0,1+h/40);im.data[o]=20+20*k;im.data[o+1]=45+35*k;im.data[o+2]=70+40*k}
   else{const k=Math.min(1,h/90);im.data[o]=88+110*k;im.data[o+1]=96+95*k;im.data[o+2]=72+95*k}
   im.data[o+3]=255}}
 g.putImageData(im,0,0);M.img=cv}
function fit(){const cv=document.getElementById('map');const [x0,y0,x1,y1]=M.bx;
 M.sc=Math.max(2,Math.min(cv.clientWidth/(x1-x0+1),cv.clientHeight/(y1-y0+1)))}
function toScr(x,y){const cv=document.getElementById('map');return[(x-M.cx)*M.sc+cv.width/2,(M.cy-y)*M.sc+cv.height/2]}
function toCell(px,py){const cv=document.getElementById('map');return[Math.floor((px-cv.width/2)/M.sc+M.cx),Math.floor(M.cy-(py-cv.height/2)/M.sc)]}
function boxes(){return document.getElementById('boxes').value.split(/\n|;/).map(t=>t.replace(/\s/g,'')).filter(t=>t).map(t=>t.split(',').map(Number)).filter(a=>a.length==4&&a.every(v=>!isNaN(v)))
 .map(a=>[Math.min(a[0],a[2]),Math.min(a[1],a[3]),Math.max(a[0],a[2]),Math.max(a[1],a[3])])}
function setBoxes(b){document.getElementById('boxes').value=b.map(a=>a.join(',')).join('\n');draw()}
function clearBoxes(){setBoxes([])}
function rect(g,a,fill,stroke,dash){const [sx,sy]=toScr(a[0],a[3]+1);const w=(a[2]-a[0]+1)*M.sc,h=(a[3]-a[1]+1)*M.sc;
 if(fill){g.fillStyle=fill;g.fillRect(sx,sy,w,h)}g.setLineDash(dash||[]);g.lineWidth=2;g.strokeStyle=stroke;g.strokeRect(sx+1,sy+1,w-2,h-2);g.setLineDash([])}
function draw(){selSummary();const cv=document.getElementById('map');if(cv.width!=cv.clientWidth||cv.height!=cv.clientHeight){cv.width=cv.clientWidth;cv.height=cv.clientHeight}
 const g=cv.getContext('2d');g.fillStyle='#0d1a26';g.fillRect(0,0,cv.width,cv.height);if(!M.img)return;
 const [x0,y0,x1,y1]=M.bx;const [sx,sy]=toScr(x0,y1+1);g.imageSmoothingEnabled=M.sc<9;g.drawImage(M.img,sx,sy,(x1-x0+1)*M.sc,(y1-y0+1)*M.sc);
 if(M.sc>=12){g.strokeStyle='rgba(0,0,0,0.18)';g.lineWidth=1;g.beginPath();
  for(let x=x0;x<=x1+1;x++){const p=toScr(x,0)[0];g.moveTo(p,0);g.lineTo(p,cv.height)}
  for(let y=y0;y<=y1+1;y++){const p=toScr(0,y)[1];g.moveTo(0,p);g.lineTo(cv.width,p)}g.stroke()}
 for(const r of M.regions){const c=STC[r.state]||'#d04040';rect(g,r.cells,c+'55',c)}
 if(M.sc>=10)for(const k in M.cellInt){const n=intCount(M.cellInt[k]);const [x,y]=k.split(',').map(Number);const [px,py]=toScr(x+0.78,y+0.78);
  g.beginPath();g.arc(px,py,Math.max(3,M.sc*0.08),0,7);g.fillStyle=n.none+n.broken?'#cfd3d8':(n.olddata?STC.olddata:(n.outdated?STC.outdated:(n.grey?STC.grey:STC.current)));g.fill();g.lineWidth=1;g.strokeStyle='#000';g.stroke()}
 for(const b of boxes())rect(g,b,'rgba(242,215,78,0.15)','#f2d74e',[6,4]);
 if(M.drag&&M.drag.moved){const a=[Math.min(M.drag.a[0],M.drag.b[0]),Math.min(M.drag.a[1],M.drag.b[1]),Math.max(M.drag.a[0],M.drag.b[0]),Math.max(M.drag.a[1],M.drag.b[1])];rect(g,a,'rgba(242,215,78,0.25)','#fff',[4,3])}
 if(M.sc>=6){g.font=(M.sc>=14?'12px':'10px')+' system-ui';g.textAlign='center';
  const used=[];   // labels that would overlap one already drawn are left out (larger places first)
  for(const [n,x,y] of M.names){const [px,py]=toScr(x,y);if(px<-50||py<-20||px>cv.width+50||py>cv.height+20)continue;
   const w=g.measureText(n).width/2+3,h=8;if(used.some(u=>Math.abs(u[0]-px)<u[2]+w&&Math.abs(u[1]-py)<2*h))continue;used.push([px,py,w]);
   g.fillStyle='rgba(0,0,0,0.6)';g.fillText(n,px+1,py+1);g.fillStyle='#f4f4f4';g.fillText(n,px,py)}}}
function inBox(c,a){return c[0]>=a[0]&&c[0]<=a[2]&&c[1]>=a[1]&&c[1]<=a[3]}
// interiors (indices into M.ints) -> counts by state of their shader
function intCount(idx){const n={all:idx.length,current:0,outdated:0,broken:0,grey:0,olddata:0,none:0};
 for(const i of idx){const st=M.states[M.ints[i][1]];n[st&&n[st]!==undefined?st:'none']++}return n}
function intText(n){return n.all+' (актуальны '+n.current+', не обновлены '+n.outdated+', нужно перезапечь '+n.broken+', запечены старой версией '+n.olddata+', отладочных серых '+n.grey+', не запечены '+n.none+')'}
function selSummary(){const el=document.getElementById('intsel');if(!el)return;const b=boxes();
 if(!M.ints||!b.length){el.textContent=b.length?'':'На карте ничего не выбрано.';return}
 const set=new Set();for(const a of b)for(let x=a[0];x<=a[2];x++)for(let y=a[1];y<=a[3];y++)for(const i of (M.cellInt[x+','+y]||[]))set.add(i);
 el.textContent='Интерьеров с входом в выбранных прямоугольниках: '+intText(intCount([...set]))}
(function(){const cv=document.getElementById('map');
 cv.addEventListener('contextmenu',e=>e.preventDefault());
 cv.addEventListener('mousedown',e=>{const r=cv.getBoundingClientRect(),px=e.clientX-r.left,py=e.clientY-r.top;
  if(e.button==2){M.pan={x:px,y:py,cx:M.cx,cy:M.cy};return}
  if(e.button==0){const c=toCell(px,py);M.drag={a:c,b:c,moved:false}}});
 window.addEventListener('mousemove',e=>{const r=cv.getBoundingClientRect(),px=e.clientX-r.left,py=e.clientY-r.top;
  if(M.pan){M.cx=M.pan.cx-(px-M.pan.x)/M.sc;M.cy=M.pan.cy+(py-M.pan.y)/M.sc;draw();return}
  const c=toCell(px,py);
  if(M.drag){if(c[0]!=M.drag.b[0]||c[1]!=M.drag.b[1]){M.drag.b=c;M.drag.moved=true}draw()}
  if(px>=0&&py>=0&&px<=r.width&&py<=r.height){const k=M.byKey[c[0]+','+c[1]];let t='ячейка '+c[0]+','+c[1]+(k&&k[2]?' — '+k[2]:'');
   for(const g of M.regions)if(inBox(c,g.cells))t+=' — запечено: '+g.names[0]+', '+STN[g.state];
   const ii=M.cellInt[c[0]+','+c[1]];if(ii)t+=' — интерьеров: '+intText(intCount(ii));
   document.getElementById('maptip').textContent=t}});
 window.addEventListener('mouseup',e=>{if(M.pan){M.pan=null;return}if(!M.drag)return;const d=M.drag;M.drag=null;
  let b=boxes();
  if(!d.moved){const i=b.findIndex(a=>inBox(d.a,a));if(i>=0){b.splice(i,1);setBoxes(b)}else{b.push([d.a[0],d.a[1],d.a[0],d.a[1]]);setBoxes(b)}return}
  b.push([Math.min(d.a[0],d.b[0]),Math.min(d.a[1],d.b[1]),Math.max(d.a[0],d.b[0]),Math.max(d.a[1],d.b[1])]);setBoxes(b)});
 cv.addEventListener('wheel',e=>{e.preventDefault();const r=cv.getBoundingClientRect(),px=e.clientX-r.left,py=e.clientY-r.top;
  const wx=(px-cv.width/2)/M.sc+M.cx,wy=M.cy-(py-cv.height/2)/M.sc;M.sc=Math.max(2,Math.min(80,M.sc*(e.deltaY<0?1.2:1/1.2)));
  M.cx=wx-(px-cv.width/2)/M.sc;M.cy=wy+(py-cv.height/2)/M.sc;draw()},{passive:false});
 window.addEventListener('resize',draw)})();
async function run(job){const r=await (await fetch('/run',{method:'POST',body:JSON.stringify({job,settings:vals()})})).json();if(r.error)alert(r.error);total=0;document.getElementById('log').textContent=''}
async function stopJob(){await fetch('/stop',{method:'POST'})}
async function poll(){try{const s=await (await fetch('/state?since='+total)).json();const L=document.getElementById('log');const atEnd=L.scrollTop+L.clientHeight>=L.scrollHeight-20;
if(s.total<total){L.textContent='';total=0}
if(s.lines.length){L.textContent+=(L.textContent?'\n':'')+s.lines.join('\n');total=s.total;if(atEnd)L.scrollTop=L.scrollHeight}
document.getElementById('status').textContent=s.running?('Идёт: '+s.job):(s.job?('Завершено: '+s.job):'Ничего не запущено');
document.getElementById('stop').disabled=!s.running;
if(wasRunning&&!s.running)loadMap(false);wasRunning=s.running;
document.querySelectorAll('main button:not(#stop)').forEach(b=>b.disabled=s.running)}catch(e){}setTimeout(poll,700)}
init();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif self.path == "/settings":
            self._send(200, json.dumps(load_settings(), ensure_ascii=False))
        elif self.path.startswith("/mapdata"):
            from urllib.parse import parse_qs, urlparse
            q = parse_qs(urlparse(self.path).query)
            s = load_settings()
            cfg = (q.get("cfg") or [s.get("cfg", "")])[0]
            out = (q.get("out") or [s.get("out", "")])[0]
            try:
                # the map compares every shader with what a rebuild would make
                # from the templates NOW on disk: reload them (the GUI keeps
                # running while the baker is updated; with the templates read
                # at its start every shader looked outdated after an update)
                import importlib
                import map_data
                import rebuild_shaders
                import writer
                importlib.reload(writer)
                importlib.reload(rebuild_shaders)
                importlib.reload(map_data)
                body = {"world": map_data.world(cfg), "baked": map_data.baked(out)}
            except Exception as e:  # noqa: BLE001
                body = {"error": f"{type(e).__name__}: {e}"}
            self._send(200, json.dumps(body, ensure_ascii=False))
        elif self.path.startswith("/state"):
            since = 0
            if "since=" in self.path:
                try:
                    since = int(self.path.split("since=")[1])
                except ValueError:
                    since = 0
            self._send(200, json.dumps(RUNNER.state(since), ensure_ascii=False))
        else:
            self._send(404, "{}")

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n).decode("utf-8") if n else "{}"
        if self.path == "/run":
            req = json.loads(body)
            s = load_settings()
            s.update(req.get("settings", {}))
            save_settings(s)
            try:
                err = RUNNER.start(req.get("job", ""), s)
            except (ValueError, OSError) as e:
                err = str(e)
            self._send(200, json.dumps({"error": err}, ensure_ascii=False))
        elif self.path == "/stop":
            RUNNER.stop()
            self._send(200, "{}")
        else:
            self._send(404, "{}")


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://127.0.0.1:{PORT}/"
    print(f"InteriorGI: {url}  (закройте это окно, чтобы выйти)")
    threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        RUNNER.stop()


if __name__ == "__main__":
    main()
