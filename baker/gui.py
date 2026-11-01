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
    "cfg": r"C:\Users\beatb\OneDrive\Документы\My Games\OpenMW\openmw.cfg",
    "out": r"E:\SteamLibrary\steamapps\common\Morrowind\mods\InteriorGI",
    "albedo": "", "albedo_suffix": "",
    "cells": "vivec*", "skip_existing": True, "phys_flames": True,
    "regions": "", "boxes": "1,-15,6,-8", "grids": "", "pad": "0",
    "spacing": "128", "rays": "128", "bounces": "3", "suns": "9", "hor": "32",
    "vc_out": r"E:\SteamLibrary\steamapps\common\Morrowind\mods\VertexColorFix",
    "vanilla_dirs": r"E:\SteamLibrary\steamapps\common\Morrowind\mods\optimization patch",
    "ao_out": r"E:\SteamLibrary\steamapps\common\Morrowind\mods\AOBaked",
    "ao_src": "E:\\SteamLibrary\\steamapps\\common\\Morrowind\\mods\\Vurt's\\ascadian\n"
              "E:\\SteamLibrary\\steamapps\\common\\Morrowind\\mods\\Vurt's\\bitter coast",
    "ao_base": "E:\\SteamLibrary\\steamapps\\common\\Morrowind\\mods\\Vurt's\\ascadian\\Meshes\\f\\Новая папка",
    "ao_vanilla": "", "ao_rays": "256", "ao_bounces": "3", "ao_maxdist": "64", "ao_replace": False,
    "orm_out": r"E:\SteamLibrary\steamapps\common\Morrowind\mods\ORMfromSpec",
    "alb_lift": True, "alb_strength": "0.6",
    "alb_table_on": True, "alb_table": os.path.join(HERE, "albedo_table.csv"),
    "material_maps": "off",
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
        cmd = py + [os.path.join(HERE, "bake_interiors.py"), "--cfg", s["cfg"], "--out", s["out"], "--cells", s["cells"]]
        if s.get("skip_existing"):
            cmd.append("--skip-existing")
        if not s.get("phys_flames", True):
            cmd.append("--designer-lights")
        return cmd + albedo
    if job == "exteriors":
        cmd = py + [os.path.join(HERE, "bake_exteriors.py"), "--cfg", s["cfg"], "--out", s["out"],
                    "--spacing", s["spacing"], "--rays", s["rays"], "--bounces", s["bounces"], "--suns", s["suns"], "--horizon-spacing", s.get("hor", "32"),
                    "--pad", s["pad"]]
        for r in lines(s["regions"]):
            cmd += ["--region", r]
        for b in lines(s["boxes"]):
            cmd += ["--box=" + b.replace(" ", "")]
        for g in lines(s["grids"]):
            cmd += ["--grid=" + g.replace(" ", "")]
        return cmd + albedo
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
#log{background:#111214;border:1px solid var(--bd);border-radius:8px;padding:10px;height:calc(100vh - 150px);overflow:auto;white-space:pre-wrap;font:12px Consolas,monospace}
#status{color:var(--mut);margin-bottom:6px}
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
<option value=gloss>glossiness (_spec OpenMW: доля блика)</option></select></div></div></section>

<section><h2>Интерьеры</h2>
<label>Маски ячеек через ; (balmora*;vivec*), * — вся игра</label><input type=text id=cells>
<label><input type=checkbox id=skip_existing> пропускать уже запечённые</label>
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
<div><label>Шаг карты теней от солнца (0 = без неё)</label><input type=text id=hor></div></div>
<button onclick="run('exteriors')">Запечь экстерьеры</button></section>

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
<label>spec2orm: куда писать</label><input type=text id=orm_out>
<button onclick="run('spec2orm')">Сделать ORM из _spec</button></section>
</div>
<div><div id=status>—</div><button class=sec id=stop onclick="stopJob()">Остановить</button>
<div id=log></div></div></main>
<script>
const F=['cfg','out','albedo','albedo_suffix','cells','skip_existing','phys_flames','regions','boxes','grids','pad','spacing','rays','bounces','suns','hor','vc_out','vanilla_dirs','ao_out','ao_src','ao_base','ao_vanilla','ao_rays','ao_bounces','ao_maxdist','ao_replace','orm_out','alb_lift','alb_strength','alb_table_on','alb_table','material_maps'];
let total=0;
function vals(){const o={};for(const k of F){const e=document.getElementById(k);o[k]=e.type=='checkbox'?e.checked:e.value}return o}
async function init(){const s=await (await fetch('/settings')).json();for(const k of F){const e=document.getElementById(k);if(e.type=='checkbox')e.checked=!!s[k];else e.value=s[k]??''}poll()}
async function run(job){const r=await (await fetch('/run',{method:'POST',body:JSON.stringify({job,settings:vals()})})).json();if(r.error)alert(r.error);total=0;document.getElementById('log').textContent=''}
async function stopJob(){await fetch('/stop',{method:'POST'})}
async function poll(){try{const s=await (await fetch('/state?since='+total)).json();const L=document.getElementById('log');const atEnd=L.scrollTop+L.clientHeight>=L.scrollHeight-20;
if(s.total<total){L.textContent='';total=0}
if(s.lines.length){L.textContent+=(L.textContent?'\n':'')+s.lines.join('\n');total=s.total;if(atEnd)L.scrollTop=L.scrollHeight}
document.getElementById('status').textContent=s.running?('Идёт: '+s.job):(s.job?('Завершено: '+s.job):'Ничего не запущено');
document.getElementById('stop').disabled=!s.running;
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
