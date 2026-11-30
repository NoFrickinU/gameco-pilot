"""GameCo-Pilot web UI for the launcher (replaces the console menu).

Start/stop runs `main.py --game <key>` as its own process, exactly like run.bat, so the transparent
always-on-top overlay and cue arrows still pop up over your game. This page mirrors what they show,
keeps the log, and edits config.yaml (comments are kept).
Run standalone: `python webui.py` then open http://127.0.0.1:5000
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from collections import deque

import yaml
from flask import Flask, jsonify, request

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, "config.yaml")
PY = sys.executable
NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0  # no console window; the overlay still shows
PORT = int(os.environ.get("PORT", 5000))

GAMES = {  # key -> (name, blurb, icon) ; keys match PLUGIN_REGISTRY in main.py
    "super_auto_pets": ("Super Auto Pets", "Reads the shop and board each turn and suggests buys, sells and placements.", "🐢"),
    "chess": ("Chess", "Transcribes the board and suggests the best candidate move.", "♟️"),
    "phasmophobia": ("Phasmophobia", "Tracks evidence and suggests which ghost it could be.", "👻"),
    "deadlock": ("Deadlock", "Periodic build and macro advice from your screen.", "⚔️"),
    "forza": ("Forza Motorsport / Horizon", "Periodic driving and tuning tips from your screen.", "🏎️"),
    "assetto_corsa": ("Assetto Corsa", "Live lap coaching from shared-memory telemetry with brake-point arrows. No OBS needed.", "🏁"),
}
VISION_KEYS = {"vision_model", "strategy_model"}


# ---------- config.yaml: read with comments, write single values in place ----------
_LINE = re.compile(r'^(\s*)([\w.-]+):[ \t]*(.*?)[ \t\r]*$')


class _M:
    """One `key: value  # comment` line. group(1) indent, 2 key, 4 value, 5 comment with its spacing, 6 comment text."""

    def __init__(self, ind, key, val, com, text):
        self.g = {1: ind, 2: key, 4: val, 5: com, 6: text}

    def group(self, i):
        return self.g[i]


class LINE:
    @staticmethod
    def match(raw):
        m = _LINE.match(raw)
        if not m:
            return None
        rest = m.group(3)
        if rest.startswith("#"):
            val, com = "", " " + rest
        else:
            c = re.search(r'\s+#', rest) if not rest.startswith(('"', "'")) else re.search(r'(["\'])\s+#', rest)
            if c:
                cut = c.start() + (1 if rest.startswith(('"', "'")) else 0)
                val, com = rest[:cut], rest[cut:]
            else:
                val, com = rest, ""
        text = com.strip()[1:].strip() if com else None
        return _M(m.group(1), m.group(2), val, com, text)


def load_cfg():
    with open(CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


def cfg_hints():
    """Comments next to keys, used as hints in the settings form: {"overlay.width": "..."}."""
    hints, stack = {}, []
    for raw in open(CONFIG, encoding="utf-8").read().splitlines():
        m = LINE.match(raw)
        if not m or raw.lstrip().startswith("#"):
            continue
        ind = len(m.group(1))
        while stack and stack[-1][0] >= ind:
            stack.pop()
        path = ".".join([k for _, k in stack] + [m.group(2)])
        if m.group(6):
            hints[path] = m.group(6).strip()
        if not m.group(4):
            stack.append((ind, m.group(2)))
    return hints


def yaml_scalar(v):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    return json.dumps(str(v))


def set_values(changes):
    """changes: {"overlay.width": 420, ...}. Edits only those lines; everything else (comments too) stays."""
    lines = open(CONFIG, encoding="utf-8").read().split("\n")
    todo = dict(changes)
    stack = []
    for i, raw in enumerate(lines):
        m = LINE.match(raw)
        if not m or raw.lstrip().startswith("#"):
            continue
        ind = len(m.group(1))
        while stack and stack[-1][0] >= ind:
            stack.pop()
        path = ".".join([k for _, k in stack] + [m.group(2)])
        if not m.group(4):
            stack.append((ind, m.group(2)))
            continue
        if path in todo:
            comment = m.group(5) or ""
            lines[i] = f"{m.group(1)}{m.group(2)}: {yaml_scalar(todo.pop(path))}{comment}"
    for path, v in todo.items():  # keys not in the file yet: add them under their section
        *parents, key = path.split(".")
        stack, at = [], None
        for i, raw in enumerate(lines):
            m = LINE.match(raw)
            if not m or raw.lstrip().startswith("#"):
                continue
            ind = len(m.group(1))
            while stack and stack[-1][0] >= ind:
                stack.pop()
            if not m.group(4):
                stack.append((ind, m.group(2)))
                if [k for _, k in stack] == parents:
                    at = (i, ind + 2)
                    break
        if at:
            lines.insert(at[0] + 1, " " * at[1] + f"{key}: {yaml_scalar(v)}")
    text = "\n".join(lines)
    data = yaml.safe_load(text)  # never write a file that doesn't parse back to what was asked
    for path, v in changes.items():
        node = data
        for k in path.split("."):
            node = node[k]
        if node != v:
            raise ValueError(f"Couldn't update {path}")
    tmp = CONFIG + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, CONFIG)


# ---------- Ollama ----------
def ollama_host():
    try:
        return load_cfg()["ollama"]["host"].rstrip("/")
    except Exception:
        return "http://localhost:11434"


def ollama_models():
    try:
        with urllib.request.urlopen(ollama_host() + "/api/tags", timeout=3) as r:
            return sorted(m["name"] for m in json.load(r)["models"]), None
    except Exception as e:
        return [], str(e)


pulls = {}  # model -> status text


def pull(model):
    pulls[model] = "Downloading…"
    try:
        req = urllib.request.Request(ollama_host() + "/api/pull", data=json.dumps({"model": model}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3600) as r:
            for line in r:
                d = json.loads(line)
                if d.get("error"):
                    raise RuntimeError(d["error"])
                if d.get("total"):
                    pulls[model] = f"{d.get('status', '')} {d.get('completed', 0) / d['total']:.0%}"
                else:
                    pulls[model] = d.get("status", "")
        pulls[model] = "done"
    except Exception as e:
        pulls[model] = f"failed: {e}"


# ---------- the running co-pilot ----------
class Session:
    def __init__(self, game, backend):
        self.game, self.backend = game, backend
        self.log = deque(maxlen=1500)
        self.events = {"advice": [], "live": None, "cue": None, "status": None, "thinking": None, "error": None}
        self.started = time.time()
        self.code = None
        args = [PY, "-u", "main.py", "--game", game]
        if backend and game != "assetto_corsa":
            args += ["--backend", backend]
        env = {**os.environ, "GCP_EVENTS": "1", "PYTHONIOENCODING": "utf-8", "COLUMNS": "110", "TERM": "dumb"}
        self.proc = subprocess.Popen(args, cwd=HERE, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, creationflags=NO_WINDOW, env=env)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for raw in self.proc.stdout:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if line.startswith("@@GCP "):
                try:
                    e = json.loads(line[6:])
                except ValueError:
                    continue
                e["t"] = time.time()
                k = e.pop("kind")
                if k == "advice":
                    self.events["advice"] = ([e] + self.events["advice"])[:30]
                    self.events["thinking"] = None
                elif k == "cue":
                    self.events["cue"] = e if e.get("text") or e.get("shape") else None
                elif k == "thinking":
                    self.events["thinking"] = e["t"]
                elif k == "error":
                    self.events["error"] = e
                    self.events["thinking"] = None
                else:
                    self.events[k] = e
            else:
                self.log.append(line)
        self.code = self.proc.wait()
        self.log.append(f"[co-pilot stopped{'' if self.code in (0, 1, None) else f', exit code {self.code}'}]")

    @property
    def running(self):
        return self.code is None

    def stop(self):
        if self.running:
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/pid", str(self.proc.pid), "/T", "/F"], capture_output=True,
                               creationflags=NO_WINDOW)
            else:
                self.proc.kill()


session = None
lock = threading.Lock()
app = Flask(__name__)
app.json.sort_keys = False  # keep config.yaml order


@app.get("/")
def home():
    return PAGE


@app.get("/api/state")
def api_state():
    s = session
    return jsonify(running=bool(s and s.running), session=None if s is None else {
        "game": s.game, "name": GAMES.get(s.game, (s.game,))[0], "backend": s.backend, "started": s.started,
        "running": s.running, "code": s.code, "events": s.events, "log": list(s.log)[-400:]}, pulls=pulls, now=time.time())


@app.get("/api/config")
def api_config():
    cfg = load_cfg()
    models, err = ollama_models()
    try:
        packs = [k for k in json.load(open(os.path.join(HERE, "games", "sap_data", "packs.json"), encoding="utf-8"))
                 if not k.startswith("_")]
    except Exception:
        packs = []
    games = [{"key": k, "name": v[0], "blurb": v[1], "icon": v[2], "cfg": cfg.get("games", {}).get(k)}
             for k, v in GAMES.items() if k in cfg.get("games", {})]
    return jsonify(cfg=cfg, hints=cfg_hints(), games=games, models=models, ollama_error=err, packs=packs)


@app.post("/api/config")
def api_config_save():
    if session and session.running:
        return jsonify(ok=False, message="Stop the co-pilot first; settings are read when it starts.")
    try:
        set_values(request.get_json(force=True).get("changes", {}))
    except Exception as e:
        return jsonify(ok=False, message=str(e))
    return jsonify(ok=True)


@app.post("/api/start")
def api_start():
    global session
    b = request.get_json(force=True)
    game = b.get("game")
    if game not in GAMES:
        return jsonify(ok=False, message="Unknown game"), 400
    with lock:
        if session and session.running:
            return jsonify(ok=False, message=f"{GAMES[session.game][0]} is already running. Stop it first.")
        session = Session(game, b.get("backend"))
    return jsonify(ok=True)


@app.post("/api/stop")
def api_stop():
    if session:
        session.stop()
    return jsonify(ok=True)


@app.post("/api/reset_overlay")
def api_reset_overlay():
    for f in ("overlay.json", "overlay_cue.json"):
        p = os.path.join(HERE, "state", f)
        if os.path.exists(p):
            with open(p, "w") as fh:
                fh.write("{}")  # the overlay falls back to the position in config.yaml
    return jsonify(ok=True, message="Overlay and arrows go back to their default spots next start.")


@app.post("/api/pull")
def api_pull():
    m = (request.get_json(force=True).get("model") or "").strip()
    if m and not str(pulls.get(m, "")).endswith("%"):
        threading.Thread(target=pull, args=(m,), daemon=True).start()
    return jsonify(ok=True)


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>GameCo-Pilot</title><style>
:root{--bg:var(--lx-bg,#16161a);--panel:var(--lx-panel,#1f1f25);--line:var(--lx-line,#2c2c34);--text:var(--lx-text,#ececf1);
--muted:var(--lx-muted,#9a9aa6);--accent:var(--lx-accent,#d97757);--danger:var(--lx-danger,#e5534b)}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 var(--lx-font,system-ui,sans-serif)}
.wrap{max-width:1200px;margin:0 auto;padding:20px}header{display:flex;align-items:center;gap:12px;margin-bottom:14px}
h1{font-size:20px;margin:0}h2{font-size:13px;margin:0 0 10px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted)}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px;margin-bottom:14px}
button{background:var(--line);color:var(--text);border:0;border-radius:8px;padding:7px 12px;cursor:pointer;font:inherit}
button:hover{filter:brightness(1.2)}button.primary{background:var(--accent);color:#fff}button.danger{background:var(--danger);color:#fff}
button:disabled{opacity:.45;cursor:default}input,select{background:var(--bg);color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 8px;font:inherit}
.games{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:10px}
.game{background:var(--bg);border:2px solid var(--line);border-radius:12px;padding:12px;cursor:pointer}.game.sel{border-color:var(--accent)}
.game .ic{font-size:26px}.game b{display:block;margin:4px 0 2px}.game p{margin:0;color:var(--muted);font-size:12.5px}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:8px 0}.muted{color:var(--muted)}.pill{padding:2px 9px;border-radius:99px;font-size:12px;background:var(--line)}
.pill.on{background:#1f3d2a;color:#7ee2a0}.pill.warn{background:#3d331f;color:#f0cf7a}.err{color:var(--danger)}
.grid2{display:grid;grid-template-columns:1.2fr 1fr;gap:14px}
.advice{background:var(--bg);border-radius:10px;padding:12px;margin-bottom:8px}.advice h3{margin:0 0 6px;font-size:15px}
.advice ul{margin:0;padding-left:18px}.advice .fc{color:var(--muted);margin-top:6px;font-size:13px}.advice.old{opacity:.6}
.live{font-size:22px;font-weight:700}.cue{display:flex;align-items:center;gap:12px;background:var(--bg);border-radius:10px;padding:10px;margin:8px 0}
.cue .arrow{font-size:38px;line-height:1}pre{background:var(--bg);border-radius:10px;padding:12px;height:330px;overflow:auto;white-space:pre-wrap;margin:0;font:12px/1.4 ui-monospace,Consolas,monospace}
details{margin-top:6px}summary{cursor:pointer;color:var(--muted);padding:6px 0}
.form{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:10px 16px;margin:8px 0 14px}
.f label{display:block;color:var(--muted);font-size:12.5px;margin-bottom:3px}.f input,.f select{width:100%}.f .h{font-size:11.5px;color:var(--muted);margin-top:2px}
.f input[type=checkbox]{width:auto}.f input[type=color]{height:34px;padding:3px}h4{margin:12px 0 4px;font-size:13px}
</style></head><body><div class="wrap">
<header><h1>🎮 GameCo-Pilot</h1><span id="runPill" class="pill">idle</span><span id="ollama" class="muted"></span><span style="flex:1"></span>
<button onclick="loadCfg()">Refresh</button></header>

<div class="card"><h2>Choose a game</h2><div class="games" id="games"></div>
<div class="row" style="margin-top:12px"><span id="opts"></span><span style="flex:1"></span>
<span id="missing" class="muted"></span><button class="primary" id="startBtn" onclick="start()">Start co-pilot</button>
<button class="danger" id="stopBtn" onclick="stop()" style="display:none">Stop</button></div>
<div class="muted" style="font-size:12.5px">The overlay pops up over your game (Windowed or Borderless only). Drag it to move it; right-click locks it click-through, F10 unlocks.</div></div>

<div class="grid2"><div class="card"><h2 id="feedTitle">Advice</h2><div id="liveBox"></div><div id="feed"><div class="muted">Start a game to see advice here.</div></div></div>
<div class="card"><h2>Log</h2><pre id="log"></pre></div></div>

<div class="card"><h2>Settings</h2><div class="muted" style="font-size:12.5px">Saved to config.yaml. Changes apply the next time you start the co-pilot.</div>
<div id="settings"></div><div class="row"><button class="primary" onclick="saveCfg()">Save settings</button>
<button onclick="resetOverlay()">Reset overlay position</button><span id="saveMsg" class="muted"></span></div></div>
</div><script>
let C=null,S={},sel=localStorage.getItem('gcp_game')||null,orig={};
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
async function post(u,b){return (await fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b||{})})).json()}
const label=k=>k.replace(/_/g,' ').replace(/\bsec\b/,'(s)').replace(/\bhz\b/,'(Hz)').replace(/\bm$/,'(m)').replace(/\bs$/,'(s)').replace(/^./,c=>c.toUpperCase());
async function loadCfg(){C=await (await fetch('/api/config')).json();if(!sel||!C.games.find(g=>g.key==sel))sel=(C.games.find(g=>g.cfg&&g.cfg.enabled!==false)||C.games[0]).key;
 $('ollama').textContent=C.ollama_error?'Ollama not reachable':`Ollama: ${C.models.length} model(s)`;$('ollama').className=C.ollama_error?'err':'muted';renderGames();renderSettings()}
function renderGames(){$('games').innerHTML=C.games.filter(g=>g.cfg&&g.cfg.enabled!==false).map(g=>`<div class="game ${g.key==sel?'sel':''}" onclick="pick('${g.key}')">
 <div class="ic">${g.icon}</div><b>${esc(g.name)}</b><p>${esc(g.blurb)}</p></div>`).join('');
 const g=C.games.find(x=>x.key==sel),c=g.cfg||{};let o='';
 if(sel!='assetto_corsa')o+=`<label class="muted">Capture</label> <select id="backend" onchange="localStorage.setItem('gcp_backend',this.value)"><option value="obs">OBS</option><option value="wgc">Windows capture</option></select> `;
 if(sel=='super_auto_pets'&&C.packs.length)o+=`<label class="muted">Pack</label> <select id="pack">${C.packs.map(p=>`<option ${p==c.pack?'selected':''}>${p}</option>`).join('')}</select>`;
 $('opts').innerHTML=o;if($('backend'))$('backend').value=localStorage.getItem('gcp_backend')||C.cfg.capture.backend;
 const need=[c.vision_model,c.strategy_model].filter((m,i,a)=>m&&a.indexOf(m)==i&&!C.models.includes(m)&&!C.models.includes(m+':latest'));
 $('missing').innerHTML=C.ollama_error?'':need.map(m=>{const p=S.pulls&&S.pulls[m];return `<span>Model <b>${esc(m)}</b> isn't downloaded `+(p&&p!='done'&&!p.startsWith('failed')?`(${esc(p)})`:`<button onclick="pullModel('${esc(m)}')">Download</button>`)+(p&&p.startsWith('failed')?` <span class="err">${esc(p)}</span>`:'')+'</span>'}).join(' ')}
function pick(k){sel=k;localStorage.setItem('gcp_game',k);renderGames()}
async function pullModel(m){await post('/api/pull',{model:m});tick()}
async function start(){if($('backend'))localStorage.setItem('gcp_backend',$('backend').value);
 const g=C.games.find(x=>x.key==sel);if($('pack')&&$('pack').value!=g.cfg.pack){const r=await post('/api/config',{changes:{[`games.${sel}.pack`]:$('pack').value}});if(!r.ok)return alert(r.message);g.cfg.pack=$('pack').value}
 const r=await post('/api/start',{game:sel,backend:$('backend')?$('backend').value:null});if(!r.ok)alert(r.message);tick()}
async function stop(){await post('/api/stop');tick()}
function field(path,v,hint){const id='f_'+path.replace(/\./g,'__'),key=path.split('.').pop();orig[path]=v;let inp;
 if(typeof v=='boolean')inp=`<input type="checkbox" id="${id}" ${v?'checked':''}>`;
 else if(typeof v=='number')inp=`<input type="number" step="any" id="${id}" value="${v}">`;
 else if(key=='position')inp=`<select id="${id}">${['top-left','top-right','bottom-left','bottom-right'].map(p=>`<option ${p==v?'selected':''}>${p}</option>`).join('')}</select>`;
 else if(key=='trigger_mode')inp=`<select id="${id}">${['on_visual_change','interval'].map(p=>`<option ${p==v?'selected':''}>${p}</option>`).join('')}</select>`;
 else if(key=='backend')inp=`<select id="${id}"><option value="obs" ${v=='obs'?'selected':''}>obs</option><option value="wgc" ${v=='wgc'?'selected':''}>wgc</option></select>`;
 else if(key.endsWith('_color'))inp=`<input type="color" id="${id}" value="${esc(v)}">`;
 else inp=`<input id="${id}" value="${esc(v??'')}" ${key.endsWith('_model')?'list="models"':''} ${key.includes('password')?'type="password"':''} placeholder="${v===null?'(none)':''}">`;
 return `<div class="f"><label>${esc(label(key))}</label>${inp}${hint?`<div class="h">${esc(hint)}</div>`:''}</div>`}
function section(prefix,obj){return Object.entries(obj).filter(([k,v])=>v===null||typeof v!='object').map(([k,v])=>field(prefix+'.'+k,v,C.hints[prefix+'.'+k])).join('')}
function renderSettings(){orig={};const c=C.cfg;let h=`<datalist id="models">${C.models.map(m=>`<option value="${esc(m)}">`).join('')}</datalist>`;
 h+=`<h4>Overlay</h4><div class="form">${section('overlay',c.overlay)}</div><h4>Screen capture</h4><div class="form">${section('capture',c.capture)}${section('ollama',c.ollama)}</div>`;
 for(const g of C.games)h+=`<details><summary>${g.icon} ${esc(g.name)}</summary><div class="form">${section('games.'+g.key,g.cfg)}</div></details>`;$('settings').innerHTML=h}
async function saveCfg(){const ch={};for(const[p,v]of Object.entries(orig)){const el=$('f_'+p.replace(/\./g,'__'));if(!el)continue;let n;
 if(el.type=='checkbox')n=el.checked;else if(typeof v=='number'){n=parseFloat(el.value);if(isNaN(n))continue}else n=el.value===''&&v===null?null:el.value;
 if(n!==v)ch[p]=n}
 if(!Object.keys(ch).length){$('saveMsg').textContent='Nothing changed.';return}
 const r=await post('/api/config',{changes:ch});$('saveMsg').textContent=r.ok?`Saved ${Object.keys(ch).length} change(s).`:r.message;$('saveMsg').className=r.ok?'muted':'err';if(r.ok)loadCfg()}
async function resetOverlay(){const r=await post('/api/reset_overlay');$('saveMsg').textContent=r.message}
const ARROWS={up:'⬆',up2:'⏫',down:'⬇',warn:'⚠',text:''};
function ago(t){const s=Math.round(S.now-t);return s<60?s+'s ago':Math.round(s/60)+'m ago'}
function render(){const s=S.session,run=S.running;$('runPill').textContent=run?`running: ${s.name}`:'idle';$('runPill').className='pill '+(run?'on':'');
 $('startBtn').style.display=run?'none':'';$('stopBtn').style.display=run?'':'none';if(!s)return;const e=s.events;
 let lb='';if(e.live&&run)lb+=`<div class="live" style="color:${esc(e.live.color)}">${esc(e.live.text)}</div>`;
 if(e.cue&&run)lb+=`<div class="cue"><span class="arrow" style="color:${esc(e.cue.color)}">${ARROWS[e.cue.shape]||''}</span><div><b style="color:${esc(e.cue.color)}">${esc(e.cue.text)}</b><div class="muted">${esc(e.cue.sub)}</div></div></div>`;
 if(e.status&&run)lb+=`<div class="muted">${esc(e.status.text)}</div>`;
 if(e.thinking&&run)lb+=`<div class="muted">🧠 Screen changed, analyzing…</div>`;if(e.error&&run&&S.now-e.error.t<30)lb+=`<div class="err">${esc(e.error.text)}</div>`;$('liveBox').innerHTML=lb;
 $('feedTitle').textContent='Advice · '+s.name;
 $('feed').innerHTML=e.advice.length?e.advice.map((a,i)=>`<div class="advice ${i?'old':''}"><h3>${esc(a.title)} <span class="muted" style="font-size:12px;font-weight:400">${ago(a.t)}</span></h3>
  <ul>${a.lines.map(l=>`<li>${esc(l)}</li>`).join('')}</ul>${a.forecast?`<div class="fc">Next: ${esc(a.forecast)}</div>`:''}</div>`).join(''):`<div class="muted">${run?'Waiting for the first read of your game…':'No advice yet.'}</div>`;
 const o=$('log'),atEnd=o.scrollTop+o.clientHeight>=o.scrollHeight-20,t=s.log.join('\n');if(o.textContent!==t){o.textContent=t;if(atEnd)o.scrollTop=o.scrollHeight}}
let lastPulls='';
async function tick(){try{S=await (await fetch('/api/state')).json();render();const p=JSON.stringify(S.pulls);if(C&&p!==lastPulls){lastPulls=p;
 if(Object.values(S.pulls).includes('done'))loadCfg();else renderGames()}}catch(e){}}
loadCfg().then(tick);setInterval(tick,600);
</script></body></html>"""


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=PORT, threaded=True)
