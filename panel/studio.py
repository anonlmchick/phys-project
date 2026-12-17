import json
import os
import re
import threading
import time
import uuid
import subprocess
import sys
import math
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
RENDER_SCRIPT = ROOT_DIR / "render_archive.py"
MODULE_DIR = ROOT_DIR

PRESETS = {
    "theia": {
        "id": "theia",
        "label": "Theia",
        "mass": 5.9722e23,
        "radius": 3390000.0,
        "rocky": True,
        "default_spin": 0.0,
    },
    "mercury": {
        "id": "mercury",
        "label": "Mercury",
        "mass": 3.301e23,
        "radius": 2439700.0,
        "rocky": True,
        "default_spin": 0.0,
    },
    "venus": {
        "id": "venus",
        "label": "Venus",
        "mass": 4.8673e24,
        "radius": 6051800.0,
        "rocky": True,
        "default_spin": 0.0,
    },
    "earth": {
        "id": "earth",
        "label": "Earth",
        "mass": 5.9722e24,
        "radius": 6371000.0,
        "rocky": True,
        "default_spin": 0.0,
    },
    "moon": {
        "id": "moon",
        "label": "Moon",
        "mass": 7.346e22,
        "radius": 1737400.0,
        "rocky": True,
        "default_spin": 0.0,
    },
    "mars": {
        "id": "mars",
        "label": "Mars",
        "mass": 6.4169e23,
        "radius": 3389500.0,
        "rocky": True,
        "default_spin": 0.0,
    },
    "jupiter": {
        "id": "jupiter",
        "label": "Jupiter",
        "mass": 1.89813e27,
        "radius": 69911000.0,
        "rocky": False,
        "default_spin": 0.0,
        "disabled_reason": "No H/He equation of state available",
    },
    "saturn": {
        "id": "saturn",
        "label": "Saturn",
        "mass": 5.6832e26,
        "radius": 58232000.0,
        "rocky": False,
        "default_spin": 0.0,
        "disabled_reason": "No H/He equation of state available",
    },
    "uranus": {
        "id": "uranus",
        "label": "Uranus",
        "mass": 8.6811e25,
        "radius": 25362000.0,
        "rocky": False,
        "default_spin": 0.0,
        "disabled_reason": "No H/He equation of state available",
    },
    "neptune": {
        "id": "neptune",
        "label": "Neptune",
        "mass": 1.02409e26,
        "radius": 24622000.0,
        "rocky": False,
        "default_spin": 0.0,
        "disabled_reason": "No H/He equation of state available",
    },
}
EARTH_MASS = 5.9722e24
EARTH_RADIUS = 6371000.0
STYLES = ("scientific", "surface")
MEDIA_RE = re.compile(r"^[A-Za-z0-9_.-]+\.mp4$")
JOB_ID_RE = re.compile(r"^[a-f0-9]{32}$")


class Studio:
    def __init__(self, root, cli):
        self.root = Path(root).resolve()
        self.cli = str(Path(cli).resolve())
        self.sibling = str(Path(self.cli).with_name("planetary_impact_run"))
        self.submit_lock = threading.Lock()
        self.worker_lock = threading.Lock()
        self.jobs = {}
        self.jobs_order = []

    def enqueue(self, payload):
        with self.submit_lock:
            for jid, job in self.jobs.items():
                if job.get("status") in ("queued", "calculating", "rendering"):
                    raise RuntimeError("another job is active")
            jid = uuid.uuid4().hex
            self.jobs[jid] = {
                "id": jid,
                "status": "queued",
                "created": time.time(),
                "payload": payload,
                "log": "",
                "error": "",
                "result": None,
            }
            self.jobs_order.append(jid)
            if len(self.jobs_order) > 200:
                old = self.jobs_order.pop(0)
                self.jobs.pop(old, None)
            threading.Thread(target=self._run_job, args=(jid, payload), daemon=True).start()
            return jid

    def _run_job(self, jid, payload):
        with self.worker_lock:
            job = self.jobs[jid]
            try:
                action = payload.get("action")
                if action == "render":
                    self._do_render(jid, payload)
                elif action == "impact":
                    self._do_impact(jid, payload)
                else:
                    raise ValueError("unknown action")
                job["status"] = "done"
            except Exception as e:
                job["status"] = "error"
                job["error"] = str(e)
                if job.get("log"):
                    job["error"] += "\n" + job["log"][-2000:]

    def _do_render(self, jid, payload):
        job = self.jobs[jid]
        run_id = payload["run_id"]
        style = payload["style"]
        planet = payload["planet"]
        run_dir = self.root / run_id
        if run_dir.is_symlink() or not (run_dir / "manifest.json").is_file():
            raise ValueError("run_id not found")
        out = self.root.parent / "renders" / f"{run_id}.{style}.{planet}.{uuid.uuid4().hex}.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        job["status"] = "rendering"
        cmd = [
            sys.executable,
            str(RENDER_SCRIPT),
            "--planetary",
            self.cli,
            "--run",
            str(run_dir),
            "--output",
            str(out),
            "--style",
            style,
            "--planet",
            planet,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=7200, shell=False)
        job["log"] = (r.stdout or "") + (r.stderr or "")
        if r.returncode != 0 or not out.is_file() or not out.stat().st_size:
            raise RuntimeError("render failed")
        meta = {"run_id": run_id, "style": style, "planet": planet}
        self._write_meta(out, meta)
        job.update(filename=out.name, run_id=run_id)

    def _do_impact(self, jid, payload):
        job = self.jobs[jid]
        style = payload["style"]
        planet = payload["planet"]
        if not PRESETS.get(planet, {}).get("rocky", False):
            raise ValueError("planet not usable for impact (no H/He EOS)")
        earth_mass = float(payload["earth_mass"])
        mass = float(payload["mass"])
        radius = float(payload["radius"])
        separation = float(payload["separation"])
        angle = float(payload["angle"])
        v_inf = float(payload["v_inf"])
        earth_spin = float(payload["earth_spin"])
        spin = float(payload["spin"])
        max_dt = float(payload["max_dt"])
        count = int(payload["count"])
        steps = int(payload["steps"])
        if count % 2 or count < 32 or count > 20000:
            raise ValueError("count must be even in 32..20000")
        if steps < 1 or steps > 1000:
            raise ValueError("steps must be 1..1000")
        if not (earth_mass > 0 and mass > 0 and radius > 0):
            raise ValueError("masses and radius must be positive")
        job["status"] = "calculating"
        impact = [earth_mass, mass, radius, separation, angle, v_inf, earth_spin, spin, max_dt]
        cmd = [
            self.sibling,
            str(count),
            str(steps),
            str(self.root),
            "--stagger-shells",
            "--vacuum-acoustic-floor",
            "--impact=" + ",".join(format(x, ".17g") for x in impact),
        ]
        if not os.access(cmd[0], os.X_OK):
            raise RuntimeError("impact runner not executable")
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=7200, shell=False)
        job["log"] = (r.stdout or "") + (r.stderr or "")
        if r.returncode != 0:
            raise RuntimeError("engine failed")
        m = re.search(r"run_directory=([^\s]+)", r.stdout or "") or re.search(
            r"reused_run=([^\s]+)", r.stdout or ""
        )
        if not m:
            raise RuntimeError("could not parse run id from engine output")
        run_id = Path(m.group(1)).name
        job["status"] = "rendering"
        out = self.root.parent / "renders" / f"{run_id}.{style}.{planet}.{uuid.uuid4().hex}.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(RENDER_SCRIPT),
            "--planetary",
            self.cli,
            "--run",
            str(self.root / run_id),
            "--output",
            str(out),
            "--style",
            style,
            "--planet",
            planet,
        ]
        r2 = subprocess.run(cmd, capture_output=True, text=True, timeout=7200, shell=False)
        job["log"] += "\n" + (r2.stdout or "") + (r2.stderr or "")
        if r2.returncode != 0 or not out.is_file() or not out.stat().st_size:
            raise RuntimeError("render failed")
        meta = {"run_id": run_id, "style": style, "planet": planet}
        self._write_meta(out, meta)
        job.update(filename=out.name, run_id=run_id)

    def _write_meta(self, path, meta):
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w") as f:
            json.dump(meta, f)
        os.replace(tmp, path.with_suffix(".json"))

    def get(self, handler, parts):
        path = handler.path.split("?", 1)[0]
        routes = {
            "/accretion": MODULE_DIR / "accretion.html",
            "/tidal": MODULE_DIR / "tidal.html",
        }
        if path in routes:
            target = routes[path]
            if not target.is_file():
                handler._err(404, "not found")
                return True
            handler._send(200, target.read_bytes(), "text/html; charset=utf-8")
            return True
        if not parts:
            return False
        if parts[0] == "studio" and len(parts) == 1:
            p = MODULE_DIR / "studio.html"
            if not p.is_file():
                handler._err(404, "studio.html missing")
                return True
            handler._send(200, p.read_bytes(), "text/html; charset=utf-8")
            return True
        if parts[0] == "api" and len(parts) >= 3 and parts[1] == "studio":
            if parts[2] == "catalog":
                return self._catalog(handler)
            if parts[2] == "jobs" and len(parts) == 4:
                jid = parts[3]
                if not JOB_ID_RE.match(jid) or jid not in self.jobs:
                    handler._err(404, "job not found")
                    return True
                j = dict(self.jobs[jid])
                j.pop("payload", None)
                handler._send(200, json.dumps(j).encode(), "application/json")
                return True
            if parts[2] == "media" and len(parts) == 4:
                return self._media(handler, parts[3])
        return False

    def _catalog(self, handler):
        renders = []
        rdir = self.root.parent / "renders"
        if rdir.is_dir():
            for p in sorted(rdir.iterdir()):
                if not MEDIA_RE.match(p.name) or p.is_symlink() or not p.is_file():
                    continue
                parts = p.stem.split(".")
                meta = {
                    "run_id": parts[0],
                    "style": parts[1] if len(parts) > 1 else "unknown",
                    "planet": parts[2] if len(parts) > 2 else "theia",
                }
                mj = p.with_suffix(".json")
                if mj.is_file() and not mj.is_symlink():
                    try:
                        meta = json.loads(mj.read_text())
                    except Exception:
                        pass
                renders.append({**meta, "filename": p.name})
        body = json.dumps({"presets": list(PRESETS.values()), "renders": renders}).encode()
        handler._send(200, body, "application/json")

    def _media(self, handler, fname):
        if not MEDIA_RE.match(fname) or fname.startswith("."):
            handler._err(400, "bad filename")
            return True
        p = self.root.parent / "renders" / fname
        if p.parent.is_symlink():
            handler._err(403, "forbidden")
            return True
        if p.is_symlink() or not p.is_file():
            handler._err(404, "not found")
            return True
        ctype = "video/mp4"
        size = p.stat().st_size
        rng = handler.headers.get("Range")
        if rng and rng.startswith("bytes="):
            try:
                a, b = rng[6:].split("-", 1)
                start = int(a) if a else 0
                end = int(b) if b else size - 1
                end = min(end, size - 1)
                if start > end or start >= size:
                    raise ValueError
            except Exception:
                handler._err(416, "range not satisfiable")
                return True
            with open(p, "rb") as f:
                f.seek(start)
                data = f.read(end - start + 1)
            handler.send_response(206)
            handler.send_header("Content-Type", ctype)
            handler.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            handler.send_header("Accept-Ranges", "bytes")
            handler.send_header("Content-Length", str(len(data)))
            handler.end_headers()
            handler.wfile.write(data)
            return True
        with open(p, "rb") as f:
            data = f.read()
        handler._send(200, data, ctype)
        return True

    def post(self, handler, parts):
        if len(parts) != 3 or parts[0] != "api" or parts[1] != "studio" or parts[2] != "jobs":
            return False
        origin = handler.headers.get("Origin", "")
        host = handler.headers.get("Host", "")
        if origin != "http://" + host:
            handler._err(403, "origin mismatch")
            return True
        ctype = handler.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if ctype != "application/json":
            handler._err(415, "expected application/json")
            return True
        try:
            length = int(handler.headers.get("Content-Length", "0"))
        except ValueError:
            handler._err(400, "bad content length")
            return True
        if length <= 0 or length > 8192:
            handler._err(413, "payload too large")
            return True
        raw = handler.rfile.read(length)
        try:
            payload = json.loads(raw)
        except Exception:
            handler._err(400, "invalid json")
            return True
        err = self._validate(payload)
        if err:
            handler._err(400, err)
            return True
        try:
            jid = self.enqueue(payload)
        except RuntimeError as exc:
            handler._err(409, str(exc))
            return True
        handler._send(202, {"id": jid, "status": "queued"}, "application/json")
        return True

    def _validate(self, p):
        if not isinstance(p, dict):
            return "payload must be object"
        a = p.get("action")
        if a == "render":
            if not isinstance(p.get("run_id"), str) or not re.fullmatch(
                r"[A-Za-z0-9_-]{1,64}", p["run_id"]
            ):
                return "bad run_id"
            if p.get("style") not in STYLES:
                return "bad style"
            if p.get("planet") not in PRESETS:
                return "bad planet"
            return None
        if a == "impact":
            if p.get("style") not in STYLES:
                return "bad style"
            pl = p.get("planet")
            if pl not in PRESETS:
                return "bad planet"
            if not PRESETS[pl]["rocky"]:
                return "planet physics disabled"
            for f in (
                "earth_mass",
                "mass",
                "radius",
                "separation",
                "angle",
                "v_inf",
                "earth_spin",
                "spin",
                "max_dt",
            ):
                if not isinstance(p.get(f), (int, float)):
                    return f"missing {f}"
                if p[f] != p[f] or abs(p[f]) > 1e30:
                    return f"invalid {f}"
            try:
                c = int(p.get("count", 0))
                s = int(p.get("steps", 0))
            except Exception:
                return "invalid count/steps"
            if c % 2 or c < 32 or c > 20000:
                return "count must be even 32..20000"
            if s < 1 or s > 1000:
                return "steps 1..1000"
            p["count"] = c
            p["steps"] = s
            return None
        return "unknown action"
