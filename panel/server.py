import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from studio import Studio
from texture import EARTH_PNG
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, unquote

SAFE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
FRAME = re.compile(r"^(0|[1-9][0-9]{0,18})$")
TIMEOUT = 30


def make_handler(root, cli, port):
    root = os.path.realpath(root)
    cli = os.path.realpath(cli)
    studio = Studio(root, cli)

    def err(code, msg):
        return (code, {"error": msg})

    def run(cmd):
        try:
            p = subprocess.run(cmd, capture_output=True, timeout=TIMEOUT, shell=False)
        except subprocess.TimeoutExpired:
            return err(504, "upstream timeout")
        except OSError:
            return err(502, "upstream failed")
        if p.returncode != 0:
            return err(502, "upstream error")
        return (200, p.stdout)

    def resolve_run(rid):
        if not SAFE.match(rid):
            return None
        d = os.path.join(root, rid)
        rd = os.path.realpath(d)
        if os.path.dirname(rd) != root or os.path.basename(rd) != rid:
            return None
        if os.path.islink(d) or not os.path.isdir(rd):
            return None
        if not os.path.isfile(os.path.join(rd, "manifest.json")):
            return None
        return rd

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _host_ok(self):
            h = self.headers.get("Host", "")
            m = re.match(r"^(localhost|127\.0\.0\.1|\[::1\]):(\d+)$", h)
            if not m:
                return False
            return int(m.group(2)) == port

        def _err(self, code, msg):
            self._send(code, {"error": msg}, "application/json")

        def do_GET(self):
            if not self._host_ok():
                self._err(400, "bad host")
                return
            try:
                u = urlparse(self.path)
                parts = [unquote(p) for p in u.path.split("/") if p != ""]
                if parts == ["assets", "earth-blue-marble.png"]:
                    return self._send(200, EARTH_PNG, "image/png")
                if studio.get(self, parts):
                    return
                if u.path == "/" or u.path == "":
                    idx = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
                    if os.path.isfile(idx):
                        with open(idx, "rb") as f:
                            self._send(200, f.read(), "text/html; charset=utf-8")
                    else:
                        self._err(404, "not found")
                    return
                if not parts or parts[0] != "api":
                    self._err(404, "not found")
                    return
                if parts == ["api", "runs"]:
                    names = []
                    try:
                        for n in sorted(os.listdir(root)):
                            if not SAFE.match(n):
                                continue
                            p = os.path.join(root, n)
                            if os.path.islink(p) or not os.path.isdir(p):
                                continue
                            if os.path.isfile(os.path.join(p, "manifest.json")):
                                names.append(n)
                    except OSError:
                        self._err(500, "read failed")
                        return
                    self._send(200, names, "application/json")
                    return
                if len(parts) == 4 and parts[1] == "runs" and parts[3] == "manifest":
                    rd = resolve_run(parts[2])
                    if not rd:
                        self._err(404, "not found")
                        return
                    code, body = run([cli, "inspect", rd, "--json"])
                    if code != 200:
                        self._err(code, body["error"])
                    else:
                        self._send(200, body, "application/json")
                    return
                if len(parts) == 5 and parts[1] == "runs" and parts[3] == "frames":
                    rd = resolve_run(parts[2])
                    if not rd or not FRAME.match(parts[4]):
                        self._err(404, "not found")
                        return
                    args = [cli, "replay", rd, "--frame", parts[4]]
                    if u.query == "":
                        pass
                    elif u.query == "attributes=1":
                        args.append("--attributes")
                    else:
                        self._err(400, "bad request")
                        return
                    code, body = run(args)
                    if code != 200:
                        self._err(code, body["error"])
                    else:
                        self._send(200, body, "text/csv")
                    return
                self._err(404, "not found")
            except Exception:
                self._err(500, "internal error")

        def do_POST(self):
            self.close_connection = True
            if not self._host_ok():
                self._err(400, "bad host")
                return
            self.connection.settimeout(10)
            try:
                u = urlparse(self.path)
                parts = [unquote(p) for p in u.path.split("/") if p]
                if not studio.post(self, parts):
                    self._err(404, "not found")
            except Exception:
                self._err(500, "internal error")

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive-root", required=True)
    ap.add_argument("--planetary", required=True)
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    root = os.path.realpath(a.archive_root)
    cli = os.path.realpath(a.planetary)
    if not os.path.isdir(root) or not os.path.isfile(cli) or not os.access(cli, os.X_OK):
        sys.exit("invalid archive-root or planetary CLI")
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(root, cli, a.port))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
