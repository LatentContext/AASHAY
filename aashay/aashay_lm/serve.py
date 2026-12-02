"""Starts the AASHAY board from an installed package (or from a repository checkout) with one command.

   aashay start  [--port 8000] [--host 127.0.0.1] [--home DIR] [--redis-url URL | --redis-server PATH] [--redis-port 6380]
                 [--foreground] [--open] [--wait SECONDS]
   aashay status [--home DIR]
   aashay stop   [--home DIR]

Everything the board writes (the private Redis files, the speech cache, personal voices, the log, the process record) lives in one folder:
--home, else the environment variable AASHAY_HOME, else ~/.aashay. Redis comes from --redis-url / AAC_REDIS_URL, or a `redis-server`
program found on the PATH is started privately (localhost only, own password, own port).
This module uses the standard library only; the board itself needs the extra:  pip install "aashay_aac[app]"."""
import argparse
import importlib.util
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_PORT = 8000
DEFAULT_REDIS_PORT = 6380
# import name -> pip name, for the libraries the board loads while it starts
NEEDED = {"fastapi": "fastapi", "uvicorn": "uvicorn", "redis": "redis", "pydantic": "pydantic", "numpy": "numpy", "scipy": "scipy",
          "soundfile": "soundfile", "torch": "torch", "transformers": "transformers"}
LLM_REPO = "Qwen/Qwen2.5-0.5B-Instruct"        # the sentence model the board loads at start (downloaded once when it is not on disk)
NO_REDIS = """Redis is needed for accounts and personal lists, and none was found. Pick one:
  1. install it and run `aashay start` again   (Debian / Ubuntu: sudo apt install redis-server;  macOS: brew install redis)
  2. use a server that already runs             aashay start --redis-url redis://HOST:6379/0     (or set AAC_REDIS_URL)
  3. start one with Docker                      docker run -d -p 6380:6379 redis:7
                                                aashay start --redis-url redis://127.0.0.1:6380/0"""


# ---------------------------------------------------------------------------------------------------------------- where things are
def home_dir(arg=None):
    """The one folder for all state; created (mode 0700) when it does not exist."""
    path = Path(arg or os.environ.get("AASHAY_HOME") or Path.home() / ".aashay").expanduser().resolve()
    existed = path.exists()
    path.mkdir(parents=True, exist_ok=True)
    if not existed:
        try:
            path.chmod(0o700)
        except OSError:
            pass
    return path


def app_root():
    """The folder that holds indic-generative-aac/ (the installed `aashay_app` package, AASHAY_APP_DIR, or the repository checkout)."""
    candidates = []
    if os.environ.get("AASHAY_APP_DIR"):
        candidates.append(Path(os.environ["AASHAY_APP_DIR"]))
    spec = importlib.util.find_spec("aashay_app")
    if spec and spec.submodule_search_locations:
        candidates += [Path(p) for p in spec.submodule_search_locations]
    candidates += list(Path(__file__).resolve().parents)[1:4]      # <repository>/aashay/aashay_lm/serve.py
    for c in candidates:
        if (c / "indic-generative-aac" / "backend" / "app.py").is_file():
            return c
    return None


def missing_modules():
    """pip names of the libraries the board needs that are not installed."""
    out = [pip for mod, pip in NEEDED.items() if importlib.util.find_spec(mod) is None]
    if importlib.util.find_spec("python_multipart") is None and importlib.util.find_spec("multipart") is None:
        out.append("python-multipart")
    return out


def sentence_model_on_disk(root):
    """True when the sentence model is already available, so that the first start does not download it."""
    if (root / "indic-generative-aac" / "models" / "Qwen2.5-0.5B-Instruct").is_dir():
        return True
    hub = os.environ.get("HF_HUB_CACHE") or (Path(os.environ["HF_HOME"]) / "hub" if os.environ.get("HF_HOME") else Path.home() / ".cache" / "huggingface" / "hub")
    return (Path(hub) / ("models--" + LLM_REPO.replace("/", "--"))).is_dir()


# ---------------------------------------------------------------------------------------------------------------- small helpers
def _write_private(path, text):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _port_open(host, port, timeout=0.5):
    try:
        with socket.create_connection((host, port), timeout):
            return True
    except OSError:
        return False


def _probe_host(host):
    return "127.0.0.1" if host in ("", "0.0.0.0", "::") else host


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _is_board(pid):
    """Guards against a reused process id: on Linux the command line must be the board's own."""
    try:
        return b"uvicorn" in Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return _alive(pid)


def _read_state(home):
    try:
        return json.loads((home / "server.json").read_text())
    except (OSError, ValueError):
        return None


def _health(host, port, timeout=2):
    try:
        with urllib.request.urlopen(f"http://{_probe_host(host)}:{port}/api/health", timeout=timeout) as r:
            return json.loads(r.read().decode())
    except (OSError, ValueError, urllib.error.URLError):
        return None


# ---------------------------------------------------------------------------------------------------------------- Redis (stdlib only)
def _resp(*parts):
    out = [f"*{len(parts)}\r\n".encode()]
    for p in parts:
        b = p.encode() if isinstance(p, str) else p
        out.append(b"$" + str(len(b)).encode() + b"\r\n" + b + b"\r\n")
    return b"".join(out)


def redis_ping(host, port, password=None, timeout=1.0):
    try:
        with socket.create_connection((host, port), timeout) as s:
            s.settimeout(timeout)
            if password:
                s.sendall(_resp("AUTH", password))
                if not s.recv(64).startswith(b"+OK"):
                    return False
            s.sendall(_resp("PING"))
            return s.recv(64).startswith(b"+PONG")
    except OSError:
        return False


def redis_shutdown(host, port, password):
    """Saves the data and stops the Redis that `aashay start` launched."""
    try:
        with socket.create_connection((host, port), 2) as s:
            s.settimeout(5)
            s.sendall(_resp("AUTH", password))
            s.recv(64)
            s.sendall(_resp("SHUTDOWN", "SAVE"))
            try:
                s.recv(64)
            except OSError:
                pass
    except OSError:
        pass


def redis_conf(folder, port, password):
    return (f"bind 127.0.0.1\nport {port}\nprotected-mode yes\nrequirepass {password}\ndir \"{folder / 'data'}\"\n"
            f"appendonly yes\nappendfsync everysec\nsave 60 1\ndaemonize yes\nlogfile \"{folder / 'redis.log'}\"\npidfile \"{folder / 'redis.pid'}\"\n")


def ensure_redis(home, redis_url=None, redis_server=None, redis_port=DEFAULT_REDIS_PORT):
    """Returns (url, kind) with kind 'external' (a server the user runs) or 'own' (private to this folder)."""
    url = redis_url or os.environ.get("AAC_REDIS_URL")
    if url:
        return url, "external"
    binary = redis_server or os.environ.get("AASHAY_REDIS_SERVER") or shutil.which("redis-server")
    if not binary:
        raise SystemExit(NO_REDIS)
    folder = home / "redis"
    (folder / "data").mkdir(parents=True, exist_ok=True)
    conn = folder / "connection.json"
    try:
        info = json.loads(conn.read_text())
        password, port = info["password"], int(info["port"])
    except (OSError, ValueError, KeyError):
        password, port = secrets.token_hex(24), int(redis_port)
        _write_private(conn, json.dumps({"password": password, "port": port}))
    url = f"redis://:{password}@127.0.0.1:{port}/0"
    if redis_ping("127.0.0.1", port, password):
        return url, "own"                                           # already running from an earlier start
    if _port_open("127.0.0.1", port):
        raise SystemExit(f"Port {port} is used by another program. Free it, or use another Redis: aashay start --redis-url redis://HOST:PORT/0")
    conf = folder / "redis.conf"
    _write_private(conf, redis_conf(folder, port, password))
    subprocess.run([binary, str(conf)], check=True, stdout=subprocess.DEVNULL)
    for _ in range(50):
        if redis_ping("127.0.0.1", port, password):
            return url, "own"
        time.sleep(0.1)
    raise SystemExit(f"Redis did not start; read {folder / 'redis.log'}.")


# ---------------------------------------------------------------------------------------------------------------- commands
def _stop_redis_if_own(home, state):
    if state and state.get("redis") == "own":
        try:
            info = json.loads((home / "redis" / "connection.json").read_text())
            redis_shutdown("127.0.0.1", int(info["port"]), info["password"])
        except (OSError, ValueError, KeyError):
            pass


def start(a):
    miss = missing_modules()
    if miss:
        print('The board needs more libraries: pip install "aashay_aac[app]"\n  missing: ' + ", ".join(miss), file=sys.stderr)
        return 2
    root = app_root()
    if root is None:
        print("The web app was not found in this installation. Install the full package (pip install \"aashay_aac[app]\") or set AASHAY_APP_DIR to the "
              "folder that holds indic-generative-aac/.", file=sys.stderr)
        return 2
    home = home_dir(a.home)
    state = _read_state(home)
    if state and _alive(state.get("pid", 0)) and _is_board(state["pid"]):
        print(f"AASHAY is already running (process {state['pid']}): http://{_probe_host(state['host'])}:{state['port']}/\nStop it with: aashay stop")
        return 1
    if _port_open(_probe_host(a.host), a.port):
        print(f"Port {a.port} is already in use. Choose another one: aashay start --port {a.port + 1}", file=sys.stderr)
        return 1
    try:
        url, kind = ensure_redis(home, a.redis_url, a.redis_server, a.redis_port)
    except subprocess.CalledProcessError as exc:
        print(f"Could not start redis-server ({exc}).", file=sys.stderr)
        return 1
    backend = root / "indic-generative-aac" / "backend"
    env = {**os.environ, "AASHAY_HOME": str(home), "AAC_REDIS_URL": url, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"}
    cmd = [sys.executable, "-u", "-m", "uvicorn", "app:app", "--host", a.host, "--port", str(a.port), "--app-dir", str(backend), "--no-access-log"]
    shown = f"http://{_probe_host(a.host)}:{a.port}/"
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"Note: --host {a.host} makes the board reachable from other computers, and anyone who can reach it can create an account.")
    if not sentence_model_on_disk(root):
        print(f"First start: the sentence model ({LLM_REPO}, about 1 GB) is downloaded once from Hugging Face; later starts reuse it.")
    log = home / "server.log"
    if a.foreground:
        proc = subprocess.Popen(cmd, cwd=backend, env=env)
        _write_private(home / "server.json", json.dumps({"pid": proc.pid, "host": a.host, "port": a.port, "redis": kind, "foreground": True}))
        print(f"AASHAY: {shown}   (Ctrl+C stops it; data in {home})")
        try:
            return proc.wait()
        except KeyboardInterrupt:
            try:
                return proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.terminate()
                return 0
        finally:
            _stop_redis_if_own(home, {"redis": kind})
            try:
                (home / "server.json").unlink()
            except OSError:
                pass
    with open(log, "ab") as out:
        proc = subprocess.Popen(cmd, cwd=backend, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                start_new_session=(os.name == "posix"))
    _write_private(home / "server.json", json.dumps({"pid": proc.pid, "host": a.host, "port": a.port, "redis": kind, "started": int(time.time())}))
    print(f"AASHAY is starting (process {proc.pid}); log: {log}")
    deadline = time.time() + max(0, a.wait)
    health = None
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = log.read_text(errors="replace").splitlines()[-15:]
            print("The board stopped while starting:\n  " + "\n  ".join(tail), file=sys.stderr)
            _stop_redis_if_own(home, {"redis": kind})
            try:
                (home / "server.json").unlink()
            except OSError:
                pass
            return 1
        health = _health(a.host, a.port)
        if health is not None:
            break
        time.sleep(2)
    if health is None:
        print(f"Still starting (loading models). Check: aashay status    log: {log}")
        return 0
    print(f"Ready: {shown}   (data in {home})")
    if not health.get("tts_ready"):
        print("Speech is not set up (no IndicF5 checkpoint found): the board works, and Speak shows a message. See INDICF5_LOCAL_SETUP.md in the repository.")
    if a.open:
        import webbrowser
        webbrowser.open(shown)
    return 0


def status(a):
    home = home_dir(a.home)
    state = _read_state(home)
    running = bool(state and _alive(state.get("pid", 0)) and _is_board(state["pid"]))
    out = {"running": running, "home": str(home)}
    if running:
        out.update({"pid": state["pid"], "url": f"http://{_probe_host(state['host'])}:{state['port']}/", "redis": state.get("redis"),
                    "health": _health(state["host"], state["port"])})
    print(json.dumps(out, ensure_ascii=False))
    return 0 if running else 1


def stop(a):
    home = home_dir(a.home)
    state = _read_state(home)
    if not state:
        print("AASHAY is not running (no process record in " + str(home) + ").")
        return 0
    pid = state.get("pid", 0)
    if pid and _alive(pid) and _is_board(pid) and pid != os.getpid():
        os.kill(pid, signal.SIGTERM)
        for _ in range(150):
            if not _alive(pid):
                break
            time.sleep(0.1)
        else:
            os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    _stop_redis_if_own(home, state)
    try:
        (home / "server.json").unlink()
    except OSError:
        pass
    print("AASHAY stopped." + (" Data saved in " + str(home) + "." if state.get("redis") == "own" else ""))
    return 0


# ---------------------------------------------------------------------------------------------------------------- command line
def add_arguments(sub):
    p = sub.add_parser("start", help="start the AASHAY board (needs: pip install \"aashay_aac[app]\")")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--host", default="127.0.0.1", help="127.0.0.1 keeps the board on this computer (default)")
    p.add_argument("--redis-url", default=None, help="use this Redis instead of starting one (or set AAC_REDIS_URL)")
    p.add_argument("--redis-server", default=None, help="path of the redis-server program (default: the one on the PATH)")
    p.add_argument("--redis-port", type=int, default=DEFAULT_REDIS_PORT, help="port of the private Redis that is started (first start only)")
    p.add_argument("--foreground", action="store_true", help="keep the server in this terminal; Ctrl+C stops it")
    p.add_argument("--open", action="store_true", help="open the board in the browser when it is ready")
    p.add_argument("--wait", type=int, default=240, help="seconds to wait until the board answers (0 = do not wait)")
    for name, text in (("status", "show whether the board is running"), ("stop", "stop the board")):
        sub.add_parser(name, help=text)
    for q in (sub.choices["start"], sub.choices["status"], sub.choices["stop"]):
        q.add_argument("--home", default=None, help="folder for all state (default: $AASHAY_HOME or ~/.aashay)")


def run(a):
    return {"start": start, "status": status, "stop": stop}[a.cmd](a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="python -m aashay_lm.serve")
    add_arguments(ap.add_subparsers(dest="cmd", required=True))
    sys.exit(run(ap.parse_args()))
