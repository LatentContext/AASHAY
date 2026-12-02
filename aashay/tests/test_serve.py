"""The start command (aashay_lm/serve.py): folders, Redis handling, process record and messages. No server, no Redis program and no network are needed."""
import argparse, contextlib, io, json, os, socket, sys, tempfile, threading
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from aashay_lm import cli, serve


@contextlib.contextmanager
def env(**changes):
    old = {k: os.environ.get(k) for k in changes}
    try:
        for k, v in changes.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        yield
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def captured(fn, *a, **kw):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = fn(*a, **kw)
    return code, out.getvalue(), err.getvalue()


def test_app_root_uses_the_named_folder():
    with tempfile.TemporaryDirectory() as d:
        backend = os.path.join(d, "indic-generative-aac", "backend"); os.makedirs(backend)
        open(os.path.join(backend, "app.py"), "w").close()
        with env(AASHAY_APP_DIR=d):
            assert str(serve.app_root()) == d


def test_home_folder_is_created_private():
    with tempfile.TemporaryDirectory() as d:
        home = serve.home_dir(os.path.join(d, "state"))
        assert home.is_dir()
        if os.name == "posix":
            assert oct(home.stat().st_mode & 0o777) == "0o700"
        with env(AASHAY_HOME=os.path.join(d, "other")):
            assert serve.home_dir().name == "other"


def test_resp_encoding():
    assert serve._resp("AUTH", "pw") == b"*2\r\n$4\r\nAUTH\r\n$2\r\npw\r\n"


def test_redis_conf_is_local_and_protected():
    with tempfile.TemporaryDirectory() as d:
        text = serve.redis_conf(serve.Path(d), 6390, "secret")
    assert "bind 127.0.0.1" in text and "port 6390" in text and "requirepass secret" in text and "appendonly yes" in text


def _stub_redis(password):
    """A one-connection stand-in that answers AUTH and PING like Redis."""
    srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1)
    def serve_once():
        conn, _ = srv.accept()
        with conn:
            while True:
                data = conn.recv(256)
                if not data:
                    return
                if b"AUTH" in data:
                    conn.sendall(b"+OK\r\n" if password.encode() in data else b"-ERR invalid password\r\n")
                elif b"PING" in data:
                    conn.sendall(b"+PONG\r\n")
    threading.Thread(target=serve_once, daemon=True).start()
    return srv


def test_redis_ping_checks_the_password():
    srv = _stub_redis("pw")
    try:
        assert serve.redis_ping("127.0.0.1", srv.getsockname()[1], "pw")
    finally:
        srv.close()
    srv = _stub_redis("pw")
    try:
        assert not serve.redis_ping("127.0.0.1", srv.getsockname()[1], "wrong")
    finally:
        srv.close()
    free = socket.socket(); free.bind(("127.0.0.1", 0)); port = free.getsockname()[1]; free.close()
    assert not serve.redis_ping("127.0.0.1", port, "pw")


def test_redis_url_is_used_as_given():
    with tempfile.TemporaryDirectory() as d, env(AAC_REDIS_URL=None):
        assert serve.ensure_redis(serve.Path(d), redis_url="redis://h:1/0") == ("redis://h:1/0", "external")
    with tempfile.TemporaryDirectory() as d, env(AAC_REDIS_URL="redis://env:2/0"):
        assert serve.ensure_redis(serve.Path(d)) == ("redis://env:2/0", "external")


def test_missing_redis_gives_the_three_options():
    with tempfile.TemporaryDirectory() as d, env(AAC_REDIS_URL=None, AASHAY_REDIS_SERVER=None, PATH=d):
        try:
            serve.ensure_redis(serve.Path(d))
        except SystemExit as e:
            assert "Redis is needed" in str(e) and "--redis-url" in str(e) and "docker run" in str(e)
        else:
            raise AssertionError("expected an explanation")


def test_start_names_missing_libraries():
    real = serve.missing_modules
    serve.missing_modules = lambda: ["fastapi", "torch"]
    try:
        with tempfile.TemporaryDirectory() as d:
            code, _, err = captured(serve.start, argparse.Namespace(home=d, port=8000, host="127.0.0.1", redis_url=None, redis_server=None,
                                                                    redis_port=6380, foreground=False, open=False, wait=0))
    finally:
        serve.missing_modules = real
    assert code == 2 and 'pip install "aashay_aac[app]"' in err and "fastapi, torch" in err


def test_status_and_stop_when_nothing_runs():
    with tempfile.TemporaryDirectory() as d:
        code, out, _ = captured(serve.status, argparse.Namespace(home=d))
        assert code == 1 and json.loads(out)["running"] is False
        code, out, _ = captured(serve.stop, argparse.Namespace(home=d))
        assert code == 0 and "not running" in out


def test_a_stale_process_record_does_not_count_as_running():
    with tempfile.TemporaryDirectory() as d:
        home = serve.home_dir(d)
        (home / "server.json").write_text(json.dumps({"pid": 2 ** 22 + 12345, "host": "127.0.0.1", "port": 8000, "redis": "external"}))
        code, out, _ = captured(serve.status, argparse.Namespace(home=d))
        assert code == 1 and json.loads(out)["running"] is False


def test_command_line_has_the_service_commands():
    with tempfile.TemporaryDirectory() as d:
        code, out, _ = captured(cli.main, ["status", "--home", d])
        assert code == 1 and json.loads(out)["running"] is False
