"""headless Chrome screenshot of the running app (signs in with the demo account, optional JS to run first).
   python3 shot.py OUT.png [--js "document.querySelector('...').click()"] [--wait 8] [--w 1366] [--h 800] [--path /] [--lang hi]"""
import os
URL = os.environ.get('AAC_URL', 'http://localhost:8000').rstrip('/')   # the app to check
import argparse, asyncio, json, os, shutil, subprocess, sys, tempfile, time, urllib.request
import aiohttp, requests
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--js", action="append", default=[]); ap.add_argument("--wait", type=float, default=8); ap.add_argument("--w", type=int, default=1366); ap.add_argument("--h", type=int, default=800)
ap.add_argument("--path", default="/"); ap.add_argument("--lang", default=""); ap.add_argument("--clip", default=""); a = ap.parse_args()
S = requests.Session(); r = S.post(URL + "/api/auth/login", json={"username": os.environ.get("AAC_TEST_USER", ""), "password": os.environ.get("AAC_TEST_PASSWORD", "")}); r.raise_for_status()
prof = tempfile.mkdtemp(prefix="aac-shot-"); port = 9333
chrome = subprocess.Popen(["google-chrome", "--headless=new", f"--remote-debugging-port={port}", f"--user-data-dir={prof}", "--no-sandbox", "--disable-gpu", f"--window-size={a.w},{a.h}", "--hide-scrollbars", "--autoplay-policy=no-user-gesture-required", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
async def main():
    global errors
    for _ in range(50):
        try: pages = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json")); break
        except Exception: await asyncio.sleep(0.2)
    errors = []
    ws_url = [p for p in pages if p["type"] == "page"][0]["webSocketDebuggerUrl"]; n = 0
    async with aiohttp.ClientSession() as sess, sess.ws_connect(ws_url, max_msg_size=0) as ws:
        async def cmd(method, **params):
            nonlocal n; n += 1; mid = n; await ws.send_json({"id": mid, "method": method, "params": params})
            while True:
                m = await ws.receive_json()
                if m.get("id") == mid: return m
                if m.get("method") == "Runtime.exceptionThrown": errors.append(json.dumps(m["params"]["exceptionDetails"].get("exception", {}).get("description", m["params"]["exceptionDetails"].get("text")), ensure_ascii=False)[:400])
                if m.get("method") == "Runtime.consoleAPICalled" and m["params"]["type"] in ("error",): errors.append("console.error " + " ".join(str(a.get("value", a.get("description", ""))) for a in m["params"]["args"])[:1200])
        await cmd("Network.enable"); await cmd("Page.enable"); await cmd("Runtime.enable")
        await cmd("Emulation.setDeviceMetricsOverride", width=a.w, height=a.h, deviceScaleFactor=1, mobile=False)
        for c in S.cookies: await cmd("Network.setCookie", name=c.name, value=c.value, url=URL + "/", path="/")
        if a.lang: await cmd("Page.addScriptToEvaluateOnNewDocument", source=f"try{{localStorage.setItem('aac_language','{a.lang}');localStorage.setItem('language','{a.lang}')}}catch(e){{}}")
        await cmd("Page.navigate", url=URL + a.path); await asyncio.sleep(a.wait)
        for js in a.js:
            res = await cmd("Runtime.evaluate", expression=js, awaitPromise=True, returnByValue=True); print("js ->", json.dumps(res.get("result", {}).get("result", {}).get("value"), ensure_ascii=False)[:1200]); await asyncio.sleep(1.2)
        params = {"format": "png"}
        if a.clip: x, y, w, h = map(float, a.clip.split(",")); params["clip"] = {"x": x, "y": y, "width": w, "height": h, "scale": 1}
        shot = await cmd("Page.captureScreenshot", **params)
        import base64; open(a.out, "wb").write(base64.b64decode(shot["result"]["data"])); print("saved", a.out); print("page errors:", errors[:8] if errors else "none")
try: asyncio.run(main())
finally: chrome.terminate(); time.sleep(1); shutil.rmtree(prof, ignore_errors=True)
