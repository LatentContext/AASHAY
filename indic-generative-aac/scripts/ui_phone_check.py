"""Phone-mode check of the running app: one Chrome, several screen sizes, several windows; measures overflow / overlaps / small tap targets and saves screenshots.
   python3 mshots.py --sizes 390x844,360x740 --steps main,bottom,settings,mywords --lang hi --out DIR [--path /] [--landscape]"""
import os
URL = os.environ.get('AAC_URL', 'http://localhost:8000').rstrip('/')   # the app to check
import argparse, asyncio, base64, json, os, shutil, subprocess, tempfile, time, urllib.request
import aiohttp, requests
ap = argparse.ArgumentParser(); ap.add_argument("--sizes", default="390x844"); ap.add_argument("--steps", default="main,bottom"); ap.add_argument("--lang", default="hi"); ap.add_argument("--out", default="mout")
ap.add_argument("--path", default="/"); ap.add_argument("--wait", type=float, default=8); ap.add_argument("--dpr", type=float, default=1); ap.add_argument("--login", type=int, default=1); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
S = requests.Session()
if a.login: r = S.post(URL + "/api/auth/login", json={"username": os.environ.get("AAC_TEST_USER", ""), "password": os.environ.get("AAC_TEST_PASSWORD", "")}); r.raise_for_status()
prof = tempfile.mkdtemp(prefix="aac-mshot-"); port = 9335
chrome = subprocess.Popen(["google-chrome", "--headless=new", f"--remote-debugging-port={port}", f"--user-data-dir={prof}", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", "--autoplay-policy=no-user-gesture-required", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

CHECK = r"""(()=>{
 const W=innerWidth,H=innerHeight,out={W,H};
 out.scrollW=document.documentElement.scrollWidth; out.scrollH=document.documentElement.scrollHeight; out.hOverflow=out.scrollW>W+1;
 const vis=e=>{const r=e.getBoundingClientRect(),cs=getComputedStyle(e);return r.width>2&&r.height>2&&cs.visibility!=='hidden'&&cs.display!=='none'&&+cs.opacity>0.05};
 const name=e=>(e.id?'#'+e.id:'')+(e.getAttribute('aria-label')?'['+e.getAttribute('aria-label').slice(0,16)+']':'')+'.'+(e.className&&e.className.toString?e.className.toString().split(' ').filter(c=>c.length>4&&!/^(tap|spring|border|from|dark|bg-|text-|hover|rounded|font|items|justify|flex|min-|max-)/.test(c)).slice(0,2).join('.'):'')+':'+(e.textContent||'').trim().replace(/\s+/g,' ').slice(0,12);
 const hit=e=>{if(e.closest('details:not([open])')&&!e.closest('summary'))return false;const r=e.getBoundingClientRect();const x=Math.min(W-1,Math.max(0,r.left+r.width/2)),y=Math.min(H-1,Math.max(0,r.top+r.height/2));if(r.bottom<0||r.top>H||r.right<0||r.left>W)return false;const t=document.elementFromPoint(x,y);return t&&(t===e||e.contains(t)||t.contains(e))};
 const els=[...document.querySelectorAll('button,a[href],input,select,textarea,summary,[role=button],.symbol-card,.sentence-strip,.intended-message,.prediction-shelf,.category-tabs,.canvas-actions')].filter(e=>vis(e)&&hit(e));
 const over=[];
 for(let i=0;i<els.length;i++){const a=els[i],ra=a.getBoundingClientRect();for(let j=i+1;j<els.length;j++){const b=els[j];if(a.contains(b)||b.contains(a))continue;const rb=b.getBoundingClientRect();
   const ix=Math.min(ra.right,rb.right)-Math.max(ra.left,rb.left),iy=Math.min(ra.bottom,rb.bottom)-Math.max(ra.top,rb.top);if(ix>4&&iy>4&&!((a.closest('.action-toolbar')||a.matches('.aac-access-btn'))&&b.matches('.symbol-card'))&&!((b.closest('.action-toolbar')||b.matches('.aac-access-btn'))&&a.matches('.symbol-card'))&&!((a.closest('.category-dock')&&b.matches('.symbol-card'))||(b.closest('.category-dock')&&a.matches('.symbol-card'))))over.push(name(a)+'  X  '+name(b)+'  ('+(ix|0)+'x'+(iy|0)+')')}}
 out.overlaps=over.slice(0,10); out.overlapCount=over.length;
 const small=[...document.querySelectorAll('button,a[href],summary,select,[role=button],input[type=checkbox]')].filter(e=>vis(e)&&hit(e)&&(()=>{const r=e.getBoundingClientRect();return r.height<36||r.width<36})()).map(e=>name(e)+' '+(e.getBoundingClientRect().width|0)+'x'+(e.getBoundingClientRect().height|0));
 out.smallTargets=small.slice(0,8); out.smallCount=small.length;
 const off=[...document.querySelectorAll('body *')].filter(e=>{if(!vis(e)||e.closest('.live-background'))return false;const r=e.getBoundingClientRect();const cs=getComputedStyle(e);if(cs.position==='fixed'&&false)return false;if(e.closest('.quick-express,.category-tabs,.prediction-shelf,.no-scrollbar,.symbol-grid,.sentence-strip,.header-controls,[style*="overflow"]'))return false;return r.right>W+2||r.left<-2}).map(name);
 out.offscreen=off.slice(0,8); out.offscreenCount=off.length;
 const t=document.querySelector('.action-toolbar'); if(t){const r=t.getBoundingClientRect();out.bar=[r.left|0,r.top|0,r.width|0,r.height|0]}
 return JSON.stringify(out)})()"""
OPEN = {
 "settings": "document.querySelector('header .header-controls > button:nth-of-type(4)').click()",
 "access": "document.querySelector('header .header-controls > button:nth-of-type(3)').click()",
 "mywords": "document.querySelector('header .header-controls > button:nth-of-type(1)').click()",
 "connection": "document.querySelector('.connection-trigger').click()",
 "account": "document.querySelector('details.header-account > summary').click()",
 "profile": "(()=>{document.querySelector('details.header-account > summary').click();const b=[...document.querySelectorAll('.account-menu button')][0];b&&b.click()})()",
 "keyboard": "(document.querySelector('[data-keyboard-toggle]')||{click(){}}).click()",
 "accessbtn": "document.querySelector('.aac-access-btn').click()",
}
CHIPS = "(()=>{const cs=[...document.querySelectorAll('.symbol-grid .symbol-card')];for(let i=0;i<4;i++)cs[i%cs.length].click();return cs.length})()"
async def main():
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
                if m.get("method") == "Runtime.exceptionThrown": errors.append(json.dumps(m["params"]["exceptionDetails"].get("exception", {}).get("description", m["params"]["exceptionDetails"].get("text")), ensure_ascii=False)[:300])
                if m.get("method") == "Runtime.consoleAPICalled" and m["params"]["type"] == "error": errors.append("console.error " + " ".join(str(x.get("value", x.get("description", ""))) for x in m["params"]["args"])[:300])
        async def js(expr):
            r = await cmd("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True); return r.get("result", {}).get("result", {}).get("value")
        async def snap(name, full=False):
            p = {"format": "png"}
            if full:
                lm = await cmd("Page.getLayoutMetrics"); cs = lm["result"]["cssContentSize"]; p["captureBeyondViewport"] = True; p["clip"] = {"x": 0, "y": 0, "width": cs["width"], "height": min(cs["height"], 4000), "scale": 1}
            r = await cmd("Page.captureScreenshot", **p); open(os.path.join(a.out, name + ".png"), "wb").write(base64.b64decode(r["result"]["data"]))
        await cmd("Network.enable"); await cmd("Page.enable"); await cmd("Runtime.enable")
        for c in S.cookies: await cmd("Network.setCookie", name=c.name, value=c.value, url=URL + "/", path="/")
        if a.lang: await cmd("Page.addScriptToEvaluateOnNewDocument", source=f"try{{localStorage.setItem('aac_language','{a.lang}');localStorage.setItem('language','{a.lang}')}}catch(e){{}}")
        results = {}
        for size in a.sizes.split(","):
            w, h = map(int, size.split("x"))
            await cmd("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=a.dpr, mobile=True, screenWidth=w, screenHeight=h)
            await cmd("Emulation.setTouchEmulationEnabled", enabled=True)
            await cmd("Page.navigate", url=URL + a.path); await asyncio.sleep(a.wait)
            res = {}
            for step in (a.steps.split("#") if "#" in a.steps else a.steps.split("|") if "|" in a.steps else a.steps.split(",")):
                tag = f"{size}_{step}"
                if step == "main":
                    await js(CHIPS); await asyncio.sleep(0.8); res[step] = json.loads(await js(CHECK)); await snap(tag)
                elif step == "plain":                                  # no word added, no interaction (login/welcome pages)
                    res[step] = json.loads(await js(CHECK)); await snap(tag)
                elif step == "full":
                    await js("scrollTo(0,0)"); await asyncio.sleep(0.4); await snap(tag, full=True)
                elif step == "bottom":
                    await js("scrollTo(0,document.documentElement.scrollHeight)"); await asyncio.sleep(0.8); res[step] = json.loads(await js(CHECK)); await snap(tag); await js("scrollTo(0,0)")
                elif step in OPEN:
                    await js(OPEN[step]); await asyncio.sleep(1.3); res[step] = json.loads(await js(CHECK)); await snap(tag)
                    await cmd("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27); await cmd("Input.dispatchKeyEvent", type="keyUp", key="Escape", code="Escape", windowsVirtualKeyCode=27); await asyncio.sleep(0.6)
                    still = await js("!!document.querySelector('.settings-overlay,.connection-overlay,.profile-overlay,.phrase-window-overlay,.mywords-overlay')")
                    if still: await cmd("Page.navigate", url=URL + a.path); await asyncio.sleep(a.wait); await js(CHIPS)
                elif step.startswith("lang:"):
                    await js("(()=>{const s=document.querySelector('.language-select');Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype,'value').set.call(s,'%s');s.dispatchEvent(new Event('change',{bubbles:true}))})()" % step[5:]); await asyncio.sleep(2.0)
                elif step.startswith("shot:"):
                    await asyncio.sleep(0.6); res[step] = json.loads(await js(CHECK)); await snap(f"{size}_{step[5:]}")
                elif step.startswith("js:"):
                    print("   js:", str(await js(step[3:]))[:6000]); await asyncio.sleep(1.0)
            results[size] = res
        json.dump({"results": results, "errors": errors[:10]}, open(os.path.join(a.out, "report.json"), "w"), ensure_ascii=False, indent=1)
        for size, res in results.items():
            for step, r in res.items():
                print(f"{size:9s} {step:10s} hOverflow={r['hOverflow']!s:5s} scrollW={r['scrollW']} overlaps={r['overlapCount']} small={r['smallCount']} offscreen={r['offscreenCount']}" + (f" bar={r['bar']}" if r.get('bar') else ""))
                for k in ("overlaps", "smallTargets", "offscreen"):
                    for x in r[k][:6]: print("            ", k[:7], "|", x)
        print("page errors:", errors[:6] if errors else "none")
try: asyncio.run(main())
finally: chrome.terminate(); time.sleep(1); shutil.rmtree(prof, ignore_errors=True)
