"""Checks that the access settings (switch scanning, dwell) and the connection mode (online / offline) are stored apart.

They used to share one storage key and overwrote each other's "mode": choosing Offline turned scanning off after the next reload, and
choosing scanning changed the connection mode. The check drives the running app in a fresh headless Chrome (ui_phone_check.py):

    python3 -I indic-generative-aac/scripts/check_access_storage.py            # the app must be running on http://localhost:8000

Scenarios: (1) scanning, then Offline, then reload; (2) values saved under the old shared key are taken over once; (3) the old key
holds only a connection choice. Exit code 0 when every expectation holds."""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEYS = "JSON.stringify({methods: localStorage.getItem('aac_access_methods_v1'), shared: localStorage.getItem('aac_access_v1')})"
STATE = ("const c=[...document.querySelectorAll('input[name=\"aac-mode\"]')].filter(r=>r.checked).map(r=>r.value);"
         "return JSON.stringify({radio:c, speed:document.querySelector('.aac-access-panel select').value,"
         "two:document.querySelector('.aac-access-panel input[type=checkbox]').checked, connection:window.AACOffline.settings(), keys:" + KEYS + "})")


def wait(ms):
    return f"await new Promise(x=>setTimeout(x,{ms}));"


def reload():
    return "setTimeout(()=>location.reload(),100);"


STEPS = [
    "plain",
    # 1: scanning, then Offline, then reload
    "js:(async()=>{localStorage.removeItem('aac_access_v1');localStorage.removeItem('aac_access_methods_v1');"
    "document.querySelector('input[name=\"aac-mode\"][value=\"scan\"]').click();" + wait(300) + "return 'skip'})()",
    "js:(async()=>{window.AACOffline.configure({mode:'offline'});" + wait(300) + reload() + "return 'skip'})()",
    "js:(async()=>{" + wait(7000) + STATE + "})()",
    # 2: the old shared key holds access values: they are taken over once, and a later Offline does not remove them
    "js:(()=>{localStorage.removeItem('aac_access_methods_v1');localStorage.setItem('aac_access_v1',JSON.stringify("
    "{mode:'scan',speed:2200,dwell:1500,colours:false,twoSwitch:true}));" + reload() + "return 'skip'})()",
    "js:(async()=>{" + wait(7000) + STATE + "})()",
    "js:(async()=>{window.AACOffline.configure({mode:'offline'});" + wait(200) + reload() + "return 'skip'})()",
    "js:(async()=>{" + wait(7000) + STATE + "})()",
    # 3: the old key holds only a connection choice
    "js:(()=>{localStorage.removeItem('aac_access_methods_v1');localStorage.setItem('aac_access_v1',JSON.stringify("
    "{mode:'offline',history:false}));" + reload() + "return 'skip'})()",
    "js:(async()=>{" + wait(7000) + STATE + "})()",
]


def main():
    out = tempfile.mkdtemp(prefix="aac-access-storage-")
    run = subprocess.run([sys.executable, "-I", str(HERE / "ui_phone_check.py"), "--sizes", "1366x800", "--path", "/?ui=pro",
                          "--steps", "#".join(STEPS), "--lang", "en", "--out", out], capture_output=True, text=True, timeout=300)
    states = [json.loads(m.group(1)) for m in re.finditer(r"^   js: (\{.*\})\s*$", run.stdout, re.M)]
    if len(states) != 4:
        print("could not read the four states from the page check; output tail:\n" + run.stdout[-800:] + run.stderr[-400:])
        return 2
    after_offline, migrated, migrated_offline, connection_only = states
    expectations = [
        ("1  scanning stays on after Offline and a reload", after_offline["radio"] == ["scan"]),
        ("1  the connection stays Offline", after_offline["connection"]["mode"] == "offline"),
        ("2  old shared values are taken over (speed 2.2 s, two switches)", migrated["radio"] == ["scan"] and migrated["speed"] == "2200" and migrated["two"]),
        ("2  the old access value in the shared key is not read as a connection mode", migrated["connection"]["mode"] == "online"),
        ("2  a later Offline does not remove scanning", migrated_offline["radio"] == ["scan"] and migrated_offline["speed"] == "2200"
         and migrated_offline["connection"]["mode"] == "offline"),
        ("3  a connection-only key leaves the access mode at tap", connection_only["radio"] == ["off"] and connection_only["connection"]["mode"] == "offline"),
        ("3  other connection options are kept", connection_only["connection"]["history"] is False),
    ]
    failed = 0
    for text, ok in expectations:
        print(("PASS  " if ok else "FAIL  ") + text)
        failed += not ok
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
