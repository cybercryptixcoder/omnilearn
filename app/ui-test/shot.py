"""Usage: python3 shot.py <html file> <out prefix> [wait_ms]
Takes desktop (1440x900), beside-chat (720x900) and phone (390x844) screenshots, full page."""
import sys, pathlib
from playwright.sync_api import sync_playwright
src, out = sys.argv[1], sys.argv[2]; wait = int(sys.argv[3]) if len(sys.argv) > 3 else 2500
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/opt/chs/chrome-headless-shell-linux64/chrome-headless-shell",
                          proxy={"server": "http://127.0.0.1:44951"})
    for name, w, h in [("desktop", 1440, 900), ("pane", 720, 900), ("phone", 390, 844)]:
        pg = b.new_page(viewport={"width": w, "height": h}, device_scale_factor=1)
        errs = []; pg.on("pageerror", lambda e: errs.append(str(e))); pg.on("console", lambda m: m.type == "error" and errs.append(m.text))
        pg.goto(pathlib.Path(src).resolve().as_uri()); pg.wait_for_timeout(wait)
        pg.screenshot(path=f"{out}-{name}.png", full_page=True)
        print(name, "errors:", errs[:5]); pg.close()
    b.close()
