"""Opening screenshots in other sizes and themes. Usage: python3 look.py <width> <height> <light|dark> <out>"""
import sys, time
from playwright.sync_api import sync_playwright
W, H, scheme, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/opt/chs/chrome-headless-shell-linux64/chrome-headless-shell", proxy={"server": "http://127.0.0.1:44951", "bypass": "127.0.0.1,localhost"})
    pg = b.new_page(viewport={"width": W, "height": H}, color_scheme=scheme); errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto("http://127.0.0.1:8765/index.html")
    t = time.time()
    while time.time() - t < 90:
        if pg.evaluate("window.__omni && __omni.S && __omni.S.lessons.length >= 3 && !__omni.running && !__omni.jobs.length && __omni.mode==='quiz'"): break
        pg.wait_for_timeout(250)
    pg.wait_for_timeout(1200); pg.screenshot(path=out, full_page=len(sys.argv) > 5)
    print("errors", errs); b.close()
