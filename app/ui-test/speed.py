"""Time to first useful answer, and that drawing stays answered while it learns in the background."""
import time, math, sys
from playwright.sync_api import sync_playwright
url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765/index.html"
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/opt/chs/chrome-headless-shell-linux64/chrome-headless-shell", proxy={"server": "http://127.0.0.1:44951", "bypass": "127.0.0.1,localhost"})
    pg = b.new_page(viewport={"width": 1440, "height": 900}); errs = []
    pg.on("pageerror", lambda e: errs.append(str(e))); pg.on("console", lambda m: m.type == "error" and "fonts" not in m.text and "PROXY" not in m.text and errs.append(m.text))
    t0 = time.time(); pg.goto(url)
    while not pg.evaluate("!!(window.__omni && __omni.readyAt)"): pg.wait_for_timeout(50)
    t1 = time.time(); print("first answer ready after", round(t1 - t0, 2), "s; lessons", pg.evaluate("__omni.S.lessons.length"), "mode", pg.evaluate("__omni.host.mode"))
    while not pg.evaluate("__omni.lastSee && __omni.lastSee.predict"): pg.wait_for_timeout(50)
    print("quiz doodle answered after", round(time.time() - t0, 2), "s:", pg.inner_text("#ansWord"))
    # draw while the background lessons are still learning
    box = pg.locator("#pad").bounding_box(); cx, cy, R = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, box["width"] * .3
    pg.click("#clear"); t2 = time.time()
    pg.mouse.move(cx + R, cy); pg.mouse.down()
    for a in range(1, 26): pg.mouse.move(cx + R * math.cos(a / 25 * 6.3), cy + R * math.sin(a / 25 * 6.3), steps=2)
    pg.mouse.up()
    while not (pg.evaluate("__omni.lastSee && __omni.lastSee.predict && !__omni.lastSee.qi")): pg.wait_for_timeout(50)
    print("own drawing answered", round(time.time() - t2, 2), "s after drawing started:", pg.inner_text("#ansWord"))
    while pg.evaluate("__omni.running || __omni.jobs.length || __omni.examPending"): pg.wait_for_timeout(200)
    print("opening lessons all learned and measured after", round(time.time() - t0, 1), "s; measured versions", pg.evaluate("__omni.EH.map(h=>h.v+':'+Math.round(h.overall.omni*100)+'/'+Math.round(h.overall.plain*100))"))
    print("errors", errs); b.close()
