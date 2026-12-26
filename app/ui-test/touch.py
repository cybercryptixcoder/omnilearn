"""Phone check with real touch events (CDP), not mouse. Draws a star with a finger and checks the answer."""
import math, time
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/opt/chs/chrome-headless-shell-linux64/chrome-headless-shell", proxy={"server": "http://127.0.0.1:44951", "bypass": "127.0.0.1,localhost"})
    ctx = b.new_context(viewport={"width": 390, "height": 844}, has_touch=True, is_mobile=True, device_scale_factor=2)
    pg = ctx.new_page(); errs = []; fails = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.on("requestfailed", lambda r: fails.append(r.url)); pg.on("response", lambda r: r.status >= 400 and fails.append(f"{r.status} {r.url}"))
    pg.goto("http://127.0.0.1:8765/index.html")
    for i in range(200):
        if pg.evaluate("window.__omni && __omni.S && __omni.S.lessons.length>=3 && !__omni.running && __omni.mode==='quiz'"): break
        pg.wait_for_timeout(300)
    cdp = ctx.new_cdp_session(pg)
    pg.locator("#pad").scroll_into_view_if_needed(); pg.tap("#clear"); bx = pg.locator("#pad").bounding_box()
    cx, cy, R = bx["x"] + bx["width"] / 2, bx["y"] + bx["height"] / 2, bx["width"] * .32
    scroll0 = pg.evaluate("scrollY")
    def finger(pts):
        cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": pts[0][0], "y": pts[0][1]}]})
        for x, y in pts[1:]:
            for k in range(1, 4):
                cdp.send("Input.dispatchTouchEvent", {"type": "touchMove", "touchPoints": [{"x": x, "y": y}]})
        cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    # apple: circle + stem + leaf
    finger([(cx + R * math.cos(a / 24 * 6.3), cy + R * .9 * math.sin(a / 24 * 6.3)) for a in range(25)])
    finger([(cx, cy - R * .9), (cx + R * .1, cy - R * 1.4)]); finger([(cx + R * .1, cy - R * 1.2), (cx + R * .5, cy - R * 1.35), (cx + R * .1, cy - R * 1.2)])
    pg.wait_for_timeout(900)
    print("strokes on pad:", pg.evaluate("document.querySelector('#pad') && __omni.lastSee && __omni.lastSee.predict ? __omni.lastSee.predict.slice(0,3).map(x=>x.label+':'+x.p.toFixed(2)) : 'none'"))
    print("answer:", pg.inner_text("#ansWord"), "| page scrolled while drawing:", pg.evaluate("scrollY") - scroll0)
    pg.screenshot(path="/mnt/project-files/omnilearn-night/ui/shots/touch.png")
    print("errors", errs, "failed requests", fails); b.close()
