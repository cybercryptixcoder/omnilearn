"""End-to-end check of the app in headless Chrome. Usage: python3 flow.py [url] [outdir] [width] [height]"""
import sys, math, time, json
from playwright.sync_api import sync_playwright
url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765/index.html"
out = sys.argv[2] if len(sys.argv) > 2 else "/mnt/project-files/omnilearn-night/ui/shots"
W = int(sys.argv[3]) if len(sys.argv) > 3 else 1440; H = int(sys.argv[4]) if len(sys.argv) > 4 else 900
tag = f"{W}"
def ready(pg, n=None, timeout=60):
    t = time.time()
    while time.time() - t < timeout:
        st = pg.evaluate("window.__omni ? {r: __omni.running, j: __omni.jobs.length, e: __omni.examPending, n: __omni.S ? __omni.S.lessons.length : -1} : null")
        if st and not st["r"] and st["j"] == 0 and not st.get("e") and (n is None or st["n"] >= n): return st
        pg.wait_for_timeout(200)
    raise Exception("not ready " + str(st))
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/opt/chs/chrome-headless-shell-linux64/chrome-headless-shell", proxy={"server": "http://127.0.0.1:44951", "bypass": "127.0.0.1,localhost"})
    ctx = b.new_context(viewport={"width": W, "height": H}, has_touch=W < 600)
    pg = ctx.new_page(); errs = []
    pg.on("pageerror", lambda e: errs.append("PAGEERR " + str(e)))
    pg.on("console", lambda m: m.type in ("error", "warning") and errs.append(m.type + " " + m.text))
    t0 = time.time(); pg.goto(url)
    st = ready(pg, 3, 120); print("opening ready", round(time.time() - t0, 1), "s", st)
    print("host mode", pg.evaluate("__omni.host.mode"))
    pg.wait_for_timeout(800)
    pg.screenshot(path=f"{out}/{tag}-1-open.png", full_page=True)
    # draw a cat face on the pad with real pointer moves
    box = pg.locator("#pad").bounding_box(); cx, cy, R = box["x"] + box["width"] / 2, box["y"] + box["height"] * .55, box["width"] * .3
    pg.click("#clear")
    def stroke(pts):
        pg.mouse.move(*pts[0]); pg.mouse.down()
        for q in pts[1:]: pg.mouse.move(*q, steps=2)
        pg.mouse.up()
    stroke([(cx + R * math.cos(a / 30 * 6.3), cy + R * math.sin(a / 30 * 6.3)) for a in range(31)])
    stroke([(cx - R * .8, cy - R * .55), (cx - R * .65, cy - R * 1.45), (cx - R * .25, cy - R * .95)])
    stroke([(cx + R * .8, cy - R * .55), (cx + R * .65, cy - R * 1.45), (cx + R * .25, cy - R * .95)])
    stroke([(cx - R * .35, cy - R * .15), (cx - R * .3, cy - R * .1)]); stroke([(cx + R * .35, cy - R * .15), (cx + R * .3, cy - R * .1)])
    stroke([(cx - R * 1.1, cy + R * .1), (cx - R * .3, cy + R * .2)]); stroke([(cx + R * 1.1, cy + R * .1), (cx + R * .3, cy + R * .2)])
    pg.wait_for_timeout(700)
    print("drawn answer:", pg.inner_text("#ansWord"), "| plain:", pg.inner_text("#plainWord"), "| strokes", pg.evaluate("__omni.lastSee && __omni.lastSee.predict ? __omni.lastSee.predict.slice(0,3).map(x=>x.label+':'+x.p.toFixed(2)) : null"))
    pg.screenshot(path=f"{out}/{tag}-2-drawn.png")
    # correction: teach it as something new
    pg.click("#fbNo"); pg.wait_for_timeout(300); pg.fill("#pickQ", "c"); pg.wait_for_timeout(200)
    pg.screenshot(path=f"{out}/{tag}-3-pick.png")
    pg.fill("#pickNew", "kitty face"); pg.click("#pickNewGo"); ready(pg, None); pg.wait_for_timeout(500)
    print("after correction answer:", pg.inner_text("#ansWord"))
    # quiz
    for i in range(3):
        pg.click("#quizme"); pg.wait_for_timeout(400)
    print("quiz answer:", pg.inner_text("#ansWord"), "|", pg.inner_text("#ansWhy"), "| score", pg.inner_text("#score"))
    pg.screenshot(path=f"{out}/{tag}-4-quiz.png")
    # teach two more packs
    pg.locator("[data-teach='1']").click(); pg.wait_for_timeout(250)
    pg.screenshot(path=f"{out}/{tag}-5-learning.png")
    pg.locator("[data-teach='2']").click(); ready(pg, 6, 60)
    # open inside + forget
    pg.locator("[data-open='Farm animals']").click(); pg.wait_for_timeout(300)
    pg.locator("[data-forget='pig']").click(); ready(pg, None); pg.wait_for_timeout(400)
    print("versions:", pg.evaluate("__omni.EH.map(h=>h.v+':'+h.kind+':'+(h.lesson||'')+':'+Math.round(h.overall.omni*100)+'/'+Math.round(h.overall.plain*100))"))
    pg.screenshot(path=f"{out}/{tag}-6-full.png", full_page=True)
    # make your own lesson
    pg.click("#makeOwn"); pg.wait_for_timeout(300)
    ob = pg.locator("#opad").bounding_box(); ox, oy, r = ob["x"] + ob["width"] / 2, ob["y"] + ob["height"] / 2, ob["width"] * .3
    pg.fill("#tname0", "star"); pg.fill("#tname1", "spiral")
    for k in range(3):
        pts = [(ox + r * math.cos(-1.57 + i * 2.513 + k * .1), oy + r * math.sin(-1.57 + i * 2.513)) for i in range(6)]
        pg.click("[data-sel='0']"); stroke(pts); pg.click("#oadd")
    for k in range(3):
        pts = [(ox + (i * .045 * r) * math.cos(i * .35 + k), oy + (i * .045 * r) * math.sin(i * .35 + k)) for i in range(22)]
        pg.click("[data-sel='1']"); stroke(pts); pg.click("#oadd")
    pg.wait_for_timeout(200); pg.screenshot(path=f"{out}/{tag}-7-own.png")
    print("own status:", pg.inner_text("#ownStatus"))
    pg.click("#ownGo"); ready(pg, None); pg.wait_for_timeout(400)
    pg.wait_for_timeout(900); pg.locator("#pad").scroll_into_view_if_needed(); box = pg.locator("#pad").bounding_box(); cx, cy, R = box["x"] + box["width"] / 2, box["y"] + box["height"] * .55, box["width"] * .3
    pg.click("#clear"); stroke([(cx + R * math.cos(-1.57 + i * 2.513), cy + R * math.sin(-1.57 + i * 2.513)) for i in range(6)]); pg.wait_for_timeout(600)
    print("star drawn ->", pg.inner_text("#ansWord"))
    pg.screenshot(path=f"{out}/{tag}-8-star.png")
    print("ERRORS:", errs[:10])
    b.close()
