"""Teach all the rest, then reload and check the session replays."""
import time
from playwright.sync_api import sync_playwright
def wait(pg, n, t=180):
    s = time.time()
    while time.time() - s < t:
        st = pg.evaluate("window.__omni && __omni.S ? [__omni.S.lessons.length, __omni.running, __omni.jobs.length] : null")
        if st and st[0] >= n and not st[1] and st[2] == 0: return time.time() - s
        pg.wait_for_timeout(300)
    raise Exception("timeout " + str(st))
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/opt/chs/chrome-headless-shell-linux64/chrome-headless-shell", proxy={"server": "http://127.0.0.1:44951", "bypass": "127.0.0.1,localhost"})
    pg = b.new_page(viewport={"width": 1440, "height": 900}); errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto("http://127.0.0.1:8765/index.html"); wait(pg, 3)
    pg.click("#teachRest"); print("15 lessons took", round(wait(pg, 18), 1), "s")
    h = pg.evaluate("__omni.S.history.map(x=>[x.v, Math.round(x.overall.omni*100), Math.round(x.overall.plain*100)])"); print(h)
    pg.wait_for_timeout(1500); pg.screenshot(path="/mnt/project-files/omnilearn-night/ui/shots/all-18.png", full_page=True)
    pg.reload(); pg.wait_for_selector("#resumeYes", state="visible", timeout=60000); pg.screenshot(path="/mnt/project-files/omnilearn-night/ui/shots/resume.png")
    pg.click("#resumeYes"); print("replay took", round(wait(pg, 18), 1), "s", pg.evaluate("[__omni.S.version, __omni.S.history.length, Math.round(__omni.S.history.at(-1).overall.omni*100)]"))
    pg.reload(); pg.wait_for_selector("#resumeYes", state="visible", timeout=60000); print(pg.inner_text("#resumeText"))
    pg.click("#resumeNo"); wait(pg, 3); print("fresh", pg.evaluate("[__omni.S.version, __omni.S.lessons.length]"))
    print("errors", errs); b.close()
