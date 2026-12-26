# omnilearn app (interface)

A single page that runs the real engine in the browser. Open `app/index.html` through any static server
(`cd app && python3 -m http.server 8765`, then http://127.0.0.1:8765/index.html). No build step.

## What you can do
- **Draw** on the pad. Every few strokes the drawing goes through the frozen base and expansion, and the page shows
  the readout live: which lesson it thinks (bars in each lesson's colour), then which thing in that lesson, and the
  answer. The plain network (an ordinary network retrained on each lesson) answers the same drawing beside it.
- **Quiz me** shows a held-out Quick, Draw! drawing it has never seen and scores both systems.
- **Teach** any of the 18 lessons from the shelf, in any order, or **Teach all the rest**.
- **Correct it**: when an answer is wrong, "No, it's…" teaches that one drawing (plus seven gentle variations) as a known
  thing, or as something new.
- **Make your own lesson**: name up to five things, draw each a few times, teach them in one step.
- **Look inside** a taught lesson and **forget** one thing exactly (subtracted from memory; nothing else moves).
- **What it still remembers**: live quiz accuracy after every version, a line chart (omnilearn vs plain) and two
  per-lesson heat maps.
- **Versions**: every change is a version, with what it saw and kept and how long it took.
- The session is saved in the browser (localStorage) as a log of changes and replayed on reload.

## Files
| File | Role |
|---|---|
| `index.html`, `style.css` | Markup and styles. Fixed text lives in the HTML. |
| `app.js` | The page: drawing pad, trace, shelf, charts, versions, sheets. |
| `host.js` | Starts two Web Workers built as a blob (engine.js + core.js): a teacher that learns and answers drawings, and an examiner that repeats every change and runs the quiz for the charts. Falls back to one worker, then to the page. `?noworker` forces the page fallback (local testing). |
| `core.js` | App layer over the engine: quiz history after each change (answering head and closed-form memory), numbers kept, own-lesson and correction teaching, exact forgetting of own drawings. |
| `engine.js` | The engine, owned by the integrator; used as-is. |
| `app_data.js` | Base weights, features and images (built by `export_app.py`). Loaded with `fetch` so the page can show download progress. |
| `ui-test/flow.py` | End-to-end check in headless Chrome: opening, drawing with real pointer moves, correction, quiz, teaching, forgetting, own lesson. `python3 ui-test/flow.py [url] [outdir] [width] [height]` |

## Engine interface the page uses
`OmniEngine.load(data)` and on the result: `teachPack(i)`, `teach(name, items, opts)`, `predict(f, top)`,
`lessonScores(f)`, `plainPredict(f, top)`, `quiz()`, `forget(label, feats)`, `forgetPackLabel(label)`, `reset()`,
`features(px)`, `rasterize(strokes)`, `drawingFeatures(strokes, variations)`, `expand(f)`, `packs`, `lessons()`,
`classes()`, `stats()`, `D`, `lambda`. A new engine with the same calls drops in by replacing `engine.js`.

## Opening speed
The page teaches Farm animals first and is ready to answer about 2 seconds after the data arrives (headless Chrome,
local server). The other two opening lessons, "Teach all the rest" and a resumed session learn in the background and
wait while someone is drawing, so answers come first. The quiz for each version runs on the examiner worker, so it
never delays an answer; the charts show "Measuring" until it lands. `ui-test/speed.py` measures this.

## What is worked out ahead of time
Only the frozen base network and its 128 numbers for each built-in drawing (in `app_data.js`). Every lesson's
summaries and expert, own drawings, corrections, the plain network and all quiz scores train in the browser.
The page says this in its "How it works" section.

## Trace panels
The pipeline shows what really answers: the frozen base (128 numbers for this drawing), the summaries (one cell per
thing, in its lesson's colour, lit by how well this drawing matches) and the experts (one block per lesson, frozen,
lit by the share of belief on that lesson). The closed-form memory runs beside it and its answer is shown as a
comparison line; the chart draws it as a dotted line. "Numbers kept" counts the summaries' stored numbers plus the
experts' weights; the memory figure divides that by 128 numbers per drawing to give drawings' worth per thing.

## Corrections
A correction of a thing it already knows is taught under a private lesson name (`~fix~label`) and filtered out of the
lessons and quiz, so it adds to that thing's summary without replacing its lesson's expert.

## Design
Each lesson owns one flat colour, used everywhere it appears: shelf tile, readout row, answer, chart marker, heat map
row and version. Type: Archivo (wide, for names and numbers) and Instrument Sans (text). Light and dark themes,
phone layout below 720 px, reduced motion respected.

## The long tests

Below "What it still remembers", the page shows the overnight runs that are too long for a browser, read from `results.json` in the app folder (the integrator's results file, same shape). Swap that file to update the section; the page renders whatever it holds and hides the section if the file is missing.

- 60 lessons, 300 kinds of doodle: one line per system (omnilearn, closed-form memory, old system, saved-only, plain + saved, plain), look-alike or random grouping toggle, and a tick at lesson 60 for retraining on everything.
- Four very different skills: overall bars per system and per-skill omnilearn vs retraining on everything.

## The fair rival

Beside omnilearn the page runs two ordinary networks live: the **network with saved drawings** (the engine's `replayPredict`, keeps 93 saved drawings per thing (the same number of stored numbers) and practises on them with every lesson, about the same memory as omnilearn's summaries and experts, see `stats().omniDrawingsWorth` and `replayKeptDrawings`) and the **ordinary network** (keeps nothing). Both answer every drawing next to omnilearn's answer, both are scored in the quiz tally, versions, lesson tiles and the "What it still remembers" figures and chart, and the second heat map switches between them. The saved session key moved to `omnilearn.session.v2` because the base changed.

The 60-lesson chart draws retraining on everything as a line with markers at lessons 30 and 60 and the same-memory network as points at 30 and 60, from `results.json`.
