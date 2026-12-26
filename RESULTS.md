# Results (Dec 26, 2026, seed 0, CPU)

All numbers are accuracy on held-out test drawings of every category taught so far.
"Saved" = examples kept per category after a lesson; everything else is thrown away.

## Proof 2: 60 lessons of 5 doodle categories (300 categories), 20 saved per category

| Method | Look-alike groups, after lesson 60 | Random groups, after lesson 60 |
|---|---|---|
| Plain network (newest lesson only) | 1.2% | 1.5% |
| Plain network practising on saved drawings | 33.0% | 29.8% |
| Network trained on saved drawings only | 36.2% | 36.3% |
| Experts + router | 36.0% | 27.4% |
| **Experts + router, with "not one of mine"** | **39.9%** | 33.3% |
| Experts told the right lesson (expert accuracy within its lesson) | 82.4% | 92.5% |
| One big model retrained on all data (breaks the rules; ceiling) | 50.4% | 50.3% |
| Router picks the right lesson | 42.6% | 28.3% |

Cost per new lesson stays flat (one expert of ~17k weights and one router, fixed training steps).

### Saved drawings per category, after lesson 30 (150 categories)

| Groups | Saved | Plain practising on saved | Saved only | Experts + router, "not one of mine" | Router | Told the right lesson | Big model |
|---|---|---|---|---|---|---|---|
| Look-alike | 5 | 24.6% | 30.4% | **39.4%** | 41.9% | 83.6% | 59.2% |
| Look-alike | 20 | 42.2% | 46.5% | **52.1%** | 57.0% | 83.9% | 62.4% |
| Look-alike | 100 | 50.8% | 50.2% | **51.2%** | 54.9% | 83.6% | 59.2% |
| Random | 5 | 22.0% | **31.9%** | 31.5% | 28.3% | 91.5% | 58.9% |
| Random | 20 | 36.1% | **44.3%** | 42.6% | 39.1% | 91.6% | 59.1% |
| Random | 100 | 47.8% | **50.3%** | 47.5% | 43.8% | 91.5% | 58.9% |

The fewer drawings are saved, the bigger the lead over the plain network practising on them. The router trains for a
fixed number of steps, so 100 saved drawings did not help it more than 20 did.

## Proof 3: four skills (digits, clothing, doodles, spoken digits), 10 categories each

Average over the four skills after all four lessons:

| Saved per category | Plain | Plain practising on saved | Saved only | Experts + router | With "not one of mine" | Told the right skill | Big model | Router |
|---|---|---|---|---|---|---|---|---|
| 5 | 17.7% | 70.8% | 61.0% | 76.7% | 76.2% | 83.9% | – | 88.8% |
| 20 | 17.7% | 76.2% | 74.2% | 80.8% | 78.5% | 83.9% | 86.1% | 94.9% |
| 100 | 17.7% | 79.8% | 79.2% | 82.5% | 80.2% | 83.9% | 86.1% | 97.4% |

## Proof 1: browser demo, 8 themed lessons of 5 categories, 30 teaching drawings each, 10 saved

Node.js run of the page's own code: plain 11%, plain practising on saved 54%, experts + router 59% after all 8 lessons.
Router 66%, experts within their lesson 83%.

## What it says

- Experts never forget, and are accurate inside their lesson (82-93%). The router is the weak part.
- When lessons are easy to tell apart (four different skills, or look-alike doodle groups), the system beats
  a plain network practising on the same saved examples, and gets close to the retrain-everything ceiling on skills.
- When lessons are random mixes of doodles, telling the lesson apart is as hard as naming the drawing, and a
  network trained only on the saved examples does as well or better.
