# Spotlight Script: When Do Graph Neural Networks Actually Help?

**Slide:** `Spotlight_redesign.pptx`, one slide that auto-advances at **2:00**
**Length:** 257 words, about **1:50** (1:52 at a calm 145 words per minute with pauses, 1:49 at 150), leaving a buffer before the 2:00 cut
**Speakers:** Speaker 1 covers the problem and the data; Speaker 2 covers the two questions and the close. One person can also read the whole script. Handing over costs 2–3 seconds, which the timestamps already include.

Bold words get stress. `[ ]` marks where on the slide the audience should look; you can't touch the computer, so point or gesture. `/` is a short pause.

---

## Speaker 1

**0:00 – 0:20 · The hook** `[left card: $190B]`

> Hi, we're Heng Sun and Yilin Xu. / Picture an easy **twenty-minute drive** where, halfway there, the road turns red. In 2019, congestion like that cost Americans **8.7 billion hours** and **190 billion dollars**. So forecasts must show where traffic is **heading**, not just where it is.

**0:20 – 0:38 · The gap** `[freeway sketch: dots and cars]`

> That's hard because jams **move**: congestion spreads **backward**, sensor by sensor. / Graph neural networks capture this by linking sensors. Yet STID, a simple model with **no graph**, matches them on average, / and averages hide what matters most: **when a jam starts**.

**0:38 – 0:59 · Data and task** `[Data & task card: tiles, feature row, then the squares]`

> We use two benchmarks, **METR-LA** in Los Angeles and **PEMS-BAY** in the Bay Area: five-minute **speeds** from over 500 sensors, plus the **time** and a **road graph** of driving distances. Each model sees the **past hour** and predicts the **next**, scored at **15, 30 and 60 minutes**, on a time-ordered split.

## Speaker 2

**1:01 – 1:24 · Q1: does the graph help?** `[Q1 card: three model rows, then the pills]`

> Question one: / **does the graph help?** We compare baselines, including LightGBM with and without neighbor speeds, against graph-free and graph-based deep models. / Then, in one model, **Graph WaveNet**, we swap **only the graph**: road, learned, both, random, or none. If a **random** graph does just as well, the road isn't what's helping.

**1:24 – 1:43 · Q2: when do models fail?** `[Q2 card: trace the curve down and back up]`

> Question two: / **when do models fail?** We label every moment as free flow, congested, or a jam's **onset** or **recovery**, relative to each sensor's own normal speed. Then we compare errors by condition, time, holiday and city, and with up to **half the sensors missing**.

**1:43 – 1:52 · Close** `[bottom banner]`

> Prior work compares models mainly by **average** error. / We reproduce them, then show **when, and why, the graph actually helps**. Thank you.

---

## If rehearsal runs long, cut these (about 10 s saved)

1. *"So forecasts must show where traffic is heading, not just where it is."* (hook)
2. *"If a random graph does just as well, the road isn't what's helping."* (Q1)

If you're still over time, slow down instead of cutting more. Rushing is what costs presentation-quality points.

## Pronunciation

| Term | Say |
|---|---|
| METR-LA | "metro L-A" |
| PEMS-BAY | "pems bay" |
| STID | "S-T-I-D" |
| LightGBM | "light G-B-M" |
| Graph WaveNet | "graph wave-net" |

## Rehearsal checklist

- Time three full run-throughs with a stopwatch. If any run goes past **1:52**, use the cuts above.
- Practise the handoff at about 1:00, so Speaker 2 starts the moment Speaker 1 finishes "time-ordered split."
- Say numbers slowly: "8.7 billion hours," "190 billion dollars," "15, 30 and 60 minutes."
- Look at the audience, not the screen. Glance at the slide only when pointing to a card.
- The slide advances at 2:00 no matter what, so make the closing line the part you never skip.
