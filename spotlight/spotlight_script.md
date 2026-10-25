# Spotlight Script: When Do Graph Neural Networks Actually Help?

**Slide:** `Spotlight_v2.pptx`, one slide that auto-advances at **2:00** (the script for the earlier slide is in `spotlight_script_v1.md`)
**Length:** 252 words, about **1:50** (1:50 at a calm 145 words per minute with pauses, 1:47 at 150), leaving a buffer before the 2:00 cut
**Speakers:** Speaker 1 covers the problem and the data; Speaker 2 covers the method and the close. One person can also read the whole script. Handing over costs 2–3 seconds, which the timestamps already include.

Bold words get stress. `[ ]` marks where on the slide the audience should look; you can't touch the computer, so point or gesture. `/` is a short pause. The talk follows the slide from the top left to the bottom banner.

---

## Speaker 1

**0:00 – 0:16 · The hook** `[Why it matters: $190B]`

> Hi, we're Heng Sun and Yilin Xu. / Picture an easy **twenty-minute drive** where, halfway there, the road turns red. Congestion like that cost Americans **190 billion dollars** in 2019. We want to forecast it **before** it happens.

**0:16 – 0:34 · The gap** `[freeway sketch, then the STID line above it]`

> Forecasting is hard because jams **move**: congestion spreads **backward**, sensor by sensor. / Graph neural networks capture this by linking sensors. Yet STID, a model with **no graph**, matches them on average, / and averages hide what matters most: **when a jam starts**.

**0:34 – 0:52 · Data and task** `[Data & task: dataset cards, feature row, then the timeline]`

> We use two benchmarks, **METR-LA** in Los Angeles and **PEMS-BAY** in the Bay Area: five-minute **speeds** from over 500 sensors, plus the **time**, their **locations**, and a **road graph**. Each model sees the **past hour** and predicts the **next**, on a time-ordered split.

## Speaker 2

**0:54 – 1:11 · Models and metrics** `[Method card: Models column, then Metrics]`

> We compare three groups: **baselines** like LightGBM, with and without neighbor speeds; **graph-free** models like STID; and **graph neural networks** like DCRNN and Graph WaveNet. / We score them with **MAE, RMSE and MAPE** at **15, 30 and 60 minutes**.

**1:11 – 1:24 · Q1: does the graph help?** `[Evaluation: Q1 and its pills]`

> Question one: / **does the graph help?** Inside Graph WaveNet, we swap **only the graph**: road, learned, both, random, or none. If **random** does just as well, the road isn't what's helping.

**1:24 – 1:40 · Q2: when do models fail?** `[Evaluation: Q2, trace the curve down and back up]`

> Question two: / **when do models fail?** We label each moment as free flow, congested, or a jam's **onset** or **recovery**, relative to each sensor's normal speed, and compare errors across these, plus time, city, and **missing sensors**.

**1:40 – 1:50 · Close** `[bottom banner]`

> Prior work compares models mainly by **average** error. / We add these two tests to show **when, and why, the graph actually helps**. Thank you.

---

## If rehearsal runs long, cut these (about 8 s saved)

1. *"We want to forecast it before it happens."* (hook)
2. *"If random does just as well, the road isn't what's helping."* (Q1)

If you're still over time, slow down instead of cutting more. Rushing is what costs presentation-quality points.

## Pronunciation

| Term | Say |
|---|---|
| METR-LA | "metro L-A" |
| PEMS-BAY | "pems bay" |
| STID | "S-T-I-D" |
| LightGBM | "light G-B-M" |
| DCRNN | "D-C-R-N-N" |
| Graph WaveNet | "graph wave-net" |
| MAE / RMSE / MAPE | "M-A-E", "R-M-S-E", "mape" |

## Rehearsal checklist

- Time three full run-throughs with a stopwatch. If any run goes past **1:52**, use the cuts above.
- Practise the handoff at about 0:52, so Speaker 2 starts the moment Speaker 1 finishes "time-ordered split."
- Say numbers slowly: "190 billion dollars," "15, 30 and 60 minutes."
- Look at the audience, not the screen. Glance at the slide only when pointing to a section.
- The slide advances at 2:00 no matter what, so make the closing line the part you never skip.
