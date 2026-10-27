# Spotlight Script

**Slide:** Spotlight_v2.pptx (it moves on by itself at 2:00)
**Length:** 251 words, about 1:50
**Speakers:** Speaker 1 covers the problem and the data. Speaker 2 covers the method and the close.

How to use: read one line at a time and take a short breath between lines. The line in italics says where to point on the slide.

---

## Speaker 1

### 1. Hook (0:00–0:12)

*Point to: the $190B number*

Hi, we're Heng Sun and Yilin Xu.

Imagine a twenty-minute drive, and halfway there, the road turns red.

In 2019, jams like this cost Americans 190 billion dollars.

### 2. The problem (0:12–0:31)

*Point to: the freeway sketch, then the STID line*

Predicting them is hard, because jams spread backward, sensor by sensor.

Graph neural networks model this by linking nearby sensors.

But STID, a model with no graph, does just as well on average.

And averages hide what matters most: when a jam starts.

### 3. Data and task (0:31–0:50)

*Point to: Data & task (datasets, features, then the timeline)*

Our data is METR-LA from Los Angeles and PEMS-BAY from the Bay Area.

Over 500 sensors report their speed every five minutes.

We also have the time, sensor locations, and a road graph.

Each model sees the past hour and predicts the next hour.

---

## Speaker 2

### 4. Models and metrics (0:53–1:08)

*Point to: Models, then Metrics*

We compare simple baselines like LightGBM, models with no graph like STID, and graph neural networks like DCRNN and Graph WaveNet.

We score them with MAE, RMSE, and MAPE, at 15, 30, and 60 minutes ahead.

### 5. Question one (1:08–1:27)

*Point to: Q1 and the five graph options*

The first question we want to answer is that: does the road map really help?

We train Graph WaveNet with five different graphs: the real road map, a learned graph, both, a random graph, or none.

If the random graph works just as well, the road map isn't what helps.

### 6. Question two (1:27–1:43)

*Point to: the Q2 curve, tracing it down and back up*

The second question we want to answer is: when do models fail?

We label each moment as free flow, congested, a jam starting, or a jam clearing, and compare errors in each.

We also check time of day, city, and missing sensors.

### 7. Close (1:43–1:52)

*Point to: the bottom banner*

Past work mostly compares models by average error.

Our two tests show when, and why, the graph really helps.

Thank you.

---

## If you run long

Skip this line (saves about 5 seconds):

- "We also check time of day, city, and missing sensors." (part 6)

Don't cut the last line of part 5. It's the point of question one.

## How to say the names

| Written | Say |
|---|---|
| METR-LA | "metro L-A" |
| PEMS-BAY | "pems bay" |
| STID | "S-T-I-D" |
| LightGBM | "light G-B-M" |
| DCRNN | "D-C-R-N-N" |
| Graph WaveNet | "graph wave-net" |
| MAE, RMSE, MAPE | "M-A-E", "R-M-S-E", "mape" |

## Before presenting

- Time three full run-throughs. If any goes past 1:52, skip the line above.
- Practise the handoff: Speaker 2 starts right after "predicts the next hour."
- Say the numbers slowly: "190 billion dollars" and "15, 30, and 60 minutes."
- Never skip the close. The slide moves on at 2:00 no matter what.
