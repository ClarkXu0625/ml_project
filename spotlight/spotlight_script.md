# Spotlight Script

**Slide:** Spotlight_v2.pptx (it moves on by itself at 2:00)
**Length:** 287 words, about 2:10. This is over the 2:00 cut, so trim before presenting.
**Speakers:** Speaker 1 covers the problem and the data. Speaker 2 covers the method and the close.

How to use: read one line at a time and take a short breath between lines. The line in italics says where to point on the slide.

---

## Speaker 1

### 1. Hook (0:00–0:14)

*Point to: the $190B number*

Hi, we're Heng Sun and Yilin Xu.

Imagine driving to Duluth on a Friday evening to have dinner with your friend, and you are halfway there, but the google map turns red. then you have to message your friend to tell them you are late.

### 2. The problem (0:14–0:33)

*Point to: the freeway sketch, then the STID line*

Predicting traffic is hard, because jams spread backward, sensor by sensor.

GNN models this by linking nearby sensors.

But STID, a model with no graph, does just as well on average.

And averages hide what matters most: when a jam starts.


### 3. Our goal (0:33–0:42)

*Point to: the bottom banner*

Past work mostly compares models by average error.

We want to show when, and why, the graph really helps.


### 4. Data and task (0:42–1:02)

*Point to: Data & task (datasets, features, then the timeline)*

Our data is METRo-LA from Los Angeles and PEMS-BAY from the Bay Area.

Over 500 sensors report their speed every five minutes.

We also have the time, sensor locations, and a road graph.

Each model sees the past hour and predicts the next hour.

---

## Speaker 2

### 5. Models and metrics (1:04–1:25)

*Point to: Models, then Metrics*

We compare simple baselines like LightGBM, models with no graph like STID, and graph neural networks like DCRNN and Graph WaveNet.

We score them with (mean absollute error) MAE, (Root Mean Square Error) RMSE, and (Mean Absolute Percentage Error) MAPE, at 15, 30, and 60 minutes ahead.



### 6. Question one (1:25–1:47)

*Point to: Q1 and the five graph options*

The first question we want to answer is that: does the road map really help?

We will train Graph WaveNet with five different graphs: the real road map, a learned graph, both, a random graph, or none.

If the random graph works just as well, the road map isn't what helps.

### 7. Question two (1:47–2:02)

*Point to: the Q2 curve, tracing it down and back up*

The second question we want to answer is: when do models fail?

We will label each moment as free flow, congested, a jam starting, or a jam clearing, and compare errors in each.

### 8. Close (2:02–2:12)

*Look at the audience, not the slide*

Together, these two questions will show whether the graph helps when it matters most: before the map turns red.

Thank you.

---

## If you run long

Skip this line (saves about 5 seconds):

- "We also check time of day, city, and missing sensors." (part 7)

Don't cut the last line of part 6. It's the point of question one.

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
