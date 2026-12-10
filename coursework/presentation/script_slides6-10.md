# Speaker script, slides 6–10 (Yilin)

Target: about 3.8–3.9 minutes at a relaxed pace (≈ 135 words per minute), just under the 4-minute limit.
The "If asked" lines are for Q&A only; don't read them out. Pause briefly before each number.

---

## Slide 6 — Graph WaveNet wins; a graph-free MLP is close behind (~55 s)

Thanks, Heng. Let's start with Q1: does a graph model beat a graph-free one?
The bars show test error in miles per hour, so shorter is better.
Amber bars are graph models, teal bars are graph-free.
Graph WaveNet, using the road graph plus a learned one, is best on both datasets.
But look at second place: STID, which uses no graph at all.
On average error, it edges out DCRNN and clearly beats STGCN.
Graph WaveNet's lead over it is 2.9 percent on METR-LA, which is significant, and only 0.6 percent on PEMS-BAY, which is not.
Why is the gap bigger in Los Angeles? Partly because it has twice the congestion: 11 percent of test targets against 5. And congestion is where the graph helps.

> If asked: axes don't start at zero. Left off the chart: historical average (4.19 / 2.63), last value, LightGBM without neighbours, DLinear. DCRNN beats STID on METR-LA at 15 minutes, on RMSE, and in congestion (6.1%); STID wins on overall MAE (3.11 vs 3.14). 3 seeds each; seed s.d. below 0.04 mph.

## Slide 7 — Even a random graph gives most of the gain (~70 s)

Q2: where does that gain come from? We kept Graph WaveNet fixed and swapped only the graph it reads.
"None" switches the graph off, so each sensor is forecast from its own past only.
"Identity" keeps all the graph layers, so the model is as big as the road model, but every sensor is linked only to itself.
They score the same, so a bigger model alone does not help. The gain comes from reading other sensors.
"Random" spreads as many links as the road graph, with the same weights, between random pairs of sensors.
"Road" uses the real freeway connections, and "Learned" lets the model find its own links.
Random already gets 85 percent of the road graph's gain on METR-LA, and all of it on PEMS-BAY.
So the real road layout adds about 2 percent on METR-LA, and nothing on PEMS-BAY.
The learned graph does slightly better than road, and road plus learned is best.

> If asked: "None" has 69K parameters, identity and road 110K. Road beats random by 6.4% in METR-LA congestion; in PEMS-BAY congestion random is 1.1% better (bootstrap CI excludes zero, Wilcoxon p = 0.67). Learned is 1.9% worse than road in METR-LA congestion. Only 10% / 7% of the learned graph's strongest links are road edges (chance 4% / 2%); on METR-LA this varies a lot by seed (1–14%). The learned graph's node vectors also tell GWN which sensor it is, which may explain part of its lead. Identity is 0.2–0.3% better than none, hence "≈".

## Slide 8 — The graph pays off in congestion, not in free flow (~40 s)

Q3: when does the graph pay off? Here we split the errors by traffic state.
Congested means below 60 percent of a sensor's usual free-flow speed.
Amber bars, below zero, mean Graph WaveNet beats STID; teal bars mean STID is better.
In congestion it is much better: 13.6 percent lower error on METR-LA, and 4.5 percent on PEMS-BAY.
In free flow, STID is as good or slightly better.
Congestion is rare, so overall the two trade off, and the gap is small.

> If asked: free flow = above 80% of free-flow speed, which is the 85th percentile of the sensor's training speeds. All congested differences are significant (day-level bootstrap). The report writes the free-flow gap as "STID 3.3% lower"; +3.4% here is the same gap measured relative to STID.

## Slide 9 — Mask training rescues outages; neighbours help most (~50 s)

The second part of Q3 is sensor failure.
On the left, we switch off a share of PEMS-BAY sensors for the whole input hour.
Graph WaveNet trained on clean data climbs steeply: with half the sensors off, it is worse than the historical average, the dotted red line.
We retrain it with simulated outages, which we call mask training. Now the error at 50 percent drops from 3.39 to 1.91, with no cost on clean data.
The chart on the right shows what the model needs to fall back on, on both datasets.
Every graph, even a random one, recovers well, and so does STID, which knows which sensor it is.
The identity model has neither, and it ends above the historical average.

> If asked: PEMS-BAY training data is only 0.003% missing, so clean-trained models never learned to handle gaps. On METR-LA (8% missing), clean-trained GWN stays just below the historical average (4.05 vs 4.19). "No cost on clean data" is for GWN road + learned (1.553 → 1.550); mask-trained STID gets 0.9% worse on PEMS-BAY. Identity is below the historical average at low outage rates. On METR-LA, road beats random (3.27 vs 3.44); on PEMS-BAY random 2.02 vs road 2.06; road + learned is best on both. Masks were drawn at rates up to 50% during training. Mask training also pulls the learned graph toward the road graph (top-edge overlap 10% → 21% on METR-LA, 7% → 16% on PEMS-BAY).

## Slide 10 — Takeaways (~25 s)

To sum up: Graph WaveNet wins, but narrowly.
Its gain comes from reading other sensors, not from the exact road layout.
And it pays off in congestion and under outages; on roads that rarely congest, a graph-free model is enough.
Thank you, we're happy to take questions.

> If asked: In our runs STID trained about 7–12 times faster than Graph WaveNet (early stopping included) and needs no road graph; parameter counts are similar (119K vs 131K on METR-LA).
