1. "... we want to know not just what traffic looks like now, but what it will look like by the time we reach the next stretch of road."

comment: There is no citation to support the study of this problem. Given there are multiple benchmark datasets, there should be at least 1-2 broader citations as to why CS should study this. Why does it matter that you don't get a 20-minute drive?

**Response:** We added three cited sentences after the opening example to show why this problem matters beyond one late drive. Congestion cost U.S. travelers an estimated 8.7 billion hours and \$190 billion in 2019 (Schrank et al., 2021 Urban Mobility Report), and short-term forecasts feed core transportation systems such as signal and ramp control, route guidance, and incident management (Vlahogianni et al., Transportation Research Part C, 2014). We also cite Google Maps' deployed graph-neural-network travel-time model, which reduced poor arrival-time estimates by more than 40% in cities such as Sydney (Derrow-Pinion et al., CIKM 2021), showing that better forecasts lead directly to better decisions at scale.

2. "Li et al. [5] released the METR-LA and PEMS-BAY benchmarks with DCRNN, which models traffic as diffusion on a directed road graph inside a recurrent encoder–decoder." 

Comment: What do these mean? What are the subtle differences that the related work is capturing when representing using different properties of the graph (e.g., what does gated temporal convolution capture that maybe spatial and termporal does, or adatpive adjacency matrix)?

**Response:** We rewrote Related Work around the two design choices that separate these models: how information passes between sensors (spatial) and how each sensor's history is summarized (temporal). We now explain each term: diffusion convolution (DCRNN) aggregates information from sensors several hops away in both the downstream and upstream directions, capturing how a jam spreads backward; gated temporal convolutions (STGCN) slide over short time windows while a learned gate keeps useful local patterns such as sudden speed drops, training in parallel but with a fixed window; attention (ASTGCN) recomputes sensor-to-sensor influence from the current input instead of fixing it by road distance; and the adaptive adjacency matrix (Graph WaveNet) learns connections the distance-based graph misses, such as distant sensors on the same commuting route. We then contrast these with STID, which uses no graph yet matches them, suggesting that much of their gain comes from distinguishing sensors and times rather than from the road graph itself.

3. methodology part:
comment: Is the spatial variant with LightGBM? and why LightGMB and not other classical ML?

**Response:** Yes, the spatial variant uses LightGBM: we train two LightGBM versions with identical settings, one using only each sensor's own past 12 speeds and time features and one that also receives the recent speeds of its upstream and downstream neighbors, so the difference isolates the value of spatial information without any neural network. We chose LightGBM because gradient-boosted trees are a strong, standard learner for tabular features that captures nonlinear interactions (e.g., a speed drop matters more at 8 a.m. than at 3 a.m.) and trains in minutes on our 7–17 million (sensor, time) rows, where kernel methods such as SVR become impractical. Other classical methods are not ignored: DCRNN already reports ARIMA, vector autoregression, and SVR on both datasets, so we compare against those published numbers instead of re-running them.

4. methodology part
"We evaluate the models using MAE, RMSE, and MAPE at prediction horizons of 15, 30, and
60 minutes, excluding missing targets. Neural model results will be reported as mean and standard
deviation across three random seeds"
Comment: This seems to conflict with the above dataset description, where you will predict the next hour. Either it's next hour (60 minutes) or something more granular?

**Response:** These are consistent, and we clarified the wording: every model outputs the whole next hour at once as 12 predictions spaced 5 minutes apart (5, 10, ..., 60 minutes ahead). Following prior work, we report MAE, RMSE, and MAPE on the 3rd, 6th, and 12th of these outputs (15, 30, and 60 minutes ahead) to show how accuracy decays as we predict further into the future, plus the average over all 12 steps. So 15, 30, and 60 minutes are points within the one-hour forecast, not separate prediction tasks.


5. methodology part: "We then compare errors across free-flow, congested, and congestion-transition periods and across different times and days. "
Comment: How will you define these time-periods? Are they pre-fixed? and how will this assess your second question?

**Response:** Traffic conditions are not pre-fixed clock periods; we label them from observed speeds for each sensor and target time, using a free-flow speed equal to the sensor's 85th-percentile training speed, calling a target congested below 60% of that speed and free-flow above 80%, and calling it a congestion onset (or recovery) when it is congested (or free-flow) while the last input speed was the opposite. These thresholds are set on training data only, we will check that conclusions hold for nearby values (e.g., 50–70%), and the only pre-fixed groups are calendar categories: hour of day, weekday versus weekend, and holidays. Comparing each model's error across these groups answers our second question directly, because it shows where errors concentrate (we expect onsets to be much harder than free flow) and whether graph models' advantage is concentrated in those hard cases, which an average error would hide.

6. methodology part: "We compare graph-free and graph-based models and perform a Graph WaveNet abla-
tion using the true road graph, a learned graph, a random graph, and no graph."
Comment: I'm not sure what this is looking to do exactly, is it to perform an ablation on one of the models itself? and the others are different graph-based models?

**Response:** Yes, we answer the question "does the road graph help?" at two levels, and we now state this explicitly. First, we compare different architectures (graph-free LSTM, DLinear, and STID versus graph-based DCRNN, STGCN, and Graph WaveNet), which reflects a practitioner's choice but mixes the effect of the graph with other architectural differences. Second, the ablation is within a single model, Graph WaveNet, where we keep the architecture and training fixed and change only the graph it receives (road graph only, learned graph only, both, a random graph with the same number of edges, or no graph), so if the random graph performs about as well as the road graph, the gain comes from extra model capacity rather than from the road structure.

