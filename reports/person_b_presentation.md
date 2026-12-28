# Person B: Presentation and Report Guide

This guide is for a presenter who is new to the project. It covers only EDA,
clustering, anomaly detection, the cluster feature, classification, sub-meter
regression, the Gradio app, and deployment. The measurements below come from
the saved project outputs linked in each section. Test results are kept
separate from training and cross-validation results.

## The project in five sentences

1. This project studies household electricity readings from the UCI Individual
   Household Electric Power Consumption dataset, collected from December 2006
   through November 2010.
2. The minute readings are cleaned and summarized into hourly energy values,
   while gaps and incomplete hours are kept explicit.
3. The wider project forecasts the next 24 hours, and this presentation
   focuses on understanding the data, grouping similar days, finding unusual
   days, classifying hourly use, and estimating three sub-meters.
4. To avoid looking into the future, test forecasts start on 1 June 2010 and
   model choices use earlier time-ordered cross-validation only.
5. A Gradio app uses saved models and prepared files to make live predictions
   without downloading the source dataset or training models at startup.

## Topic guide

### 1. Exploratory data analysis (EDA)

- **What it is:** EDA is a set of checks and pictures that help us understand
  the data before interpreting model results.
- **Why we did it:** Electricity readings can be missing, unevenly recorded,
  or have unusual spikes. We needed to see the daily and seasonal patterns and
  know which hours were safe to use.
- **How it works:** The pipeline turns question marks into missing values,
  parses the timestamps, builds hourly energy only from valid readings, and
  marks incomplete hours and days. The EDA used for modeling decisions excludes
  dates from 1 June 2010 onward. Rolling features use partial prior windows
  with minimum-history rules rather than requiring every past hour.
- **Real result:** The saved quality summary has 2,075,259 minute rows and
  155,874 question-mark values. It records no missing timestamp minutes in the
  date range. There are 34,589 hourly bins and 34,085 valid hourly targets.
  Using the relaxed rolling-window requirements raised rows with all features
  available from 23,146 to 32,785. On complete training days, mean daily
  energy was 25.14 kWh on weekdays and 30.03 kWh on weekends. Average daily
  energy by month of year ranged from 13.18 kWh in August to 35.66 kWh in
  December; these are descriptive training-period averages, not causal
  seasonal effects.
- **Figure to show:** [Weekday versus weekend hourly profile](./figures/phase1_weekday_weekend_profile.png)
  first, then [monthly consumption](./figures/phase1_monthly_consumption.png)
  and, if asked about data quality, [missingness](./figures/phase1_missingness.png).
  The [correlation heatmap](./figures/phase1_correlation_heatmap.png) is also
  saved.
- **Limitation:** Averages hide household changes over time. Missing or
  incomplete hours reduce the usable sample, and the final months in the data
  are not equally represented. A pattern in these charts is an association,
  not proof of its cause.

Evidence: [quality summary](../data/processed/quality_summary.csv),
[feature availability](../data/processed/feature_missingness.csv), and
[daily energy](../data/processed/daily_energy.csv).

### 2. Day-type clustering

- **What it is:** Clustering groups complete days with similar 24-hour energy
  curves without being given weekday, weekend, or season labels.
- **Why we did it:** A household can have different daily-use patterns. A
  previous day's group can also be tested as an extra forecast feature.
- **How it works:** We compared K-means and hierarchical clustering, tested
  two, three, and four groups, and tried raw-energy curves as well as
  daily-normalized curves. Scaling and clustering were fit on complete days
  before the test cutoff. Incomplete days were excluded from fitting; later
  complete days were assigned using the training-fitted model.
- **Real result:** The selected option is two K-means groups on raw
  magnitude curves. Its silhouette score is 0.201 and its Davies-Bouldin score
  is 2.049; the weak silhouette means the groups overlap and should not be
  treated as sharply separated kinds of day. The higher-use group has 433
  training days and averages 36.56 kWh/day. The lower-use group has 761
  training days and averages 20.77 kWh/day. Both average curves have their
  largest mean hour in the evening. The higher-use group contains 43.65%
  weekend days, compared with 18.53% for the lower-use group, but the groups
  are not simply weekend and weekday labels.
- **Figure to show:** [Average cluster curves](./figures/phase2_cluster_average_curves.png)
  with the [calendar-share comparison](./figures/phase2_cluster_calendar_share_comparison.png).
- **Limitation:** The silhouette score is modest, and the two groups mostly
  describe differences in total use. A cluster is a model-created summary,
  not a known household category.

Evidence: [cluster selection metrics](../data/processed/day_cluster_selection_metrics.csv),
[cluster descriptions](../data/processed/day_cluster_descriptions.csv), and
[calendar shares](../data/processed/day_cluster_calendar_shares.csv).

### 3. Abnormal-day detection

- **What it is:** Anomaly detection flags daily curves that look unusual
  compared with other days. A flag is a prompt to inspect a day, not a confirmed
  fault.
- **Why we did it:** Unusual consumption days may matter for planning, but we
  do not have verified labels that say which days are actual faults.
- **How it works:** We compared DBSCAN with Isolation Forest. DBSCAN uses a
  14-component PCA representation that retains 90.99% of training variance,
  with `eps=4.4202` and `min_samples=10`. This setting flags 59 of 1,194
  complete training days (4.94%). Isolation Forest uses 300 trees and its
  saved `auto` contamination setting. Both detectors are fit on training days;
  later complete days are passed to those saved training fits.
- **Real result:** After the test cutoff, DBSCAN flagged 4 of 164 complete
  days and Isolation Forest flagged 8. They both flagged 4 days; their overall
  label agreement was 97.56%, while the Jaccard overlap of their flagged sets
  was 0.50. The high agreement is mostly because both methods leave most days
  unflagged. For example, 2010-10-31 was flagged by both; 2010-10-18 was
  flagged only by Isolation Forest.
- **Figure to show:** [Test-period flag counts](./figures/phase2_anomaly_flag_counts.png)
  and [abnormal-day examples](./figures/phase2_abnormal_day_examples.png).
- **Limitation:** Without ground-truth fault labels, we cannot calculate
  accuracy or say that a flagged day is truly abnormal. The two methods also
  disagree on some days.

Evidence: [detector comparison](../data/processed/anomaly_detector_comparison.csv),
[DBSCAN settings tested](../data/processed/dbscan_parameter_sweep.csv), and
[example days](../data/processed/abnormal_day_examples.csv).

### 4. The previous-day cluster feature

- **What it is:** This feature tells a supervised model which of the selected
  day-use groups the previous complete day belonged to.
- **Why we tried it:** Yesterday's overall pattern might help describe the
  household's current operating pattern. It is an experiment, not an
  assumption that clustering must help.
- **How it works:** For each forecast origin, we use only the cluster of the
  previous complete calendar day. If that day is missing or incomplete, the
  value is `unknown`. Each time-series fold refits its scaler and clustering
  model using only that fold's training days.
- **Real result:** The effect was small and mixed. For LightGBM forecasting,
  cross-validation MAE was 0.4912 kWh without the feature and 0.4915 kWh with
  it, so CV preferred no cluster feature. For LightGBM classification, CV
  macro-F1 was 0.5003 without and 0.5006 with it. For Random Forest
  sub-meter regression, CV mean MAE was 171.03 Wh without and 171.17 Wh with
  it, so CV preferred no cluster feature. The final choices follow
  cross-validation, not whichever test number happens to look better.
- **Figure to show:** Open the app's **Model comparison** tab and compare the
  variants. There is no separate saved PNG dedicated to the cluster-feature
  ablation; the CV values are also recorded in
  [model selection results](../data/processed/phase3_model_selection.csv).
- **Limitation:** The clusters are weakly separated, and small changes in
  scores do not establish that the feature will help on future households or
  later time periods.

### 5. Hourly-use classification

- **What it is:** Classification assigns every forecast hour to Low, Medium,
  High, or Peak energy use.
- **Why we did it:** A household or planner may want an understandable
  description of the expected level in addition to a kWh value.
- **How it works:** We compare Random Forest and LightGBM. The level cutoffs
  are learned from training targets only. Model selection uses three
  time-ordered CV folds, and the held-out test period starts on 1 June 2010.
- **Real result:** CV selected LightGBM with the previous-day cluster
  feature, with macro-F1 0.5006 in CV. On all 3,936 test hours, its macro-F1
  was 0.4914. On the 3,722 test hours shared with the same-hour-last-week
  baseline, LightGBM macro-F1 was 0.4959 versus 0.4041 for the baseline. For
  the selected test model, recall was 0.68 for Low and 0.34 for High; the High
  class is harder to identify.
- **Figure to show:** [Classification confusion matrix](./figures/phase3_classification_confusion_matrix.png).
- **Limitation:** Macro-F1 is about 0.49, so many hours are still assigned to
  the wrong level. The class cutoffs are data-derived, not universal
  definitions of what counts as a peak.

Evidence: [classification metrics](../data/processed/phase3_classification_metrics.csv),
[per-class results](../data/processed/phase3_classification_per_class.csv), and
[training-fitted level thresholds](../data/processed/phase3_classification_level_thresholds.csv).

### 6. Sub-meter regression

- **What it is:** Multi-output regression estimates hourly Wh for three
  measured circuits: kitchen, laundry, and water heater / air conditioning.
- **Why we did it:** The total household forecast does not show which
  measured circuits may contribute to the use.
- **How it works:** We compare Ridge and Random Forest. The selected Random
  Forest has 100 trees and maximum depth 10, with no cluster feature. At
  display time, negative estimates are clipped to zero; if the three
  estimates exceed the total forecast, they are scaled proportionally.
  **Other** is the remaining amount, so the four displayed shares add to the
  nonnegative forecast.
- **Real result:** CV selected Random Forest without the cluster feature,
  with mean MAE 171.03 Wh. On the 3,936 test hours, meter MAEs were 91.70 Wh
  for kitchen, 75.94 Wh for laundry, and 259.19 Wh for water heater / AC. On
  the 3,722 paired baseline hours, model-versus-weekly-baseline MAE was
  90.22 versus 90.03 Wh for kitchen, 74.56 versus 81.54 Wh for laundry, and
  256.56 versus 310.43 Wh for water heater / AC. The meter-2 R2 is -0.0269,
  which means it does not beat predicting the test-set mean on that score.
- **Figure to show:** [Sub-meter MAE comparison](./figures/phase3_submeter_mae.png).
  The app also shows the daily percentage share chart with all four
  categories, including Other.
- **Limitation:** The meter outputs are estimates, and performance differs
  by circuit. Meter 1 is slightly worse than the weekly baseline on paired
  MAE, and meter 2 has negative R2. The allocation rule makes the displayed
  shares add up; it does not make the circuit predictions more accurate.

Evidence: [sub-meter metrics](../data/processed/phase3_submeter_metrics.csv)
and [saved test predictions](../data/processed/phase3_submeter_test_predictions.csv).

### 7. Gradio app and deployment

- **What it is:** The app is a small interactive page for forecasts, levels,
  sub-meter shares, day types, unusual days, and comparisons.
- **Why we made it:** It lets a reviewer select a date and model and see
  outputs without running the training pipeline.
- **How it works:** It loads saved model files and processed CSVs at startup.
  When a date is selected, it uses only earlier history plus known calendar
  values. The forecast chart and hourly tables show hour-only times and
  two decimal places. The daily sub-meter chart shows percentage shares for Kitchen,
  Laundry, Water heater / AC, and Other.
- **Real result:** The app was started from a clean temporary snapshot
  containing 25 files (83,962,362 bytes); its `/` and `/config` pages returned
  HTTP 200. Its runtime configuration showed the live-forecast intro and the
  Ridge, LightGBM, and Random Forest labels. This was a local smoke test, not
  a published Space test.
- **Figure to show:** Demonstrate the app's **24-hour forecast** tab and its
  **Model comparison** tab live. There is no saved app screenshot.
- **Limitation:** Local startup does not prove that the hosted Space will
  deploy identically. The snapshot test used the local `.venv`; the hosted
  Space has not been published or tested.

Deployment evidence and instructions: [clean snapshot builder](../scripts/prepare_space_snapshot.py),
[Space-specific dependencies](../requirements-space.txt), and
[publishing steps](../README.md). The builder includes only app runtime files
and excludes Git history, `.venv`, raw data, notebooks, tests, and reports.
Publishing uses `hf upload --repo-type=space`; it does not push the GitHub
branch or rewrite its history.

## Short glossary

- **Lag:** A value from an earlier hour or day, used as a model input.
- **Cross-validation (CV):** Repeated checks on earlier time periods used to
  compare model choices before the final test.
- **Leakage:** Accidentally giving a model information from the future or from
  the held-out test period.
- **MAE:** Mean absolute error; the average size of prediction mistakes in the
  target's units. Lower is better.
- **R2:** A score comparing errors with a mean-value reference. It can be
  negative when predictions are worse than that reference.
- **Macro-F1:** The average F1 score across classes, giving each class equal
  weight. Higher is better.
- **Silhouette:** A score describing how separated and compact clusters are.
  Higher is generally better; a low value suggests overlap.
- **DBSCAN:** A clustering method that finds dense groups and labels points
  outside those groups as noise.
- **Isolation Forest:** A tree-based method that flags observations that are
  easier to isolate from the rest.
- **Quantile:** A cut point in a value distribution. The 10th and 90th
  quantiles are used here to form an uncertainty interval.

## Slide plan and speaking script (about 7 minutes)

### Slide 1 - Goal and my part (0:30)

**On the slide**

- Household electricity use, minute readings to hourly values.
- My topics: EDA, day patterns, anomalies, cluster feature, classification,
  sub-meters, and the demo app.

**Say**

> We are studying household electricity use from the UCI individual
> household dataset. My part explains how we explored and grouped the daily
> patterns, looked for unusual days, classified hourly use, estimated the
> measured circuits, and built the demo app. The important rule is that test
> data must not help us choose the models.

### Slide 2 - What the data looks like (0:45)

**On the slide**

- 2,075,259 minute rows; 155,874 question-mark values.
- 34,085 valid hourly targets.
- Show weekday/weekend and monthly plots.

**Say**

> The source has more than two million minute records. Some measurements were
> question marks, so we treated them as missing instead of pretending they
> were zero. We built hourly targets only when the hour had enough valid
> readings, and kept incomplete hours visible as missing. In the complete
> training days, weekend energy averaged 30.03 kilowatt-hours per day and
> weekday energy averaged 25.14. The monthly plot also shows that the
> training-period averages vary across the year, but this is descriptive and
> does not prove why the household used more or less power.

### Slide 3 - Grouping daily curves (0:45)

**On the slide**

- K-means and hierarchical methods; two, three, and four groups.
- Selected: two magnitude-based K-means groups.
- Show cluster average curves and calendar shares.

**Say**

> For each complete day, we make a curve with 24 hourly values. We compared
> two clustering methods, several group counts, and both raw curves and
> normalized shapes. The selected two-group K-means solution has a higher-use
> group averaging 36.56 kilowatt-hours and a lower-use group averaging 20.77.
> Its silhouette is 0.20, which is not strong separation. I call the groups
> higher use and lower use because that is what their averages show, not
> because they are confirmed household day types.

### Slide 4 - Looking for unusual days (0:40)

**On the slide**

- DBSCAN flags 4 of 164 post-cutoff complete days.
- Isolation Forest flags 8; 4 days are flagged by both.
- Show flag counts and example days.

**Say**

> An anomaly flag only says a day looks unusual to that detector. DBSCAN was
> tuned on training days to flag about five percent, and the saved setting
> flags 4.94 percent of those days. On the later complete days, DBSCAN flags
> four and Isolation Forest flags eight. Four overlap. We do not call these
> correct detections because we do not have ground-truth fault labels. For
> example, both methods flag October 31, 2010, while Isolation Forest alone
> flags October 18.

### Slide 5 - Did yesterday's group help? (0:45)

**On the slide**

- Feature: cluster of the previous complete day.
- Refit clustering inside each training fold.
- Results were small and mixed.

**Say**

> We tested whether yesterday's cluster gives the supervised models useful
> context. The app and training pipeline use only the previous complete day;
> if it is incomplete, its value is unknown. We also refit the scaler and
> cluster model inside each time-series fold. The results are close: the
> LightGBM forecast CV MAE was 0.4912 without the cluster and 0.4915 with it.
> Classification changed slightly in the other direction, while the
> sub-meter CV MAE slightly favored no cluster. So the cluster is a testable
> feature, not a guaranteed improvement.

### Slide 6 - Hourly level classification (0:45)

**On the slide**

- Levels: Low, Medium, High, Peak.
- Selected LightGBM with cluster by CV.
- Test macro-F1 0.4914; paired baseline macro-F1 0.4041.

**Say**

> The classifier turns each hour into one of four energy levels. We compare
> Random Forest and LightGBM, and choose using earlier time-ordered
> cross-validation. LightGBM with the cluster feature was selected. Its test
> macro-F1 is 0.4914 across 3,936 hours. On the 3,722 hours shared with the
> weekly baseline, its macro-F1 is 0.4959 compared with 0.4041 for the
> baseline. The confusion matrix shows that High is more difficult than Low:
> High recall is 0.34 while Low recall is 0.68.

### Slide 7 - Estimating the three sub-meters (0:45)

**On the slide**

- Kitchen, laundry, water heater / AC.
- Selected Random Forest without cluster by CV.
- Show sub-meter MAE figure; explain Other.

**Say**

> The sub-meter models estimate watt-hours for the kitchen, laundry, and
> water heater or air-conditioning circuit. Random Forest without the
> cluster was selected by cross-validation. Its test MAEs are 91.70, 75.94,
> and 259.19 watt-hours for the three meters. Meter two has a slightly
> negative R2, so it does not beat the test mean on that score. In the app,
> negative estimates are clipped and overlarge totals are scaled; Other is
> the remaining amount. This makes the displayed shares add to the forecast,
> but it is a display reconciliation, not extra model accuracy.

### Slide 8 - Live demo (1:15)

**On the slide**

- Open the 24-hour forecast tab.
- Select 2010-06-01.
- Switch Ridge and LightGBM; show the interval only for LightGBM.
- Point out hourly levels and the daily percentage share chart.
- Open Day types, Abnormal days, and Model comparison.

**Say**

> I will choose June 1, 2010, and let the app make a live forecast from the
> saved models. The chart compares actual values, when available, with the
> prediction. LightGBM has a saved 10-to-90 percent interval; Ridge does not,
> so the app does not show an interval for Ridge. The times are shown by
> hour, and the tables use two decimal places. The sub-meter chart summarizes
> the day's estimated share for Kitchen, Laundry, Water heater or AC, and
> Other. I can then open the day-type and anomaly views and the comparison
> tab. The app loads saved files only; it does not download the source data
> or retrain models when it starts.

### Slide 9 - Deployment and honest limits (0:50)

**On the slide**

- Clean 25-file snapshot: 83,962,362 bytes.
- Upload with `hf upload --repo-type=space`.
- No hosted Space test yet.

**Say**

> For deployment, a helper creates a clean folder with only the files the app
> needs: its code, source modules, selected processed CSVs, saved models,
> Space README, and app requirements. The measured snapshot contains 25 files
> and excludes raw data, notebooks, the virtual environment, and Git
> history. We use the Hugging Face upload command on that folder, rather
> than pushing the GitHub branch. We have started the app successfully from
> a clean local snapshot, but we have not published or tested the hosted
> Space. Our main limitations are moderate classification performance,
> imperfect sub-meter estimates, weakly separated clusters, and anomaly
> flags without verified fault labels.

## 15 likely jury questions

1. **Why do you use hourly energy instead of minute-level forecasts?**
   The project target is hourly kWh for the next 24 hours, which is easier to
   use for daily production planning than minute-by-minute predictions.
2. **Why exclude incomplete hours and days?**
   A partial hour or day can make totals and daily curves misleading. We keep
   those periods marked as incomplete instead of filling them as if observed.
3. **What does the test cutoff mean?**
   Model choices use earlier data. The held-out test origins start on
   1 June 2010 and are used for final evaluation.
4. **How did you avoid leakage in clustering?**
   Scalers and clusterers are fit on training days only and refit within each
   CV fold. Later days are assigned with the training-fitted objects.
5. **Why choose two clusters if the silhouette is low?**
   Two magnitude groups were the most useful simple summary and had the
   highest saved silhouette among the tested candidates, but 0.201 is weak.
   We describe them as higher and lower use, not as definitive day types.
6. **Are the clusters just weekdays and weekends?**
   No. The higher-use cluster has more weekend days, but both groups contain
   weekdays and weekends and appear across the calendar.
7. **Does an anomaly flag prove a fault?**
   No. We have no verified fault labels. It only identifies a day worth
   checking.
8. **Why use both DBSCAN and Isolation Forest?**
   They detect different kinds of unusual observations, so comparing them
   shows whether a flag is shared or method-specific.
9. **Why is DBSCAN configured with PCA and these parameters?**
   The selected training-only sweep setting keeps 90.99% of variance in
   14 components and flags 4.94% of training days, within the intended small
   noise share.
10. **Why use yesterday's cluster instead of today's?**
    Today's complete curve is not known at the forecast start. Yesterday's
    complete cluster is available; if yesterday is incomplete, we use
    `unknown`.
11. **Did the cluster feature improve every model?**
    No. Its cross-validation effect was small and mixed. Forecasting and
    sub-meter selection preferred no cluster, while classification slightly
    preferred including it.
12. **What does macro-F1 tell us?**
    It gives each of Low, Medium, High, and Peak equal weight. It prevents a
    common class from hiding poor results for a less common class.
13. **Why is sub-meter 2 R2 negative?**
    Its predictions are slightly worse than using the test-set mean as the
    R2 reference. Its MAE can still be compared separately with the weekly
    baseline.
14. **Why is there an Other share in the app?**
    The three measured circuits do not necessarily equal the full-house
    forecast. Other is the nonnegative remainder after reconciling estimates
    to the forecast total.
15. **Has the Hugging Face Space been deployed?**
    No. We verified startup from a clean local snapshot and documented the
    upload command, but hosted deployment has not yet been run.
