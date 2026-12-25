# Kulambo: Forecasting Weekly Dengue Cases in Quezon City with Uncertainty Ranges and Reporting Delays

**Author:** Gabriel Ardee R. Laraño  
**Affiliation:** Quezon City University  
**License:** CC BY 4.0 (text and figures), MIT (software)  
**Repository:** [github.com/miraflowwer/kulambo](https://github.com/miraflowwer/kulambo)  
**Prototype:** [kulambo.pages.dev](https://kulambo.pages.dev)

## Abstract

Dengue cases in Quezon City can double within weeks, and case reports often arrive late. This study tested how well weekly dengue cases can be forecast one to four weeks ahead, how much late reports weaken those forecasts, and which model is good enough to run in a web browser. Eight models were built on weekly records from 2010 to 2023 and then tested once on 2024 and 2025. The metrics and the rule for choosing a model were written down before any model was trained. Forecasts were judged mainly by the weighted interval score (WIS), where lower is better.

LightGBM, a decision-tree model, had the lowest score among models that can run in a browser (27.08). Kulambo-TL, the neural network designed for this study, scored 33.29 and failed all three selection tests. Chronos-2, a large server-only model, scored 23.81, but it may have seen part of the test period during its own training. A two-week reporting delay raised the LightGBM score by 39.9%.

The forecasts have clear limits. Two weeks ahead, LightGBM expected 266 cases in the peak week of February 2025, when 622 were reported. In the busiest quarter of forecasts, its 80% range held the true count only 30.8% of the time. Kulambo is a research prototype on past data and does not issue live warnings.

**Key Concepts:** dengue, forecasting, prediction intervals, weighted interval score, reporting delay, transfer learning, Quezon City

## Acknowledgement

The author thanks the teams who make their data and tools open to students and independent researchers: the authors of the UPRI-NOAH dengue and weather archive, the OpenDengue project, the Philippine Statistics Authority, and the developers of the open-source software used in this study.

Any errors in the analysis or the writing are the author's own.

## Chapter I. The Problem and Its Background

This chapter introduces dengue in Quezon City, reviews related work, and states the problem, objectives, and limits of the study. It also defines the terms used in later chapters.

### 1.1 Introduction

Dengue is a viral infection that spreads to people through the bites of infected mosquitoes. About half of the world's population is now at risk (World Health Organization, 2025). Global case counts have grown quickly since 1990 (Lim et al., 2026).

Quezon City has 3,084,270 residents (Philippine Statistics Authority, 2026). On February 15, 2025, the city government announced a dengue outbreak. From January 1 to February 14 it had recorded 1,769 cases, nearly 200% more than in the same period of 2024, and ten deaths (Quezon City Government, 2025). In the weekly records used in this study, cases rose from 291 to 622 a week within two weeks that month.

Two weeks is little time to prepare beds, test kits, and staff. A forecast could give earlier notice, but only if it states how uncertain it is and has been tested on weeks it did not learn from. This study builds such forecasts for Quezon City and reports where they work and where they fail.

### 1.2 Background of the Study

Kulambo, the Filipino word for mosquito net, grew out of a research capstone. As a Grade 12 STEM student at Lagro High School, the author built a simulation of measles vaccination in Quezon City. The simulation divided the population into susceptible, vaccinated, exposed, infectious, and recovered groups, and it compared vaccination scenarios.

The present study is a rebuilt project with the same purpose: using computation to understand infectious disease in Quezon City. Three things changed. The disease is dengue. The method is statistical forecasting. Every forecast also comes with a range, and that range is checked against what later happened.

### 1.3 Review of Related Literature and Studies

This section reviews work on scoring forecasts, on dengue forecasting in Quezon City and elsewhere, and on models trained across many places. It ends with the gap that this study addresses.

#### 1.3.1 Review of Related Literature

A forecast that gives one number hides its uncertainty. Epidemic forecasters often publish prediction intervals instead, which are ranges meant to contain the true count a stated share of the time. Bracher et al. (2021) describe the weighted interval score, which rewards ranges that are both narrow and correct. It belongs to a family of scores that forecasters cannot improve by misstating what they expect (Gneiting & Raftery, 2007).

Open surveillance data make such tests possible. OpenDengue collects published dengue counts from many countries (Clarke et al., 2024). For the Philippines, Pelitro et al. (2026) released weekly dengue counts linked to weather for Quezon City, for the regions, and for several other countries and territories.

Large forecasting models trained on many kinds of time series can now be applied to a new series without further training. Chronos-2 is one example (Ansari et al., 2025). Their training data may overlap a test period, so their scores need care.

#### 1.3.2 Review of Related Studies

Two recent studies forecast dengue in Quezon City. Eligado et al. (2026) combined wavelets, a seasonal statistical model, and a neural network on weekly data from 2012 to 2022, and reported a mean absolute percentage error of 12.4%. Senson et al. (2026) compared machine-learning models that used health, weather, environmental, and socioeconomic data. Both studies judged single-number forecasts.

Studies in other places have tested ranges. Colón-González et al. (2021) combined climate and dengue models to produce seasonal probability forecasts for Vietnam. Wu et al. (2025) compared short-term forecasts in more than 180 locations and found value in combining models.

Other work moves knowledge between places. Shukla et al. (2026) trained a model on some countries and adapted it to others with few local data. Kuo et al. (2024) predicted dengue from satellite images of five Colombian municipalities. Brittain et al. (2026) compared large pre-trained models with standard ones on monthly data from 5,570 Brazilian municipalities.

#### 1.3.3 Synthesis and Research Gap

Three points follow from this work. Ranges can be scored fairly, and the tools to do so are established. Dengue forecasting for Quezon City is an active topic, but the two local studies reviewed here report single-number accuracy. Models trained across many places are promising, yet their benefit for one city has to be tested.

Among the studies reviewed, none combined weekly forecasts for Quezon City, scored ranges, a test of late case reports, and a selection rule set in advance. This study addresses that gap.

### 1.4 Conceptual Framework

The study follows an Input-Process-Output framework, shown in Figure 1. The inputs are past dengue counts, weather, counts from other places, and a set of rules written in advance. The process turns them into forecasts and scores them. The outputs are the forecasts, the comparison, and a prototype.

#### 1.4.1 Input-Process-Output Conceptual Framework

![Three columns. Inputs are dengue counts, weather, counts from other places, and rules set in advance. The process aligns weeks, builds past-only inputs, trains, scores once, and applies the selection rule. Outputs are forecasts with ranges, a comparison, a selected model, and a web prototype.](figures/framework_input_process_output.svg)

**Figure 1.** Input-Process-Output Conceptual Framework

The order of the process matters. The data splits and the selection rule are inputs because they were fixed before training. Results from 2024 and 2025 could therefore not change the rule used to judge them.

### 1.5 Statement of the Problem

The study asks how well weekly dengue cases in Quezon City can be forecast one to four weeks ahead with a model that runs in a web browser. Specifically, it answers these questions:

1. Which model has the lowest forecast error on 2024 and 2025, and which of those can run in a browser?
2. Does training on other regions and countries help a small neural network forecast Quezon City better than simpler models?
3. How much accuracy is lost when case reports arrive one or two weeks late?
4. How well did the forecasts anticipate the outbreak of early 2025?

The four hypotheses were as follows:

- **H1.** Training Kulambo-TL on other places lowers its WIS by at least 5% compared with training on Quezon City alone.
- **H2.** Kulambo-TL passes all three tests of the selection rule in Section 2.6.
- **H3.** Weather data help forecasts one to four weeks ahead, and error grows at five to eight weeks.
- **H4.** Each added week of delay raises the WIS and shortens the warning time.

### 1.6 Significance of the Study

This is an independent study. It is not a product of the Quezon City government, and it does not claim to change any health decision. It may be useful to the following groups:

- **City health staff.** The study shows how much accuracy may depend on timely case reports and when forecast ranges should not be trusted.
- **Residents.** The prototype explains in plain language what a forecast range means and why it is not a warning.
- **Researchers.** The study reports a complete comparison for one city, including a model that did not work as hoped.
- **Students.** The code and paper show one way to test a forecasting project on data it has not seen.

### 1.7 Objectives

The general objective is to build and fairly test weekly dengue forecasts for Quezon City. The specific objectives are to:

1. prepare a weekly dengue dataset for Quezon City with documented sources and gaps;
2. compare eight forecasting models on 2024 and 2025 using a rule set in advance;
3. measure the effect of one-week and two-week reporting delays;
4. examine the forecasts made around the outbreak of early 2025; and
5. present the results in a free web prototype that states its limits.

A smaller comparison of rule-based tools and language models for bulletins and briefs supports the fifth objective. It appears in Appendix B.

### 1.8 Scope and Delimitation of the Study

#### 1.8.1 Scope of the Study

The study covers reported dengue cases for the whole of Quezon City, by week, from 2010 to 2025. Forecasts run one to eight weeks ahead. The main results cover one to four weeks. Eight models are compared, and reporting delays of zero, one, and two weeks are simulated.

#### 1.8.2 Delimitation of the Study

The study does not forecast individual barangays, severe cases, or deaths. It uses no patient records. It does not estimate the effect of fogging, clean-up drives, or any other action. All tests use past data in their final form, so the results do not show how the forecasts would perform with live reports. The findings describe one city and two test years.

### 1.9 Definition of Terms

**BiLSTM.** A neural network that reads a sequence forward and backward. It serves here as a comparison of similar size to Kulambo-TL.

**Chronos-2.** A large forecasting model already trained on many time series. It is used without further training and needs a server.

**Coverage.** The share of true counts that fall inside a prediction interval. An 80% interval should have coverage near 80%.

**Epidemic threshold.** A weekly count that is unusually high for that time of year. It is the average of earlier years plus two standard deviations.

**ERA5-Land and IMERG.** A global weather reconstruction and a satellite rainfall product. Both supply weather values in the archive used here.

**ETS.** Exponential smoothing, a statistical method that gives more weight to recent weeks.

**Forecast origin.** The week in which a forecast is made. Only information available by then may be used.

**Holdout.** Data set aside for the final test. Here it is 2024 and 2025.

**Horizon.** The number of weeks between the forecast origin and the week being forecast.

**Kulambo-TL.** The small neural network designed for this study. TL stands for transfer learning.

**Leakage.** The use of information that would not have been available when the forecast was made. It makes results look better than they are.

**LightGBM and XGBoost.** Two methods that add many small decision trees together.

**MASE and WAPE.** Two measures of the error of the middle forecast. MASE compares it with the usual year-to-year change in the training years. WAPE compares it with the total number of cases.

**Median forecast.** The middle estimate. The model considers a higher or lower count equally likely.

**PR-AUC.** A score from 0 to 1 for how well predicted probabilities separate epidemic weeks from other weeks. Higher is better.

**Prediction interval.** A range expected to contain the true count a stated share of the time.

**Reporting delay.** The time between a case week and the arrival of its count.

**Ridge.** A linear regression that limits the size of its weights.

**Transfer learning.** Training a model on other places before adapting it to the place of interest.

**Weighted interval score (WIS).** The main measure in this study. It combines the error of the median with the width and misses of the prediction intervals. Lower is better.

## Chapter II. Methodology

This chapter describes the design of the study, the data, the models, and the way forecasts were scored and compared.

### 2.1 Research Design

The study is a retrospective forecasting experiment. Each model was placed at a past week, given only the information available then, and asked to forecast the next eight weeks. Its forecasts were compared with the counts later recorded.

The data were divided by time, as shown in Figure 2. Models learned from 2010 to 2020, settings were chosen on 2021 to 2023, and 2024 to 2025 was kept for one final run.

![Timeline with training from 2010 to 2020, development from 2021 to 2023, and the holdout in 2024 and 2025. The pandemic years 2020 and 2021 are marked, and so is the outbreak declared on February 15, 2025.](figures/data_splits.svg)

**Figure 2.** Years Used for Training, Development, and the Holdout

Figure 3 shows the procedure. The protocol, metrics, and data splits were committed to the public code repository on December 21, 2026, before any model was trained. They were not registered with an outside registry, so the dates rest on the repository's own history. Differences between the protocol and the final work are listed in Appendix D.

![Flowchart. The protocol is committed, two development phases follow, settings are locked, the holdout is run once, and forecasts are scored. Kulambo-TL does not pass all three tests, so the best browser baseline is selected. Every result is reported.](figures/procedure_flowchart.svg)

**Figure 3.** Procedure of the Study

### 2.2 Data Sources and Verifiability

Table 1 lists the data. The main source is the UPRI-NOAH archive (Pelitro et al., 2026), which holds 832 weekly counts for Quezon City with none missing.

**Table 1.** Data Sources

| Source | Contents | Period | Use in this study |
|---|---|---|---|
| UPRI-NOAH, city file | Weekly dengue counts and weather for Quezon City | 2010-2025 | Forecast target and model inputs |
| UPRI-NOAH, regional file | Weekly dengue counts for 17 Philippine regions, estimated from ten-day reports | 2016-2025, without 2020-2021 | Extra training data for the neural models, without Metro Manila |
| UPRI-NOAH, multi-setting file | Weekly counts from OpenDengue for eight countries and territories | 2016-2025, with gaps | Extra training data for the neural models, without the Philippines |
| UPRI-NOAH, barangay file | Yearly dengue counts for 142 barangays | 2010-2025 | Check of yearly totals only |
| Philippine Statistics Authority | Population of Quezon City and its barangays | 2024 | Population figures |

The seven settings outside the Philippines are Brazil, Colombia, Mexico, Peru, Singapore, Sri Lanka, and Taiwan.

The archive divides each year into 52 blocks, so its week numbers can differ slightly from those of other calendars. In this paper, "week 8" means block 8 of that calendar, which covers February 19 to 25 in 2025. Weather values come from ERA5-Land (Muñoz-Sabater et al., 2021) and IMERG satellite rainfall, as supplied in the archive. Air pressure and specific humidity are missing for the last 13 blocks of 2025. These gaps were filled with the median of the training data.

The weekly counts were compared with the yearly barangay totals. In the four years when all 142 barangays have data, the weekly sum is 3.8% to 14.3% lower than the yearly total. Late or reclassified reports may explain this, but the archive does not say. Neither series was adjusted. The full comparison is in Appendix A.

### 2.3 Model Inputs and Settings

#### 2.3.1 Reporting-Delay Settings

Table 2 shows the settings. A delay of one week means that the newest case count a model can see is one week old. The main results assume no delay.

**Table 2.** Reporting-Delay Settings

| Setting | Delay in case reports | Delay in weather data | Weather used |
|---|---|---|---|
| No delay | None | None | Yes |
| One-week delay | 1 week | 1 week | Yes |
| Two-week delay | 2 weeks | 1 week | Yes |
| No weather | None | Not applicable | No |

ETS, BiLSTM, Kulambo-TL, Chronos-2, and the same-week-last-year method used case counts only, with delays of zero, one, and two weeks.

#### 2.3.2 Models Compared

Table 3 describes the eight models. Three of them were run with and without weather at zero delay, which gives eleven entries in the main comparison.

**Table 3.** Models Compared

| Model | Plain description | Inputs | Runs in browser |
|---|---|---|---|
| Same week last year | Repeats last year's count for the same week | Past cases | Yes |
| ETS | Exponential smoothing with a yearly season | Past cases | Yes |
| Ridge | Linear regression with limited weights | 20 case, season, and weather inputs | Yes |
| LightGBM | 100 small decision trees for each forecast level | 64 case, season, and weather inputs | Yes |
| XGBoost | Same idea as LightGBM, different method | Same 64 inputs | Yes |
| BiLSTM | Neural network of similar size to Kulambo-TL | Past cases and season | No |
| Kulambo-TL | Neural network designed for this study | Past 26 weeks of cases and season | Yes |
| Chronos-2 | Large pre-trained forecasting model | Past cases | No |

LightGBM follows Ke et al. (2017), XGBoost follows Chen and Guestrin (2016), and the BiLSTM follows Schuster and Paliwal (1997). Each tree model learns five levels of the forecast: 5%, 10%, 50%, 90%, and 95%. This is quantile regression (Koenker & Bassett, 1978). Ridge and the same-week-last-year method build their ranges from past errors.

Kulambo-TL has about 171,000 adjustable values. It passes the last 26 weeks through convolution layers, a small transformer, and an output layer whose five levels cannot cross. It was first trained on 16 Philippine regions outside Metro Manila and on seven settings outside the Philippines, then on Quezon City. The two neural models were each trained five times with different random seeds, and the forecasts were averaged.

### 2.4 Forecasting Procedure

#### 2.4.1 Scaling in Kulambo-TL

Kulambo-TL works on a log scale because counts range from a few cases to several hundred. It also rescales each 26-week window by its own average and spread, a method called reversible instance normalization (Kim et al., 2022). Equation 1 shows how a scaled output becomes a case count.

**Equation 1.** Conversion of a Scaled Output to Cases

$$\hat{q}_{\tau,h} = \max\left(0,\ e^{\,\sigma z_{\tau,h} + \mu} - 1\right)$$

Here, $\hat{q}_{\tau,h}$ is the forecast at level $\tau$ for horizon $h$, $z_{\tau,h}$ is the scaled output, and $\mu$ and $\sigma$ are the average and spread of the logged counts in the window. The exponent is capped to prevent extreme values. This step matters for the outbreak results in Section 3.1.3.

#### 2.4.2 Controls Against Leakage

Four controls keep future information out of the forecasts:

1. Every input must be dated on or before the forecast origin.
2. Fill-in values and scales are computed from training data only.
3. Rows for Metro Manila and the Philippines are removed from the extra training data because they contain Quezon City cases.
4. Outbreak declarations and policy events are never used as inputs.

Automated tests add 10,000 false cases to future weeks and confirm that the forecasts do not change. One limit remains. The archive holds final counts and does not record when each count first became known. The delay settings therefore imitate late reports but not later corrections.

#### 2.4.3 Holdout Run

All settings were locked before the holdout run. The models were refitted every 13 weeks using only data available at that point. The extra training data for the neural models ended in December 2023.

### 2.5 Evaluation Metrics

#### 2.5.1 Forecast Scores

The main measure is the WIS of Bracher et al. (2021). It starts with the score of one interval, shown in Equation 2.

**Equation 2.** Interval Score

$$IS_\alpha(l,u;y) = (u-l) + \frac{2}{\alpha}(l-y)\,\mathbf{1}(y<l) + \frac{2}{\alpha}(y-u)\,\mathbf{1}(y>u)$$

In this equation, $l$ and $u$ are the lower and upper ends of the interval, and $y$ is the true count. The value of $\alpha$ is 0.20 for an 80% interval and 0.10 for a 90% interval. The first term is the width. The other two are penalties for a count that falls below or above the interval.

**Equation 3.** Weighted Interval Score

$$WIS = \frac{1}{2.5}\left(\frac{1}{2}\,|y-m| + \frac{0.20}{2}\,IS_{0.20} + \frac{0.10}{2}\,IS_{0.10}\right)$$

In Equation 3, $m$ is the median forecast. The WIS is on the scale of weekly cases, so it depends on how many cases there are. Scores from different periods should not be compared directly. The main result is the average WIS over the one, two, three, and four week horizons.

**Equation 4.** Interval Coverage

$$Coverage = \frac{1}{N}\sum_{i=1}^{N}\mathbf{1}(l_i \le y_i \le u_i)$$

**Equation 5.** Mean Absolute Scaled Error and Weighted Absolute Percentage Error

$$MASE = \frac{\frac{1}{N}\sum_i |y_i-m_i|}{s} \qquad WAPE = \frac{\sum_i |y_i-m_i|}{\sum_i |y_i|}$$

In Equations 4 and 5, $N$ is the number of forecasts. The value $s$ is the average change between the same week of consecutive years before the holdout (Hyndman & Koehler, 2006).

#### 2.5.2 Outbreak Warnings

The epidemic threshold follows the approach of the national disease surveillance system (Department of Health, 2014). For each block of the year, it uses the average and standard deviation of the previous five years.

**Equation 6.** Epidemic Threshold

$$T = \bar{x} + 2s_x$$

Here, $\bar{x}$ and $s_x$ are the average and standard deviation of the counts for that block in earlier years. An episode is a run of weeks above the threshold, with gaps of up to four weeks joined. An alert is raised when the model gives at least a 50% chance of passing the threshold. An episode counts as found if an alert falls between eight weeks before it begins and its last week. Because this window is wide, the lead time is reported as well. A lead of two weeks or more was set as useful.

### 2.6 Statistical Analysis and Selection Rule

Kulambo-TL would be selected only if it passed all three tests:

1. **Accuracy.** Its WIS is at least 5% lower than that of the best simpler model, and the 95% confidence interval of the difference excludes zero.
2. **Coverage.** Its 80% and 90% intervals cover 74% to 86% and 84% to 96% of true counts.
3. **False alarms.** It raises no more false alarms per year than the best simpler model.

If it failed any test, the best simpler model that met the requirements would be selected. The protocol did not define those requirements precisely. In this study, the model had to run in a browser. LightGBM with weather had the lowest score among the browser models. It was also the only one that met both coverage ranges.

Differences in WIS were compared with a circular block bootstrap (Politis, 2003). It resamples blocks of eight consecutive forecast origins 10,000 times because nearby weeks are related. A modified Diebold-Mariano test on squared errors of the median served as a second check (Diebold & Mariano, 1995; Harvey et al., 1997). No correction was made for testing several models.

### 2.7 Ethical Considerations

The study uses published totals only. It involved no patient records and no human participants, so no ethics review was sought. No barangay counts are published in the paper or the prototype.

The archive's web page lists a CC BY 4.0 license, but the license file inside the archive is the Open Database License. The author followed the stricter file and does not redistribute the data.

The prototype shows a notice that its forecasts are not live warnings. It also screens pasted bulletins for contact details, patient lists, and counts below five, but this pattern check can miss names. Any future use of patient-level records would need a data-sharing agreement, ethics clearance, and compliance with the Data Privacy Act of 2012 (Republic Act No. 10173).

## Chapter III. Results and Discussion

This chapter presents the results in the order of the study's procedure and then discusses what they mean.

### 3.1 Results

#### 3.1.1 Development Years, 2021 to 2023

No week from 2021 to 2023 passed the epidemic threshold, so outbreak warnings could not be tested in development. In Phase 1, Chronos-2 had the lowest WIS (6.450). LightGBM scored 8.402 without weather and 9.349 with weather.

Phase 2 tested versions of Kulambo-TL, as shown in Table 4. Training on other places raised the average error when weather was included, from 8.260 to 8.985. Without weather, the same extra training lowered it from 7.747 to 7.158. The two sources differ in how rainfall was measured and in which humidity values are available, which may explain the change. The comparison did not test these causes.

**Table 4.** Transfer-Learning and Weather Comparison, 2021 to 2023. [Data](tables/table3_phase2_transfer_ablation.md)

The version trained on all places without weather was chosen for the holdout. Its combined WIS was 7.025. This was 1.334 lower than LightGBM without weather in the paired comparison, with a 95% confidence interval of 0.359 to 2.437. It did not beat Chronos-2. Its 80% range covered only 71.2% of counts, an early sign of a problem that returned in the holdout.

#### 3.1.2 Holdout Years, 2024 and 2025

Figure 4 and Table 5 compare all eleven entries. LightGBM with weather had the lowest WIS among models that run in a browser, at 27.08. Ridge with weather was close behind at 27.20. Chronos-2 had the lowest score overall, at 23.81.

![Horizontal bars of holdout WIS. LightGBM with weather scores 27.08, Kulambo-TL 33.29, and server-only Chronos-2 23.81.](figures/fig3_holdout_wis_comparison.svg)

**Figure 4.** Forecast Error by Model, 2024 to 2025, with No Reporting Delay

**Table 5.** Holdout Results with No Reporting Delay. [Data](tables/table1_holdout_leaderboard.md)

Kulambo-TL failed all three tests of the selection rule:

- **Accuracy.** Its WIS was 22.9% higher than that of LightGBM. The rule required it to be at least 5% lower.
- **Coverage.** Its 80% and 90% ranges covered 66.8% and 82.2% of counts, both below the accepted limits.
- **False alarms.** It raised 1.000 per year, against 0.625 for LightGBM.

The average paired difference between Kulambo-TL and LightGBM was 6.06, with a 95% confidence interval of -2.17 to 16.12. The interval includes zero. The holdout therefore shows no benefit from Kulambo-TL, but it does not prove that Kulambo-TL is worse. The second check agreed (p = 0.126). Kulambo-TL also trailed Chronos-2 by 9.28 (1.80 to 18.89). It did better than BiLSTM by 2.58 (0.09 to 5.51) and better than the same-week-last-year method by 30.81 (9.38 to 54.24).

Weather helped in the holdout, unlike in the development years. It lowered the WIS from 28.08 to 27.08 for LightGBM and from 28.79 to 27.20 for Ridge. It did not help XGBoost. These gains are small and were not tested for significance.

Error grew with distance. For LightGBM, the WIS rose from 27.08 at one to four weeks to 45.35 at five to eight weeks. Coverage also fell. At four weeks, its 80% range covered 69.2% of counts.

Table 6 reports the warnings. There were only two epidemic episodes, so the values move in large steps and should be read as a description. LightGBM found most of the episodes but rarely two weeks early. Kulambo-TL gave earlier alerts, with a median lead of 3.62 weeks against 0.62, but raised more false alarms. When 2020 and 2021 were left out of the threshold, no model gave a useful early warning.

**Table 6.** Outbreak-Warning Results, 2024 to 2025. [Data](tables/table5_outbreak_warning.md)

#### 3.1.3 The Outbreak of Early 2025

Figure 5 follows the forecasts made two weeks ahead. The LightGBM line is the version without weather, because that version was saved for the week-by-week replay.

![Observed weekly cases and two-week-ahead median forecasts, weeks 1 to 14 of 2025. Cases peak at 622 in week 8. In week 10, 321 cases were observed, LightGBM forecast 348.41, and Kulambo-TL forecast 616.25.](figures/fig1_feb2025_outbreak_replay.svg)

**Figure 5.** Observed Cases and Forecasts Made Two Weeks Ahead, Weeks 1 to 14 of 2025. Bands are 80% ranges. The dotted line marks the outbreak declaration, which no model used.

Both models missed the peak. In week 8 the city recorded 622 cases. Two weeks earlier, LightGBM had expected 266 and Kulambo-TL 260. Even one week earlier, the 90% ranges ended at 525 and 483. The peak was above every one of these ranges.

After the peak, the two models behaved differently. For week 10, LightGBM forecast 348 and Kulambo-TL forecast 616. The true count was 321. It fell inside the 80% range of LightGBM and far below that of Kulambo-TL. Forecasts by Kulambo-TL from the peak week stayed high through week 12, when it expected 682 cases and 246 were recorded.

#### 3.1.4 Effect of Late Reports

Table 7 and Figure 6 show that every model did worse with each added week of delay.

**Table 7.** Forecast Error by Reporting Delay, 2024 to 2025. [Data](tables/table2_reporting_delay.md)

![WIS rises with reporting delay for all five models shown. LightGBM goes from 27.08 to 37.90 and Ridge from 27.20 to 35.86.](figures/fig2_reporting_delay_curves.svg)

**Figure 6.** Forecast Error by Reporting Delay for Five of the Eight Models. The vertical axis starts at 20.

For LightGBM, a two-week delay raised the WIS by 10.82, from 27.08 to 37.90. Part of this rise may come from the one-week delay in weather data. Models that use no weather also lost accuracy, so late case reports alone have a clear cost.

Ridge scored lower than LightGBM at one week (31.70 against 32.72) and at two weeks (35.86 against 37.90). These differences were not tested for significance.

Warning time did not follow one pattern. The median lead of LightGBM fell from 0.62 weeks with no delay to 0.50 and then to -1.62. For ETS it rose. With two episodes, this part of the fourth hypothesis cannot be settled.

#### 3.1.5 Hypotheses

**Table 8.** Outcome of Each Hypothesis

| Hypothesis | Outcome | Evidence |
|---|---|---|
| H1. Training on other places helps Kulambo-TL | Not tested on the holdout | The gain appeared only in 2021 to 2023, and only without weather |
| H2. Kulambo-TL passes the selection rule | Not supported | It failed all three tests |
| H3. Weather helps up to four weeks, and error grows after that | Partly supported | Weather gains were small and mixed; error grew for every model |
| H4. Delay raises error and shortens warning time | Supported for error only | WIS rose for all eight models; warning time was mixed |

### 3.2 Discussion

#### 3.2.1 Why the Neural Network Did Not Win

Kulambo-TL looked better in development and worse in the holdout. The development years had low counts and no epidemic weeks, so they could not show how the model handles a surge.

Equation 1 offers a likely reason for the high forecasts after the peak. A spike raises both the average and the spread of the 26-week window, and the exponential turns that into a much larger count. Tree models average past counts, which limits how high they can go. This fits the pattern in Figure 5, but no version with different scaling was tested, so it remains an explanation to check.

The comparison is also uneven. LightGBM used weather, while the chosen Kulambo-TL did not. The result is about these two complete models and not about neural networks in general.

#### 3.2.2 Why the Peak Was Missed

All models learn from past weeks, and few past weeks looked like February 2025. Cases rose from 291 to 437 to 622 in consecutive weeks. The ranges reflected ordinary weeks and were too narrow for a surge. In the quarter of forecasts with the highest true counts, the 80% range of LightGBM covered only 30.8%. Kulambo-TL covered 32.7% and Chronos-2 covered 53.8%.

#### 3.2.3 Comparison with Other Studies

The results cannot be ranked against the 12.4% error reported by Eligado et al. (2026). That study used different years, measures, and forecast settings. A fair ranking would need both models to run on the same weeks.

The results do support the practice in Wu et al. (2025) of comparing many methods. As in Brittain et al. (2026), large pre-trained models look worth testing, provided that their training data are disclosed.

#### 3.2.4 What the Results Mean for the City

A forecast like this one could support a health officer's judgment in ordinary weeks. It should not be used as an upper limit when cases are rising. The delay results also suggest that receiving reports sooner may matter more than changing between the two best browser models. Their scores differ by 0.12, while a two-week delay cost LightGBM 10.82.

## Chapter IV. Summary of Findings, Conclusions, and Recommendations

This chapter summarizes the answers to the research questions, states the conclusions and limits, and recommends next steps.

### 4.1 Summary of Findings

1. **Best model.** LightGBM with weather had the lowest error among the browser models (27.08). Chronos-2 scored lower (23.81) but needs a server, and its training data could not be checked.
2. **Training on other places.** Kulambo-TL scored 33.29 and failed all three selection tests. Extra training helped it only in the development years and only without weather.
3. **Late reports.** All eight models lost accuracy with each week of delay. A two-week delay raised the LightGBM score by 39.9%.
4. **The 2025 outbreak.** Every range examined for the peak week was too low. After the peak, LightGBM came close to the true count and Kulambo-TL stayed far too high.

### 4.2 Conclusions

Weekly dengue cases in Quezon City can be forecast better than by repeating last year's counts, using a model small enough for a web browser. The forecasts are useful mainly in ordinary weeks. They did not foresee the size of the 2025 peak, and their ranges were too narrow when cases were high.

A more complex model was not a better one here. Kulambo-TL led LightGBM in development and lost that lead in the holdout. Because the rule was written in advance, that result decided the outcome.

These conclusions rest on one city, two test years, and two epidemic episodes. They describe forecasts of the past and do not show that the system is ready for use.

### 4.3 Limitations and Future Work

1. **Past data only.** The archive holds final counts. Real reports arrive incomplete and are corrected later, which this study could not imitate.
2. **Few outbreaks.** Two epidemic episodes are too few for firm statements about early warning.
3. **Narrow ranges in surges.** Ranges failed most often when counts were highest.
4. **Pandemic years.** Training included 2020 and development included 2021, when reporting and movement were disrupted.
5. **Weather inputs.** The study used a reconstruction of past weather. A live system would receive it later or use weather forecasts. Rainfall came from one grid cell for the whole city.
6. **Chronos-2.** Its training data may include part of the test period.
7. **Unequal inputs.** Kulambo-TL and LightGBM did not use the same inputs, and several differences were not tested for significance.
8. **One author, no user test.** The code and analysis have not been reviewed by others, and no health worker has tested the prototype.

Future work should test the forecasts on live weekly reports, try a different scaling for Kulambo-TL, and widen the ranges when cases are rising.

### 4.4 Recommendations

1. **For city health offices:** track how long case reports take to arrive, since delay had a large cost in every model tested.
2. **For anyone using the forecasts:** show the range and the date of the data with every number, and do not treat the range as a maximum.
3. **For future researchers:** compare Ridge with LightGBM on delayed data, publish failed models, and fix the selection rule before testing.
4. **Before any real use:** run the system beside existing surveillance without acting on it, under a data-sharing agreement and with ethics clearance.

## Bibliography

Ansari, A. F., Shchur, O., Küken, J., Auer, A., Han, B., Mercado, P., Rangapuram, S. S., Shen, H., Stella, L., Zhang, X., Goswami, M., Kapoor, S., Maddix, D. C., Guerron, P., Hu, T., Yin, J., Erickson, N., Desai, P. M., Wang, H., . . . Bohlke-Schneider, M. (2025). *Chronos-2: From univariate to universal forecasting*. arXiv. [arXiv:2510.15821](https://arxiv.org/abs/2510.15821)

Bracher, J., Ray, E. L., Gneiting, T., & Reich, N. G. (2021). Evaluating epidemic forecasts in an interval format. *PLOS Computational Biology*, *17*(2), e1008618. [doi:10.1371/journal.pcbi.1008618](https://doi.org/10.1371/journal.pcbi.1008618)

Brittain, J.-S., Mills, C., Judge, C., Bastos, L. S., Freitas, L. P., Carvalho, L. M., et al. (2026). *Foundation models capture human and environmental context to improve dengue forecasting*. medRxiv. [doi:10.64898/2026.11.05.26367335](https://doi.org/10.64898/2026.11.05.26367335)

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785-794). [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)

Clarke, J., Lim, A., Gupte, P., Pigott, D. M., van Panhuis, W. G., & Brady, O. J. (2024). A global dataset of publicly available dengue case count data. *Scientific Data*, *11*, 296. [doi:10.1038/s41597-024-03120-7](https://doi.org/10.1038/s41597-024-03120-7)

Colón-González, F. J., Soares Bastos, L., Hofmann, B., Hopkin, A., Harpham, Q., Crocker, T., Amato, R., Ferrario, I., Moschini, F., James, S., Malde, S., Ainscoe, E., Sinh Nam, V., Quang Tan, D., Duc Khoa, N., Harrison, M., Tsarouchi, G., Lumbroso, D., Brady, O. J., & Lowe, R. (2021). Probabilistic seasonal dengue forecasting in Vietnam: A modelling study using superensembles. *PLOS Medicine*, *18*(3), e1003542. [doi:10.1371/journal.pmed.1003542](https://doi.org/10.1371/journal.pmed.1003542)

Data Privacy Act of 2012, Republic Act No. 10173 (Philippines). [lawphil.net](https://lawphil.net/statutes/repacts/ra2012/ra_10173_2012.html)

Department of Health. (2014). *Manual of procedures for the Philippine Integrated Disease Surveillance and Response* (3rd ed.). National Epidemiology Center.

Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, *13*(3), 253-263. [doi:10.1080/07350015.1995.10524599](https://doi.org/10.1080/07350015.1995.10524599)

Eligado, A. A., Hasegawa, T., Hattori, Y., & Nakamura, K. (2026). Advancing outbreak detection: Hybridizing machine learning with wavelets for weekly dengue case forecasting. *PLOS Neglected Tropical Diseases*, *20*(7), e0014444. [doi:10.1371/journal.pntd.0014444](https://doi.org/10.1371/journal.pntd.0014444)

Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, *102*(477), 359-378. [doi:10.1198/016214506000001437](https://doi.org/10.1198/016214506000001437)

Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, *13*(2), 281-291. [doi:10.1016/S0169-2070(96)00719-4](https://doi.org/10.1016/S0169-2070%2896%2900719-4)

Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting*, *22*(4), 679-688. [doi:10.1016/j.ijforecast.2006.03.001](https://doi.org/10.1016/j.ijforecast.2006.03.001)

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*, *30*. [proceedings.neurips.cc](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)

Kim, T., Kim, J., Tae, Y., Park, C., Choi, J.-H., & Choo, J. (2022). Reversible instance normalization for accurate time-series forecasting against distribution shift. In *International Conference on Learning Representations*. [iclr.cc](https://iclr.cc/virtual/2022/poster/6034)

Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica*, *46*(1), 33-50. [doi:10.2307/1913643](https://doi.org/10.2307/1913643)

Kuo, K.-T., Moukheiber, D., Ordonez, S. C., Restrepo, D., Paddo, A. R., Chen, T.-Y., Moukheiber, L., Moukheiber, M., Moukheiber, S., Purkayastha, S., Kuo, P.-C., & Celi, L. A. (2024). *DengueNet: Dengue prediction using spatiotemporal satellite imagery for resource-limited countries*. arXiv. [arXiv:2401.11114](https://arxiv.org/abs/2401.11114)

Lim, A., Joshi, K., Lakshminarayanan, P., Susong, K. M., Clarke, J., Poongavanan, J., Quandelacy, T. M., Cousin, E., Tegally, H., Lim, J. T., Mosser, J. F., Johansson, M. A., Hay, S. I., & Brady, O. J. (2026). Rapid global growth and intensification of dengue since 1990. *Nature*. Advance online publication. [doi:10.1038/s41586-026-11419-1](https://doi.org/10.1038/s41586-026-11419-1)

Muñoz-Sabater, J., Dutra, E., Agustí-Panareda, A., Albergel, C., Arduini, G., Balsamo, G., Boussetta, S., Choulga, M., Harrigan, S., Hersbach, H., Martens, B., Miralles, D. G., Piles, M., Rodríguez-Fernández, N. J., Zsoter, E., Buontempo, C., & Thépaut, J.-N. (2021). ERA5-Land: A state-of-the-art global reanalysis dataset for land applications. *Earth System Science Data*, *13*(9), 4349-4383. [doi:10.5194/essd-13-4349-2021](https://doi.org/10.5194/essd-13-4349-2021)

Pelitro, K. J., Matavia, T. O., Soriano, K., Garcia, G. M., Manzano, J. F., Bilbao, K., Delos Angeles, A. J., Cruz, R., Lagmay, A. M., & Bandoy, D. D. (2026). *Weekly dengue incidence linked to meteorological variables at city, regional, and multi-setting scales* (Version 1.1.0) [Data set]. Zenodo. [doi:10.5281/zenodo.21978184](https://doi.org/10.5281/zenodo.21978184)

Philippine Statistics Authority. (2026). *Philippine Standard Geographic Code, second quarter 2026* [Data set]. Includes counts from the 2024 Census of Population.

Politis, D. N. (2003). The impact of bootstrap methods on time series analysis. *Statistical Science*, *18*(2), 219-230. [doi:10.1214/ss/1063994977](https://doi.org/10.1214/ss/1063994977)

Quezon City Government. (2025, February 15). *Quezon City declares outbreak amid rise of dengue cases*. [quezoncity.gov.ph](https://quezoncity.gov.ph/quezon-city-declares-outbreak-amid-rise-of-dengue-cases/)

Schuster, M., & Paliwal, K. (1997). Bidirectional recurrent neural networks. *IEEE Transactions on Signal Processing*, *45*(11), 2673-2681. [doi:10.1109/78.650093](https://doi.org/10.1109/78.650093)

Senson, A. N., Tagulao, R. M. V., Velaque, F. I., Cruz, R., Villaganes, W., Jr., Mendoza, J., De Lara-Tuprio, E., Teng, T. R., & Tolentino, M. A. (2026). Using machine learning models for near-term forecasting of dengue cases in Quezon City, Philippines. *SciEnggJ*, *19*(Supplement), 108-122. [doi:10.54645/202619SupZDP-53](https://doi.org/10.54645/202619SupZDP-53)

Shukla, I., Panja, M., Chakraborty, T., & Hens, C. (2026). *TREA-Net: A transferable residual epidemiological adaptation network for dengue incidence forecasting*. arXiv. [arXiv:2607.26854](https://arxiv.org/abs/2607.26854)

World Health Organization. (2025, August 21). *Dengue* [Fact sheet]. [who.int](https://www.who.int/news-room/fact-sheets/detail/dengue-and-severe-dengue)

Wu, S., Meyer, A. G., Clemente, L., Stolerman, L. M., Lu, F., Majumder, A., Verbeeck, R., Masyn, S., & Santillana, M. (2025). Ensemble approaches for short-term dengue fever forecasts: A global evaluation study. *Proceedings of the National Academy of Sciences*, *122*(33), e2422335122. [doi:10.1073/pnas.2422335122](https://doi.org/10.1073/pnas.2422335122)

## Appendices

The appendices hold supporting results and the details needed to repeat the study.

| Appendix | Title | Description |
|---|---|---|
| A | Yearly Totals | Weekly counts compared with yearly barangay totals, 2010 to 2025 |
| B | Bulletins and Briefs | Comparison of rule-based tools and language models |
| C | Prototype | Description and screens of the web prototype |
| D | Changes from the Protocol | Differences between the written plan and the final study |
| E | Reproducibility | Records, settings, and commands |

### Appendix A. Yearly Totals

The difference is the weekly sum minus the barangay total, as a share of the barangay total. Only 2017, 2019, 2024, and 2025 have data for all 142 barangays. In the other years, blank barangays make the yearly total too low, so the differences are harder to read. The year 2014 has the most blanks and is the only year in which the weekly sum is higher.

**Table 9.** Weekly Counts and Yearly Barangay Totals

| Year | Sum of weekly counts | Sum of barangay totals | Barangays with data | Difference | Difference (%) |
|---:|---:|---:|---:|---:|---:|
| 2010 | 3,667 | 5,343 | 139 | -1,676 | -31.37% |
| 2011 | 5,538 | 8,421 | 140 | -2,883 | -34.24% |
| 2012 | 7,081 | 9,214 | 139 | -2,133 | -23.15% |
| 2013 | 5,521 | 6,358 | 141 | -837 | -13.16% |
| 2014 | 2,641 | 2,569 | 130 | +72 | +2.80% |
| 2015 | 6,598 | 7,034 | 140 | -436 | -6.20% |
| 2016 | 4,459 | 4,997 | 140 | -538 | -10.77% |
| 2017 | 7,527 | 8,779 | 142 | -1,252 | -14.26% |
| 2018 | 8,158 | 9,027 | 141 | -869 | -9.63% |
| 2019 | 10,168 | 11,406 | 142 | -1,238 | -10.85% |
| 2020 | 1,538 | 1,748 | 137 | -210 | -12.01% |
| 2021 | 1,275 | 1,622 | 136 | -347 | -21.39% |
| 2022 | 3,832 | 4,723 | 141 | -891 | -18.87% |
| 2023 | 4,009 | 4,715 | 141 | -706 | -14.97% |
| 2024 | 8,576 | 9,437 | 142 | -861 | -9.12% |
| 2025 | 11,107 | 11,548 | 142 | -441 | -3.82% |

### Appendix B. Bulletins and Briefs

The prototype checks pasted health bulletins and writes short briefs in English and Tagalog. This test asked whether open-weights language models would do these tasks better than written rules and fixed templates. The bulletins were synthetic and contained no real records.

**Table 10.** Rule-Based Tools and Language Models. [Data](tables/table4_phase4_llm_benchmark.md)

The rules had the higher overall score for reading bulletins, while Muse-Glimmer read every number correctly. The rules missed one number, written in mixed Tagalog and English.

For briefs, the templates passed every check. This was expected, because the templates and the checks were developed together. Muse-Glimmer failed five of six briefs because it used the word "dosage" in a safety statement and the check does not understand negation. Nanbeige failed all six.

The test is small, and the rules were written with the same bulletins in view. It supports one practical choice: the prototype uses rules and templates, which are fast, free, and predictable. The language check only counted marker words.

### Appendix C. Prototype

The prototype is a free static website. It has no server program, sends no data to outside language models, and has four steps:

- **Forecast** shows the expected cases for each of eight weeks, with a likely range.
- **Outbreak** compares the forecasts for early 2025 with what happened.
- **What if** reruns the model with more cases or different weather. It shows how the model reacts, not what causes dengue.
- **Brief** writes a summary in English or Tagalog and checks pasted bulletins on the visitor's device.

LightGBM is the default. Ridge, a file of about 33 KB, is suggested for slow connections or devices with little memory. Kulambo-TL can be chosen by hand. Predictions in the browser match those of the original Python code to within rounding. The forecast on the site was made with data up to December 31, 2025, and expired on February 25, 2026.

![Forecast page of the prototype, with a week picker, a chart of past and expected cases, and the best estimate with its likely range. A notice says the forecast is not a live warning.](figures/prototype_forecast.png)

**Figure 7.** Forecast Page of the Prototype

![Outbreak page of the prototype. It shows 622 cases in the peak week against a forecast of 266 made two weeks earlier.](figures/prototype_outbreak.png)

**Figure 8.** Outbreak Page of the Prototype

### Appendix D. Changes from the Protocol

The protocol asked that differences from the plan be recorded. They are:

1. **Models.** The plan named a seasonal ARIMA model. ETS and Ridge were used instead. Chronos-2 was tested only without further training.
2. **Selection rule.** The plan did not define which simpler models qualified. The study used the ability to run in a browser. Kulambo-TL also fails against Chronos-2, so the outcome is the same.
3. **Hypotheses.** Only the selection rule (H2) appears in the protocol. H1, H3, and H4 were stated outside it and are exploratory.
4. **Five to eight weeks.** These horizons, and the size of the reporting delays, were set in supporting documents and not in the protocol itself.
5. **Late code change.** Shortly before the holdout run, a compatibility fix was made to the BiLSTM code so that it could run on the author's computer. No setting or rule was changed.
6. **Event flag.** A planned side test with a policy-event input was not run.

### Appendix E. Reproducibility

The repository contains the code, the saved results, and the scripts that produce the tables and charts from those results. The data archive must be downloaded separately because of its license.

- **Protocol and data splits:** `docs/EVALUATION_PROTOCOL.md`, committed in `5c2822b`
- **Locked holdout code:** first committed in `cc0fcdb`, run at `377055b`
- **Holdout results:** committed in `3bad6bb`
- **Holdout run:** 30 minutes on an Apple M3 laptop with 16 GB of memory
- **Random seeds for neural models:** 42, 101, 202, 303, and 404
- **Tables and charts:** `python3 scripts/generate_paper_assets.py`
- **This document:** `python3 scripts/build_paper_pdf.py`

File checksums are stored in `data/manifests/` and software versions in `paper/README.md`.
