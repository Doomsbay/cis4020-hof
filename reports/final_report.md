# Performance vs. Honours: Predicting Baseball Hall of Fame Induction from Career Statistics and In-Career Awards

**CIS4020 Course Project, University of Guelph, Fall 2026** · Final report, 4 December 2026

**Team:** Alex (Yaye) Song · Lemi Miyu · Felix Nguyen · Wyatt Lee

**Repository:** https://github.com/Doomsbay/cis4020-hof

---

## Abstract

We ask how well a Major League Baseball player's career performance predicts induction into the Hall of Fame, how much honours voted on during the career (All-Star selections and awards) add, and where a model disagrees with the voters. Using the 2025 Lahman Baseball Database, we build a one-row-per-player table of 2,110 eligible players whose careers ended in 1946–2010, split by time into a training set (final season 1946–1995) and a held-out test set (1996–2010). We compare two rule-based baselines and four learned models, each trained on performance-only, honours-only and combined features, and score them by PR AUC, a metric fixed before modelling. Combined-feature logistic regression is best (test PR AUC 0.789, 95% bootstrap interval 0.659–0.967). It beats both the honours-only baseline (0.647) and the same model on performance alone (0.700; paired gain +0.089, interval 0.008–0.185). At a threshold chosen on training data it finds 32 of 33 test inductees with 10 false positives. Most of the false positives are players whose ballots were shaped by context outside the data, such as performance-enhancing-drug (PED) allegations.

---

## 1. Problem framing and success metric

Hall of Fame induction is a human judgement: writers (the BBWAA) and later veterans' and era committees vote on eligible players. Comparing that judgement with the record shows what voters reward beyond the numbers. We frame three questions:

1. How well do career **performance** statistics (batting, pitching, position) predict induction?
2. How much do **honours** voted on during the career (All-Star selections, MVP, Cy Young, Gold Glove, Rookie of the Year, World Series MVP) add?
3. Where does the best model disagree with the voters, and why?

This is binary classification with a strongly imbalanced target: only 6.2% of eligible players are inducted.

**Success metric, chosen before modelling:** PR AUC (average precision) on a held-out, later-era test set. Secondary metrics are precision, recall and F1 at a threshold selected on training data. **Success criterion:** the combined model must beat the honours-only baseline on test PR AUC.

Accuracy is uninformative here: predicting "nobody gets in" is 95.3% accurate on the test set and finds no one. ROC AUC is flattering because the hundreds of easy negatives dominate it (Section 7).

---

## 2. Data acquisition and understanding

**Source and provenance.** The Lahman Baseball Database [1], 2025 release, published by the Society for American Baseball Research (SABR) under a CC BY-SA 3.0 licence. It has 27 linked CSV tables covering 1871–2025 (11 MB zipped, 41 MB unzipped) and a data dictionary (`readme2025.txt`). The repository stores the zip unmodified in `data/raw/` with SHA-256 checksums, so every run starts from identical bytes.

**Tables used.** Seven tables, 364,528 rows and 25.3 MB in total:

| Table | Rows | Cols | Role |
|--------------|--------:|----:|----------------------------------------------------------|
| HallOfFame | 6,426 | 9 | Target: one row per player per ballot (`inducted`, `category`, `votedBy`) |
| Batting | 128,598 | 22 | Season batting lines (one row per player, season and team stint) |
| Pitching | 57,630 | 30 | Season pitching lines |
| People | 24,270 | 25 | Names |
| AwardsPlayers | 12,667 | 6 | MVP, Cy Young, Gold Glove, Rookie of the Year, World Series MVP |
| AllstarFull | 6,425 | 8 | All-Star selections (one row per game appearance) |
| Appearances | 128,512 | 21 | Games at each position, used for primary position |

**Target.** 1,411 distinct players have appeared on a Hall of Fame ballot, and 281 were inducted as players: 137 by the BBWAA and the rest by veterans' and era committees, the Negro Leagues committee, run-offs and special elections.

**Attribute types** in the final modelling table (2,110 rows × 43 columns):

| Type | Attributes | Notes |
|---|---|---|
| Identifier | `playerID`, `name` | Never features |
| Nominal | `pos` (8 levels), `hof_route` | `pos` is one-hot encoded |
| Binary | `HOF` (target), `is_pitcher`, `pos_*` dummies | |
| Discrete count (ratio) | `seasons`, G, PA, R, H, HR, RBI, SB, W, L, SV, IPouts, SO, GS; AllStar, MVP, CyYoung, GoldGlove, ROY, WS_MVP | Right-skewed, many zeros |
| Continuous (ratio) | AVG, OBP, SLG, ERA, WHIP | Structurally missing for one group |
| Interval (time) | `first_year`, `final_year`, `hof_year` | Used for filtering and splitting only |

**Limitations of the source.**

- Career totals are only as good as historical record-keeping. Sacrifice flies, hit-by-pitch and caught stealing were not consistently recorded before the mid-1950s, so early zeros may mean "not recorded" rather than "none".
- The database has no defensive value metrics beyond Gold Gloves (awarded from 1957), no peak-season summaries, and no ballot context such as PED allegations or the character clause.
- The 2025 snapshot fixes the labels at one moment, though committees keep electing players decades after retirement.

---

## 3. Cleaning, preparation and joins

All cleaning lives in one script, `src/data_prep.py`, which `notebooks/01_data_cleaning.ipynb` walks through step by step. The pipeline has three stages:

- **Extract:** unzip the raw data.
- **Clean:** reduce each raw table to one row per player.
- **Join:** left-join the cleaned tables on `playerID`, filter to eligible players, derive columns and save.

### 3.1 Cleaning decisions

- **AL/NL seasons only.** Batting and pitching rows are restricted to `lgID` ∈ {AL, NL}. The National Association, Federal League and other leagues have different schedules and record-keeping, so their totals are not comparable. This leaves 20,423 players with at least one AL/NL season.
- **Mid-season trades summed.** A traded player has one row per team (`stint`) in a season. We sum stints into career totals and count *distinct* years for `seasons`, so a traded season is counted once.
- **Rate statistics recomputed from totals.** Career AVG, OBP, SLG, ERA and WHIP are computed from summed components rather than by averaging season rates (e.g. ERA = 27·ER / IPouts, PA = AB + BB + HBP + SF). This weights each season by playing time. Zero denominators give NaN rather than a division error.
- **All-Star seasons, not games.** Some years had two All-Star games (1959–62). We count distinct *years*, so those seasons are not double-counted.
- **Primary position.** The position with the most career games in `Appearances`.
- **Player-only label.** `HOF = 1` if the player was ever inducted with `category == "Player"`, by any route. Managers, executives and umpires are inducted for other reasons, so their inductions are dropped. For example, Joe Torre was inducted as a manager, so he is labelled 0.
- **Outcome columns quarantined.** `hof_year` and `hof_route` describe the outcome. They are kept for analysis but excluded from every feature list in code (`PERFORMANCE_FEATURES`, `HONOURS_FEATURES`). Ballot vote counts are never used, because they would leak the answer.

### 3.2 Eligibility filters and split

- **10+ AL/NL seasons:** the Hall of Fame's minimum for the ballot. Seasons are counted over the whole career, including pre-1946 seasons.
- **Final season 1946–2010:** the lower bound removes pre-integration careers, which were judged by different committees under different rules. The upper bound ensures every player has had the full BBWAA window (a 5-year wait plus up to 10 ballots).
- **Time-based split:** train = final season 1946–1995, test = 1996–2010. A random split would let the model learn from a player's contemporaries and overstate performance. A time split mimics predicting a newer cohort from older ones.

| Step | Players | Inducted |
|---|---:|---:|
| At least one AL/NL season | 20,423 | — |
| … and 10+ AL/NL seasons | 3,666 | — |
| … minus 679 careers ending before 1946 and 877 ending after 2010 | **2,110** | **131 (6.2%)** |
| Train: final season 1946–1995 | 1,415 | 98 (6.9%) |
| Test: final season 1996–2010 | 695 | 33 (4.7%) |

### 3.3 Missing values

After the join, every missing value is *structural*, and the table has no duplicate players:

- **Counting stats with no row** (e.g. a position player's pitching wins, or a player with no awards) are set to 0: no row means the event never happened.
- **Rate stats that do not apply** stay NaN: AVG/OBP/SLG for the 840 pitchers, and ERA/WHIP for the 1,270 position players. We deliberately blank out pitchers' few batting rates, and hitters' pitching rates, because a pitcher's .150 average on 40 at-bats is noise, not signal.
- **Imputation is a modelling step.** Each scikit-learn pipeline contains its own median imputer, fitted on training data only (within each cross-validation fold). A median-filled ERA for a hitter is harmless because `is_pitcher` tells the model which rates are real.
- `hof_year` and `hof_route` are NaN for the 1,979 non-inductees. They are outcome columns, not features.

### 3.4 Outliers

We keep all extreme values. The long right tails of hits, home runs, wins and strikeouts *are* the Hall of Famers, so trimming them would remove the positive class. Tree models are insensitive to scale, and logistic regression is regularized (C = 0.1) on standardized inputs, which limits the leverage of single extreme rows.

---

## 4. Exploratory data analysis

EDA (`notebooks/03_eda_visualizations.ipynb`) compares hitters and pitchers separately because they are measured with different statistics.

**Severe imbalance.** Only 6.2% of players are inducted. This drove the choice of PR AUC, class weighting and a threshold selected on training data.

![Players by split and outcome](figures/eda_class_imbalance.png)

*Figure 1. Players by split and outcome. Predicting "nobody" would be about 94% accurate overall.*

**Longevity plus quality.**

- **Hitters:** the median Hall of Fame hitter has 2.3× the hits and 4× the home runs of a non-inductee (2,432 vs 1,048 hits; 320 vs 79 HR) and about six more seasons. Rate stats differ less (OBP .369 vs .329).
- **Pitchers:** inductees have 3× the wins and strikeouts and a lower ERA (3.19 vs 3.81).
- **Milestones:** almost everyone past a classic milestone (3,000 hits, 500 HR, 300 wins, 3,000 strikeouts) is inducted. The labelled exceptions in Figure 2 are steroid-linked stars, Pete Rose (permanently ineligible) and Curt Schilling. These were our expected false positives before any model was trained.

![Career milestones](figures/eda_milestone_scatter.png)

*Figure 2. Career milestones (dotted). Non-inductees past a milestone are labelled.*

**All-Star selections act like a threshold.**

- All-Star count has the strongest single correlation with induction (r = 0.72 among hitters).
- Induction is near zero below 3 selections and is the majority outcome from 7 up.
- 53% of MVP winners and 36% of Cy Young winners are inducted, against 6% overall.

We therefore expected an honours-only baseline to be hard to beat, which is why we made it the success criterion.

![Induction rate by honours](figures/eda_honours_induction_rate.png)

*Figure 3. Induction rate by All-Star count (left) and among award winners (right).*

**Position.** A χ² test of position against induction gives p = 0.004, but over half the statistic comes from one cell: 4 of 14 designated hitters were inducted, against 0.9 expected. That cell violates the expected-count rule of thumb. Without the DHs, p = 0.16, so position is not significantly linked to induction. We keep position dummies anyway, because catchers and shortstops are inducted with weaker batting numbers for defensive value the data barely measures.

**Era and voting route change the label.**

- **Induction rate falls over time.** The number of eligible players grows every decade with league expansion, while the number inducted stays roughly flat. Only about 10 players are inducted per 5-year bin, so the induction rate falls from about 13% (careers ending 1946–1950) to about 5% (2006–2010). This explains the test set's lower base rate.
- **Scoring levels drift.** Median SLG and ERA are highest for careers ending in the 2000s, so a raw .450 SLG means less in 2005 than in 1968.
- **Committees induct decades later.** Of 131 eligible inductees, 98 came through the writers after a median 6.5 years. The 33 committee picks came 18–59 years after retirement (median 32). Many test-era "non-inductees" have not yet had their committee window, so recent negative labels are less settled.

![Induction by era](figures/eda_induction_by_era.png)

*Figure 4. Eligible players and induction rate by final season, in 5-year bins that line up with the train/test boundary (shaded: test, 1996–2010).*

![Voting routes](figures/eda_voting_routes.png)

*Figure 5. Inductees by route and decade (left); years from final season to induction (right).*

**Redundancy.**

- G, PA, R, H and RBI are nearly collinear (r = 0.90–0.99): they all measure career length × playing time.
- Pitcher losses correlate *positively* with induction, because only durable careers pile up losses.

We relied on L2 regularization rather than dropping columns, and read the logistic coefficients with this in mind.

---

## 5. Feature engineering

The raw tables hold season-level rows, so every model feature had to be built:

- **Career aggregation:** season and stint rows summed into career totals; `seasons` counted as distinct AL/NL years.
- **Derived rates:** PA, AVG, OBP and SLG for batting; ERA and WHIP from IPouts for pitching.
- **Position encoding:** primary position from games played, one-hot encoded into eight `pos_*` dummies, plus an `is_pitcher` flag that tells models which rate stats are real.
- **Honours counts:** award pivots (MVP, CyYoung, GoldGlove, ROY, WS_MVP) and distinct All-Star years.
- **Feature sets:**
  - *performance*: 28 features (seasons, batting, pitching, position)
  - *honours*: 6 features
  - *combined*: all 34

  Keeping honours separate is what makes the research question answerable.

EDA also proposed OPS, K/9, win percentage, a reliever flag, log(1 + x) transforms of skewed counts, and league-relative (era-adjusted) rates. **We did not implement these in the final models** because of time; they are the first item in Section 10. This is a real gap: the era drift in Section 4 means raw rates mildly disadvantage hitters from high-offence eras.

---

## 6. Modelling

**Baselines (no learning).**

1. *Milestones:* predict "yes" if a player reached 3,000 hits, 500 HR, 300 wins, 3,000 strikeouts or 300 saves. This is the performance-only rule of thumb fans use.
2. *Honours score:* 1 point per All-Star season, 5 per MVP or Cy Young, 2 per World Series MVP, and 1 per Gold Glove or Rookie of the Year. The score is used as a ranking, and its cut-off (10 points) is chosen on training data.

**Models.** Four scikit-learn [2] pipelines, each starting with a median imputer:

- **Logistic regression** on standardized inputs, C = 0.1 (strong L2) to stabilize the collinear count features
- **Decision tree**, depth 4, at least 10 samples per leaf
- **Random forest**, 500 trees, at least 3 samples per leaf
- **Gradient boosting**, 200 depth-3 trees, learning rate 0.05, subsample 0.8

Each model is trained on all three feature sets: 12 models plus 2 baselines.

**Justification.**

- **Class weighting.** `class_weight='balanced'` (or balanced sample weights for gradient boosting) keeps the 98 training inductees from being swamped by 1,317 non-inductees.
- **Small, regularized trees.** With only 98 positives, deep trees memorize individual inductees.
- **Logistic regression as the primary model.** It is interpretable: its standardized coefficients answer "what do voters reward?". On a small dataset where more of a good stat roughly always means higher odds, we expected it to be competitive with tree ensembles.
- **Threshold selection without test leakage.** For each model, 5-fold cross-validated `predict_proba` on the training set gives out-of-fold scores, and we pick the F1-maximizing threshold on those. The test set is used once, for final scoring. Class weighting shifts scores upward, so the selected thresholds are high (about 0.86 for logistic regression). The scores are rankings, not calibrated probabilities.
- **Fixed random seeds** (`random_state=1`) make every run reproducible.

---

## 7. Evaluation

### 7.1 Main results

Test-set PR AUC (695 players, 33 inducted). Random ranking scores the base rate, 0.047. The best result in each row is in bold.

| Model | Performance | Honours | Combined |
|---|---:|---:|---:|
| Milestones baseline | 0.294 | — | — |
| Honours-score baseline | — | 0.647 | — |
| Logistic regression | 0.700 | 0.712 | **0.789** |
| Decision tree | 0.329 | **0.695** | 0.688 |
| Random forest | 0.572 | 0.669 | **0.741** |
| Gradient boosting | 0.596 | 0.670 | **0.741** |

![PR AUC by model](figures/model_pr_auc.png)

*Figure 6. Test PR AUC by model and feature set; the dashed line is random ranking.*

**The success criterion is met:** combined logistic regression reaches 0.789, against 0.647 for the honours-only baseline. Three patterns stand out:

- **Honours alone are strong.** Every learned honours-only model (0.67–0.71) beats every performance-only model except logistic regression, and a hand-made points score already reaches 0.647.
- **Combining helps for three of four models.** The decision tree is the exception: at depth 4 it spends its splits on All-Star count and gains nothing from stats.
- **Logistic regression beats the ensembles.** With 98 positives and mostly one-directional effects, the simpler model generalizes better to a new era than random forest or boosting.

**Why PR AUC.** The honours baseline and the best model differ little on ROC AUC (0.979 vs 0.994), because ranking 662 easy negatives below the inductees is easy for both. PR AUC (0.647 vs 0.789) only rewards how well inductees are ranked at the top, which is the question we care about.

**Threshold metrics.** At its training-selected threshold (0.858), combined logistic regression has precision 0.762, recall 0.970 and F1 0.853. It finds 32 of 33 inductees, with 10 false positives, and correctly rules out 652 of 662 non-inductees.

### 7.2 Is the gain from honours real?

With 33 test positives, point estimates are noisy. We ran a stratified, paired bootstrap of the test set: 2,000 resamples, with inductees and non-inductees resampled separately and the same resample applied to every model.

- **Best model vs the honours baseline.** The best model's PR AUC is 0.789 (95% percentile interval **0.659–0.967**); the honours baseline's is 0.647 (0.515–0.837). The intervals overlap, so this comparison alone is suggestive rather than conclusive.
- **Combined vs performance-only logistic regression.** The paired difference is **+0.089** (95% interval **0.008–0.185**), positive in 98.7% of resamples. Honours add information beyond stats.

The bootstrap captures test-sample uncertainty only. It does not capture retraining variance, model-selection effects or a different split.

### 7.3 Error analysis

All 11 errors of the best model at its threshold:

| Player | Type | Score | Hits / Wins | HR / SO | All-Star | Final BBWAA ballot |
|---|---|---:|---|---|---:|---|
| Barry Bonds | FP | 1.000 | 2,935 H | 762 HR | 14 | 66.0% (2022) |
| Roger Clemens | FP | 1.000 | 354 W | 4,672 SO | 11 | 65.2% (2022) |
| Gary Sheffield | FP | 0.997 | 2,689 H | 509 HR | 9 | — |
| Mark McGwire | FP | 0.994 | 1,626 H | 583 HR | 12 | 12.3% (2016) |
| Sammy Sosa | FP | 0.980 | 2,408 H | 609 HR | 7 | 18.5% (2022) |
| Rafael Palmeiro | FP | 0.937 | 3,020 H | 569 HR | 4 | — |
| Curt Schilling | FP | 0.932 | 216 W | 3,116 SO | 6 | 58.6% (2022) |
| Nomar Garciaparra | FP | 0.898 | 1,747 H | 229 HR | 6 | — |
| Jose Canseco | FP | 0.867 | 1,877 H | 462 HR | 6 | — |
| Kenny Lofton | FP | 0.864 | 2,428 H | 130 HR | 6 | — |
| Harold Baines | FN | 0.776 | 2,866 H | 384 HR | 6 | Elected by committee, 2019 |

- **Six of the ten false positives are among the highest-scored players in the test set**, and EDA flagged them before modelling (Figure 2): Bonds, Clemens, Sheffield, McGwire, Sosa and Palmeiro. All six have Hall-level statistics and honours.
  - Bonds and Clemens finished near 65% on their final ballots, short of the 75% required [5].
  - McGwire fell to 12.3% in 2016, after publicly acknowledging steroid use [3, 6].
  - The data contains nothing about PED allegations or other ballot context, so these errors are expected. They show the limit of a stats-and-honours model, not a flaw in its ranking.
- **Curt Schilling** reached 71.1% in 2021 and 58.6% in 2022 [4, 5]; the model scores him like an inductee.
- **Borderline cases** (Garciaparra, Canseco, Lofton) sit just above the threshold: strong peaks, awards or totals that did not translate into votes. These are genuine model errors.
- **The single false negative**, Harold Baines (score 0.776), was elected by the Today's Game Era committee in 2019. The model has no information about induction route, and committee picks tend to have weaker numbers than writers' picks: among inducted hitters, the median is 2,137 hits for committee picks and 2,584 for writers' picks.

**What the model leans on.** The largest standardized coefficients of combined logistic regression:

| Feature | Coefficient |
|---|---:|
| All-Star selections | +1.59 |
| Pitching wins | +0.84 |
| On-base % | +0.60 |
| Innings pitched | +0.52 |
| Batting average | +0.41 |
| Saves | +0.38 |
| Hits | +0.38 |
| ERA (lower is better) | −0.31 |
| WHIP (lower is better) | −0.29 |

One honour outweighs every individual stat. G, PA, R, H and RBI are collinear, so their weight is shared among them: a small coefficient on a single counting stat does not mean volume is unimportant.

### 7.4 What did not work

- **The milestones rule** (0.294) ranks poorly. It is binary, it misses the many inductees below every milestone (catchers, shortstops, durable pitchers), and it includes the PED cases.
- **The performance-only decision tree** (0.329) collapsed. At depth 4 it cannot represent the mix of hitter and pitcher stats, and its coarse leaves give few distinct scores to rank by.
- **Tree ensembles did not beat logistic regression** on any feature set, despite being more flexible.
- **The position χ² result** looked significant until we checked expected counts; the DH cell alone drove it.
- **The planned era-adjusted features** were not completed (Section 5).

---

## 8. Demo

The project has two demos. The HTML page was the live demo in our class presentation, because it lets the audience watch the models respond to changes. The notebook is the version you can step through and reproduce.

- **`notebooks/05_demo.ipynb`:** a short notebook walkthrough of the data, the scoreboard and one disagreement (Curt Schilling).
- **`reports/interactive_demo.html`:** a standalone page that re-implements the three fitted logistic regression models (performance, honours, combined). It uses each model's exported medians, scaled coefficients, intercept and training-selected threshold. Users pick a real player (e.g. Hank Aaron, Barry Bonds, Curt Schilling) or drag sliders, and the three models rescore live, showing how much each feature group moves the prediction.

---

## 9. Ethics and limitations

### Ethics

- **Not a character score.** The model sees statistics, position and honours, never conduct or voter reasoning. A false positive is a prediction error, not evidence of wrongdoing or of voter bias.
- **Careful language about real people.** The error analysis names real players. We separate documented ballot facts (vote percentages, public admissions) from allegations, and we do not claim that any controversy caused a result. Individual voters' reasons are not observable.
- **Learned human bias.** Honours are themselves votes (fan and player voting for All-Stars, writers' votes for awards). Any bias in them, such as big-market visibility, is learned by the model.
- **Exclusion.** Restricting to AL/NL statistics excludes Negro Leagues careers. Those players faced segregation, and their records are incomplete in this dataset. The model cannot judge them fairly, and we make no claims about them.

### Limitations

- **Labels can change.** Committees elect players decades after retirement, and the 2025 snapshot may miss later elections. Test-era negatives are the least settled.
- **Player-only target.** Joe Torre, inducted as a manager, counts as not inducted.
- **Incomplete coverage.** There is no era adjustment, defensive value, peak-season or postseason information. Early record gaps (SF, HBP, CS) are treated as zero, and WWII-shortened careers are not flagged.
- **Small test set and distribution shift.** 33 test inductees give wide intervals, and the test cohort has a lower base rate than training (4.7% vs 6.9%).

---

## 10. Reflection: with more time

- **Better features:**
  - league- and season-relative OBP, SLG and ERA, to remove era drift
  - best-5-season peaks
  - OPS, K/9 and win percentage
  - a reliever flag, so closers are not judged on starter stats
  - log(1 + x) for skewed counts
- **Better data handling:**
  - treat statistics not recorded in early eras as missing rather than zero
  - flag WWII seasons
  - test sensitivity to the 1946 cut-off, and to a "most of career after 1946" rule
- **Better evaluation:**
  - rolling time-based validation over several cut-off years, to measure split uncertainty
  - probability calibration
  - a writers-only label, to separate BBWAA and committee behaviour

---

## 11. Reproducibility

The repository contains:

- the raw data with checksums
- a single pipeline script, `src/data_prep.py`
- numbered notebooks `00`–`05`
- a pinned `requirements.txt` (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1)
- a `Dockerfile` using the same pins

`python src/data_prep.py` rebuilds `data/processed/hof_players.csv`. Notebooks `02` then `04` then reproduce every number in this report. Notebook `02` also writes the three logistic models' weights, medians and thresholds into `reports/interactive_demo.html`, so the demo is generated from code rather than copied by hand. Notebook `01` accounts for every player in the source `People` table, with a count for each exclusion. We verified this by running the pipeline and all six notebooks from a clean copy with the pinned versions: every notebook ran without errors, and every result in Section 7 was reproduced exactly. Setup instructions are in `README.md`.

---

## 12. Contribution statement

- **Alex (Yaye) Song (data and pipeline).**
  - Chose and validated the dataset and set up the repository.
  - Wrote `src/data_prep.py` (extraction, cleaning, joins, eligibility filters, time-based split) and notebooks `00`–`01`.
  - Wrote the README, `requirements.txt` and `Dockerfile`.
  - Presented the problem framing, data and live demo.
- **Lemi Miyu (exploratory analysis).**
  - Wrote `03_eda_visualizations.ipynb` and all `eda_*` figures: the imbalance, milestone, honours, position (χ²), era, voting-route and correlation analyses.
  - Wrote the findings-to-modelling table and the candidate features.
  - Presented the EDA.
- **Felix Nguyen (modelling).**
  - Wrote `02_modelling.ipynb`: baselines, the four model pipelines, the three feature sets and cross-validated threshold selection.
  - Produced the results table, the PR AUC chart and the coefficient analysis.
  - Presented modelling and results.
- **Wyatt Lee (evaluation, ethics, limitations).**
  - Wrote `04_evaluation.ipynb`: stratified paired bootstrap, confusion matrix, error analysis with sourced ballot context, ethics and limitations.
  - Wrote `05_demo.ipynb` and built `reports/interactive_demo.html`.
  - Presented evaluation, error analysis and ethics.

### Generative-AI disclosure

We used Claude (Anthropic) for four things: exploring candidate datasets and testing whether they could support the project, discussing possible approaches, assisting with programming, and writing documentation. This report was drafted with Claude Code from our notebooks, slides and code, and every number was re-checked against a fresh run of the pipeline. All members reviewed the submitted work and can explain every part of it.

---

## References

1. S. Lahman and SABR, *Lahman Baseball Database*, 2025 release, CC BY-SA 3.0. https://sabr.org/lahman-database
2. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *JMLR* 12, pp. 2825–2830, 2011.
3. Baseball-Reference, 2016 Hall of Fame voting. https://www.baseball-reference.com/awards/hof_2016.shtml
4. Baseball-Reference, 2021 Hall of Fame voting. https://www.baseball-reference.com/awards/hof_2021.shtml
5. Baseball-Reference, 2022 Hall of Fame voting. https://www.baseball-reference.com/awards/hof_2022.shtml
6. ESPN, "McGwire admits to steroid use," 2010. https://www.espn.com/mlb/news/story?id=4823389
