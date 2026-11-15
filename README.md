# Diagnosing Mathematics Knowledge Gaps in Palestine with Explainable AI: Insights from TIMSS 2023

Code and result summaries for my MSc thesis in Data Science (Al-Azhar University, Gaza).

**Author:** Heba Alqedra<br>
**Supervisor:** Prof. Ali Abu Zaid

The study asks whether eighth-grade students differ not only in how much mathematics they know but in *where* their
relative strengths and gaps lie across the four TIMSS content domains (Number, Algebra, Geometry and Measurement, Data
and Probability), whether contextual variables can predict these profiles, which variables the predictions rely on, and
how far the whole framework carries over to Palestine.

![Research design](docs/fig4_1_design.png)

## Design in brief

| | |
|---|---|
| Development sample | Jordan, Morocco, Iran, Uzbekistan, Côte d'Ivoire (all TIMSS 2023 Grade 8 systems classified lower-middle-income by the World Bank, FY2024); 34,434 students in 1,019 schools |
| Transportability sample | Palestine; 6,520 students in 198 schools |
| Items | 213 mathematics items (digital and paper versions linked); each student answered a median of 25 |
| Stage 1: diagnosis | A latent class model extended with a continuous proficiency factor (2PL/GPCM). Classes differ only in domain *offsets* that sum to zero, so they describe relative strengths and gaps, not overall level. Estimated by marginal maximum likelihood (EM), with unanswered and not-administered items handled by full-information estimation |
| Stage 2: prediction | XGBoost with a multi-class focal loss, trained on posterior class probabilities; 207 student and school variables; school-level train/test split; Optuna tuning |
| Stage 3: explanation | TreeSHAP, global, class-specific and local; compared with a model predicting overall proficiency |
| Palestine | All parameters applied without re-estimation; a separate re-estimation with a parametric bootstrap tests whether the profiles themselves transfer |

## Main results

**Five profiles of relative strength and weakness** (offsets in logits, 95% school-cluster bootstrap intervals in the
thesis, Table 5.4):

| Class | Size | Relative strength | Relative gap |
|---|---|---|---|
| 1 | 25.5% | Geometry and Measurement (0.23), Algebra (0.13) | Number (−0.19), Data and Probability (−0.16) |
| 2 | 24.5% | Data and Probability (0.35) | Geometry and Measurement (−0.25) |
| 3 | 22.2% | Number (0.34) | Data and Probability (−0.25), Algebra (−0.08) |
| 4 | 15.6% | Geometry and Measurement (0.26), Data and Probability (0.24) | Algebra (−0.46) |
| 5 | 12.1% | Algebra (0.55) | Geometry and Measurement (−0.30), Data and Probability (−0.23) |

![Profiles](docs/fig5_2_profiles_with_ci.png)

* The profile patterns were largely stable across 200 bootstrap samples, twelve random starts, the treatment of
  unanswered items, and the omission of any one country. Individual students, however, are classified with
  considerable uncertainty (mean posterior probability of the most likely class .36, entropy .10), because each student
  answers only four to eight items per domain.
* Contextual variables predict profile membership only slightly better than chance (macro-F1 .234, Cohen's κ .043,
  95% CI .026 to .057), although clearly better than the baselines. The same variables explain 43% of the variance in
  overall proficiency. They say much more about *how well* students perform than about *where* their gaps lie.
* The predictors of profile membership are weak and partly reflect differences between education systems
  (instructional time, school closure during COVID-19, language of instruction); the predictors of proficiency are
  stronger and different (confidence, expectations, attendance, school socioeconomic composition).

![Level versus profile](docs/fig5_6_shap_level_vs_profile.png)

* In Palestine, classification with the development-phase model was as distinct as in the development sample and
  prediction stayed at a similar low level, but the profiles transferred only in part (correlation of offsets .65;
  the difference exceeds what sampling error would produce, p < .025).

## Repository layout

```
R/dommix.R                 estimation code for the extended latent class model (EM, quadrature, classification)
scripts/1_data             scoring, paper/digital linking, merging, contextual variables
scripts/2_diagnosis        model fitting, bootstrap, simulation, checks, classification of Palestine
scripts/3_prediction       XGBoost with focal loss, baselines, leave-one-country-out, prediction intervals
scripts/4_explanation      SHAP for the proficiency model, class-specific directions and local example
scripts/5_reporting        figures and tables used in the results chapter
results/                   summary tables (CSV/JSON) and figures produced by the scripts
docs/                      figures shown in this README
```

## Running the analysis

**Data.** The TIMSS 2023 International Database (Grade 8, R format) is published by the IEA and the TIMSS & PIRLS
International Study Center and is not redistributed here. Download it from the IEA Data Repository (<https://www.iea.nl/data-tools/repository>) and point
`TIMSS_DIR` to the folder that contains `2_Data Files` and `3_Supplemental Material`.

**Paths.** Every script reads two environment variables:

```
THESIS_DIR   working folder for data/, fits/ and results/ (default: current folder)
TIMSS_DIR    TIMSS 2023 Grade 8 database
```

**Software.** R 4.5.2 (packages in `install_packages.R`) and Python 3.13 (`requirements.txt`).

**Order.** Scripts are numbered in the order they were run. Approximate run times on a 4-core laptop:

| Step | Script | Purpose | Time |
|---|---|---|---|
| 1 | `01_scoring_merging.R` | score items, link paper and digital versions, build response matrices | minutes |
| 2 | `04_context_prep.R`, `04b_var_labels.R` | contextual predictors and labels | minutes |
| 3 | `02a_fit_profile_models.R 1 2 3 4 5 6` | fit models with 1 to 6 classes, 4 random starts each | 5 to 7 h |
| 4 | `02b_summarise_profiles.R` | fit table, profiles, best solutions | minutes |
| 5 | `check_k1_vs_mirt.R` | one-class model against the `mirt` package | minutes |
| 6 | `02e_standard_lca_baseline.R` | standard latent class model for comparison | 10 min |
| 7 | `02d_bootstrap_ci.R 5 200` | school-cluster bootstrap of the five-class model | 6 h |
| 8 | `03_classify_palestine.R 5` | classify Palestinian students with fixed parameters | minutes |
| 9 | `05_predict_explain.py SC 40 soft` | tuning, training, evaluation and SHAP of the profile model | 10 h |
| 10 | `05_predict_explain.py SCT 40 soft` | same with teacher variables (robustness) | 2 h |
| 11 | `06_level_contrast.py`, `09_level_shap.py` | proficiency (comparison) model and its SHAP values | 1 h |
| 12 | `10a_simulation_fit.R <r>`, `10b_simulation_summary.R <r>` | recovery simulation, replications r = 1, 2, 3 | 1 to 2 h each |
| 13 | `11_palestine_own_profiles.R`, `11b_palestine_transfer_test.R` | Palestine-own profiles and parametric bootstrap | 4 h |
| 14 | `12_loco_profiles.R` | leave-one-country-out re-estimation | 3 h |
| 15 | `13_loco_predict_logistic.py` | logistic baseline and leave-one-country-out prediction | 10 min |
| 16 | `14_extra_starts.R` | eight additional random starts | 3 h |
| 17 | `15_mode_dif.R` | differential item functioning, paper versus digital | 5 min |
| 18 | `16_ch5_numbers.R`, `18_ch5_shap_extras.py`, `20_prediction_bootstrap.py` | remaining descriptive results and intervals | 30 min |
| 19 | `17_ch5_figures.py`, `19_fig4_1_design.py` | figures | minutes |

Long-running scripts save their progress and can be restarted after an interruption. The sensitivity analysis with
unanswered items scored as incorrect used the same pipeline with omitted codes scored 0 in `01_scoring_merging.R`; its
working folder (with its own `data/` and `results/`) is read by `16_ch5_numbers.R` through `OMITTED_AS_INCORRECT_DIR`.

**Reading the code.** Every script has short comments explaining each step. Numbers reported in the thesis are marked
`-> Sec. x.y` or `-> Table 5.x`, and lines that write files are marked as save lines. Most scripts end with a section
"Look at the saved results without re-running", which reads the saved outputs in seconds; in R it sits inside
`if (FALSE) { ... }`, so run its lines one by one.

## Notes

* Analyses are unweighted: class proportions describe the pooled sample, not national populations.
* SHAP values describe how the trained model uses each variable; they are associations, not causal effects.
* Random seeds are fixed in every script.
