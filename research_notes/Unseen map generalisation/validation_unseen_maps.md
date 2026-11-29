# Validation protocols that predict performance on an unseen map when only one labelled map exists

Context: one labelled shaded orthographic map (5 m/px, about 8 x 20 km, about 10.8k panoramas), and a test on a different, larger, unlabelled map (10k panoramas). The same-map spatial band holdout (more than 2 km from any training panorama) scored 4774/10000. The real test scored worse than 9300 (lower is better). The map encoder and feature normalisation see the whole training map, so the holdout band is not truly unseen.

## 1. Spatial cross-validation, blocking and area of applicability: why same-region splits overestimate performance

### Takeaway
The ecology and remote-sensing literature is unambiguous: random or same-region validation inflates skill whenever train and test data share spatial structure. Spatially separated blocks, buffers larger than the autocorrelation range, and checks for feature-space extrapolation are the minimum standard. Even a correct spatial split within one region still measures interpolation, not transfer to a new region whose features fall outside the training distribution.

### Cited Findings
- Roberts et al. (2017), *Ecography* 40:913–929, a review: structured dependence (spatial, temporal, hierarchical, phylogenetic) makes random CV underestimate predictive error. They recommend block CV wherever such dependence exists, "even when residuals look uncorrelated" or the model already accounts for correlation — [EPA HERO record](https://hero.epa.gov/hero/index.cfm/reference/details/reference_id/5064786); [PDF](https://www.biometrie.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf)
- Roberts et al. also warn that blocking restricts the predictor ranges available during training. Block CV can therefore force extrapolation, and the choice of blocks needs care. It is a deliberate trade between optimism and pessimism — [EPA HERO](https://hero.epa.gov/hero/index.cfm/reference/details/reference_id/5064786)
- Ploton et al. (2020), *Nature Communications* 11:4540, forest biomass in central Africa (random forest, 11.8M trees). Random 10-fold CV gave R² = 0.53 (RMSPE 56.5 Mg/ha, 19%). Spatial 44-fold CV gave R² = 0.14 (RMSPE 77.5, 26%). A null model that predicts the training mean has RMSPE 82 (27.7%) — [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC7486894)
- Ploton et al., buffered leave-one-out (B-LOO, 0–150 km buffers in 10 km steps): R² is about 0.50 at 0 km, about 0.15 at about 50 km, and about 0 beyond 100 km, where it plateaus at null-model skill. A semivariogram put the autocorrelation range at about 120 km, and the spatial clusters used a 150 km maximum within-cluster distance — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7486894)
- Ploton et al. recommendations:
  - treat observations inside the autocorrelation range as pseudoreplicates;
  - make spatial folds larger than that range;
  - plot performance against train–test distance (B-LOO);
  - benchmark against a coordinates-only model and a null model;
  - do not trust residual-autocorrelation checks;
  - check that test conditions lie inside the training predictor range — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7486894)
- Meyer & Pebesma (2021), *Methods in Ecology and Evolution* 12:1620–1633, define the "area of applicability" (AOA) using a dissimilarity index (DI). DI is the distance in importance-weighted predictor space to the nearest training point, divided by the mean nearest-neighbour distance within the training set. The AOA threshold is the outlier-removed maximum DI seen under CV (the later software rule is the 75th percentile plus 1.5 x IQR). Inside the AOA, prediction error is comparable to CV error. Outside it, CV error does not hold — [arXiv 2005.07939](https://arxiv.org/abs/2005.07939); [waywiser paper](https://arxiv.org/pdf/2303.11312)
- A local point density (LPD) extension of the AOA (Schumacher, Knoth, Ludwig, Meyer, EGU 2024) adds how many similar training points surround a location, not just the nearest one. It is implemented in the R package CAST — [EGU24-10278](https://meetingorganizer.copernicus.org/EGU24/EGU24-10278.html); [CAST paper](https://arxiv.org/pdf/2404.06978)
- Counterpoint: spatial CV can *underestimate* map accuracy when reference data are spread randomly or regularly over the whole prediction area (Wadoux et al. 2021). Milà et al. (2022) showed that no standard CV method works universally; depending on the sampling design, each can over- or under-estimate badly — summarised in [Linnenbrink et al. 2024, GMD](https://gmd.copernicus.org/articles/17/5897/2024/)
- NNDM (Milà 2022) and kNNDM (Linnenbrink 2024) build CV folds so that the distribution of nearest-neighbour distances between test and train points matches the distribution between *prediction locations* and training data. kNNDM is the k-fold, scalable version and gave reasonably reliable accuracy estimates across sampling patterns — [GMD 17:5897](https://gmd.copernicus.org/articles/17/5897/2024/)
- Leakage framing: Kapoor & Narayanan (2023, *Patterns*) list 8 types of leakage across at least 294 papers in 17 fields. "Pre-processing on training and test sets" together is one of them. Once leakage was fixed in a civil-war case study, ML models no longer beat old logistic-regression baselines — [PMC10499856](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856); [reproducible.cs.princeton.edu](https://reproducible.cs.princeton.edu/)

### Inferences
- The team's 2 km band is spatial blocking *in label space only*. The map encoder and normalisation statistics have seen the validation band's pixels, which is the Kapoor & Narayanan "pre-processing on train and test" leakage. Any map-specific memorisation (texture statistics, per-map feature whitening, positional patterns) transfers to the validation band but not to a new map.
- The Ploton B-LOO curve is directly transferable: plot score against the distance from the validation panorama to the nearest training panorama (0, 0.5, 1, 2, 4 km and more). If the score is still improving or degrading at 2 km, 2 km is inside the effective autocorrelation range of the learned features, and the band is optimistic even before the leakage. Lunar terrain (crater fields, regional slope, a shared illumination direction) is plausibly correlated over many km. A plateau is the minimum evidence that the band measures anything like transfer.
- The 4774 vs >9300 gap (score about 2x worse) is similar in size to Ploton's R² collapse from 0.53 to about 0.14 and VIGOR's 3.7x recall drop (Section 2). This is the normal magnitude, not an anomaly.
- Use the AOA idea: compute a DI between the test map's encoder features and the training map's features, or between panorama embeddings. If most of the test map falls outside the AOA, no same-map CV number is trustworthy, and the only levers are domain-invariant features and synthetic or other-map validation.
- kNNDM-style thinking: the target "prediction distance" here is effectively infinite, since the whole map is new. No split inside one map can match it, so same-map validation is structurally an upper bound.

### Gaps
- Found no quantitative spatial-CV study on planetary (lunar or Mars) terrain-relative navigation or crater-matching.
- Did not retrieve the exact numbers from Roberts et al. (the review has case studies, but I did not extract figures).

## 2. Cross-area splits in cross-view geolocalisation (VIGOR, KITTI): construction and size of the gap

### Takeaway
The standard cross-view benchmarks define "cross-area" as *different cities or regions for train and test, with the test region's aerial imagery never seen in training*. Same-area splits share the reference imagery between train and test, which is exactly the team's current situation. The reported gaps range from a few points on easy lateral metrics to a 3–4x collapse on retrieval and metre-level accuracy.

### Cited Findings
- VIGOR (Zhu et al., CVPR 2021) has four US cities. **Same-area**: aerial images from all four cities serve as references for both train and test, and about 105k street panoramas are split randomly into about 52.6k train and 52.6k test. **Cross-area**: train on New York and Seattle (44,055 aerial, 51,520 street), test on San Francisco and Chicago (46,563 aerial, 53,694 street) — [VIGOR ar5iv](https://ar5iv.labs.arxiv.org/html/2011.12172)
- VIGOR results: proposed method top-1 recall 41.1% same-area vs 11.0% cross-area; SAFA+Mining baseline 38.0% vs 9.2%. Accuracy within 10 m: 25.5% same-area vs 6.2% cross-area (baseline 11.4% vs 2.8%), so about 4x worse cross-area — [VIGOR ar5iv](https://ar5iv.labs.arxiv.org/html/2011.12172)
- VIGOR's motivation: cross-area transfer is necessary "for cities where no GPS-tagged queries are available for training" — [VIGOR arXiv](https://arxiv.org/pdf/2011.12172)
- Newer methods still show the gap. Sample4Geo gets 77.86% (same) vs 61.70% (cross) top-1 on VIGOR, and UnifyGeo 82.80% vs 67.58% — [arXiv 2505.07622](https://arxiv.org/pdf/2505.07622). A street-view-only baseline gets 76.39 vs 58.93 — [arXiv 2408.05475](https://arxiv.org/pdf/2408.05475). These come from different papers and settings.
- KITTI cross-view (Shi & Li, CVPR 2022): "The Training and Test1 sets are from the same region, while Test2 is in a different area." There are about 19,655 training images, 3,773 in Test1 and 7,542 in Test2 — [ar5iv 2204.04752](https://ar5iv.labs.arxiv.org/html/2204.04752); [supplement](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Shi_Beyond_Cross-View_Image_CVPR_2022_supplemental.pdf)
- KITTI results (Shi & Li, Table 1): lateral accuracy within 1/3/5 m is 35.5/70.8/80.4 on Test1 vs 27.8/59.8/72.9 on Test2. Longitudinal (about 5/16/26%) and azimuth accuracy barely change. The geometry-driven parts generalised, and the appearance-driven lateral cue degraded — [ar5iv 2204.04752](https://ar5iv.labs.arxiv.org/html/2204.04752)

### Inferences
- Both benchmarks define the honest split by *disjoint reference imagery*. The team's band split corresponds to VIGOR "same-area", because the map tiles under the validation panoramas were seen in training. That predicts a large optimistic bias, as observed.
- A "leave-one-map-out" is impossible with one real map. The closest analogues are:
  - (a) cut the map into 2–3 large disjoint sub-maps (for example, split the 20 km length into thirds) and train with the held-out sub-map's *pixels* removed from the encoder, the normalisation statistics and any tiling or feature cache;
  - (b) synthetic maps as extra "cities" (Section 3).
- Sub-maps of about 8 x 6.7 km are still the same terrain type and the same illumination and processing chain, so expect leave-one-sub-map-out to land between the band score (4774) and the real test (>9300). Its value is in ranking methods, not in giving the absolute number.
- The KITTI pattern (geometry transfers, appearance does not) suggests a diagnostic. Break the error into components (for example, along-sun vs across-sun axes, or coarse cell vs fine offset) to see which cue is failing on the new map.

### Gaps
- Did not verify how other datasets (CVUSA, CVACT, Ford multi-AV) construct cross-area splits. CVACT has a separate test set in a different region, but this was not confirmed here.
- Did not find leave-one-city-out CV (multiple folds over cities) as a standard protocol in cross-view papers; most use a single fixed city split.

## 3. Synthetic or procedurally generated held-out environments as validation proxies

### Takeaway
Simulation-based validation predicts real *rankings* well only when the simulator is matched to the target's appearance and dynamics. Heavily randomised simulation predicts rankings worse than matched simulation, and naive validation loss is worse still. Judge a synthetic validation set by rank correlation with the few real signals available, not by its absolute score.

### Cited Findings
- SIMPLER (Li et al. 2024), robot manipulation, six checkpoints on Google Robot tasks: in-distribution validation MSE (no simulation) ranks real policies poorly (MMRV 0.375, Pearson r 0.308). SIMPLER with variant aggregation (randomised visuals) gets MMRV 0.143, r 0.778. SIMPLER with visual matching gets MMRV 0.056, r 0.924 — [arXiv 2405.05941](https://arxiv.org/html/2405.05941v1)
- SIMPLER lessons:
  - closing the visual gap helped only when background, object and robot textures were matched *jointly*; any one alone gave no improvement;
  - variant aggregation (domain randomisation) ranked less reliably than visual matching, because its larger visual shifts confuse appearance-sensitive policies;
  - in the Drawer ablation, full matching cut MMRV from 0.087 to 0.050 and the real–sim success gap from 0.272 to 0.136 — [arXiv 2405.05941](https://arxiv.org/html/2405.05941v1)
- Metrics: Pearson r checks linear fit only and "does not reflect the range of values". MMRV (mean maximum rank violation) checks ranking — [SIMPLER site](https://simpler-env.github.io); a 2026 follow-up argues Pearson is unstable when policies have similar real scores and adds Spearman — [arXiv 2606.10366](https://arxiv.org/pdf/2606.10366)
- Gaussian-splatting real-to-sim evaluation reports "strong correlation" between simulated and real success, and ablations show both rendering and dynamics fidelity matter — [arXiv 2511.04665](https://arxiv.org/abs/2511.04665); GSWorld makes a similar claim — [arXiv 2510.20813](https://arxiv.org/html/2510.20813v1). Poor sim-to-real correlation is cited as the main reason simulation is rarely used for evaluation — [arXiv 2511.04665](https://arxiv.org/html/2511.04665v2)

### Inferences
- For this problem, a "matched" synthetic validation map renders DEM-based terrain with the *same* shading and orthographic pipeline, sun geometry distribution, 5 m/px resolution and panorama camera model as the competition data. Aim the DEM statistics (crater density, slope distribution, roughness) at the *test* region where possible, not the training region.
- Use several synthetic maps (for example 3–5, with different DEM seeds, sun azimuth and elevation, and crater densities). Report the mean and spread, and treat each as a separate "city" in a leave-one-city-out sense. Never let a validation synthetic map's pixels into the encoder or normalisation during training.
- Calibrate the proxy. Score several model variants (for example 5–10 checkpoints or ablations) on (a) the band holdout, (b) the held-out sub-map, (c) the synthetic maps, and (d) the real test leaderboard where submissions exist. Compute Spearman and MMRV between each proxy and the leaderboard. Keep the proxy that ranks best. The already-known pair (4774 band vs >9300 test) is one calibration point. Each leaderboard submission adds another.
- Per SIMPLER, the synthetic proxy predicts *relative* performance better than absolute performance. Expect an offset between synthetic and real scores, and use it for model selection, not as a test-score forecast.
- Risk: if training also uses synthetic data from the same renderer, a synthetic validation map is in-distribution for the renderer's artefacts. Keep a renderer-style or parameter regime unseen in training for validation (for example a held-out sun-elevation band or a DEM source).

### Gaps
- Found no published study measuring how well synthetic DEM-rendered terrain validation predicts real planetary or aerial localisation performance.
- Did not retrieve exact correlation coefficients for the Gaussian-splatting evaluation papers.

## 4. Label-free performance estimation under distribution shift (ATC, DoC, agreement-on-the-line, disagreement) and applicability to regression/localisation

### Takeaway
The confidence and agreement estimators work reasonably for classifiers under natural shifts, but they assume something that is not guaranteed under large shifts: either calibration transfers, or the ID–OOD relationship is linear across models. They tend to overestimate accuracy as true accuracy drops, which is the regime this team is in. Localisation can be cast as classification over map cells (a heatmap argmax), which makes ATC and agreement applicable. Use them as relative diagnostics, not absolute forecasts.

### Cited Findings
- ATC (Garg, Balakrishnan, Lipton, Neyshabur, Sedghi, ICLR 2022): pick a threshold on a confidence score (max softmax or negative entropy) such that the fraction of *source* validation points above it equals source accuracy. Predicted target accuracy is then the fraction of unlabelled target points above the threshold. On WILDS, ImageNet, BREEDS, CIFAR and MNIST it estimates target accuracy 2–4x more accurately than prior methods (some versions say 2–3x) — [arXiv 2201.04234](https://arxiv.org/abs/2201.04234v2); [ICLR](https://iclr.cc/virtual/2022/poster/6847)
- DoC (Guillory et al., ICCV 2021): distributional distances (Fréchet, MMD) fail to predict performance under shift. Raw average confidence is overly optimistic. The *difference* in average confidence between source and target, fed through a regressor fitted on synthetic calibration shifts, predicts the accuracy change — [ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Guillory_Predicting_With_Confidence_on_Unseen_Distributions_ICCV_2021_paper.html); [arXiv 2107.03315](https://arxiv.org/abs/2107.03315v2)
- DoC limitations: the regressors are model-specific, and for some synthetic shifts the method made predictions less accurate — [supplement](https://openaccess.thecvf.com/content/ICCV2021/supplemental/Guillory_Predicting_With_Confidence_ICCV_2021_supplemental.pdf)
- Agreement-on-the-line (Baek, Jiang, Raghunathan, Kolter, NeurIPS 2022): when accuracy-on-the-line holds, the OOD agreement between pairs of models is linearly related to their ID agreement, with the same slope as accuracy. Agreement needs no labels, so the ALine-D method can estimate OOD accuracy, and it beats baselines even when the phenomenon holds only roughly. The paper notes it "appears to only hold for neural network classifiers" — [NeurIPS 2022](https://neurips.cc/virtual/2022/poster/53749); [arXiv 2206.13089](https://arxiv.org/pdf/2206.13089.pdf)
- Accuracy-on-the-line (Miller et al., ICML 2021), the prerequisite: across many models, ID and OOD accuracy are strongly linearly correlated after a probit transform on many natural shifts, though not all — [arXiv 2107.04649](https://arxiv.org/abs/2107.04649)
- Disagreement-on-the-line for *regression*: Lee, Moniri, Huang, Dobriban, Hassani (ICML 2023) analyse random-features regression. Whether the phenomenon holds depends on shared randomness, regularisation and parameterisation regime, and the disagreement line and the risk line can have different intercepts, which leads to inaccurate OOD estimates — [arXiv 2301.13371](https://arxiv.org/abs/2301.13371v2); [slides](https://www.seas.upenn.edu/~bemoniri/Research/ICML2023/ICML2023_Slides.pdf)
- Jiang et al.'s disagreement work: test error is approximated by the disagreement rate between independently trained runs, with calibration error bounding the difference — [via par.nsf.gov summary](https://par.nsf.gov//servlets/purl/10447502)
- Agreement-on-the-line extends to fine-tuned foundation models, including some regression tasks, beating other estimators "by a significant margin" — [arXiv 2404.01542](https://arxiv.org/html/2404.01542v1)
- Known failures:
  - unsupervised accuracy estimators "typically yield poor estimates" because models calibrated on source are rarely calibrated on unseen domains — [arXiv 2306.00312](https://pdf.arxiv.org/pdf/2306.00312);
  - existing methods "tend to severely overestimate accuracy as the true accuracy drops" — [search summary of a 2023 provable-bounds paper](https://pdf.arxiv.org/pdf/2306.00312) (exact paper not verified);
  - covariate-shift estimators perform poorly for detection because they ignore its regression component, which motivated box-stability estimators (prediction consistency before and after NMS) — [ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Yoo_Automated_Model_Evaluation_for_Object_Detection_via_Prediction_Consistency_and_ICCV_2025_paper.pdf); [Box stability](https://ar5iv.labs.arxiv.org/html/2403.13803)
- Distance in feature space between source and target improves performance estimation under covariate shift (Roschewitz et al., ICCVW 2023). Samples far from the training distribution should be flagged, not trusted — [arXiv 2308.07223](https://arxiv.org/pdf/2308.07223)

### Inferences
- Localisation by heatmap or score map over map positions *is* a classifier over cells, so ATC and DoC transfer directly. "Correct" is defined as within the competition's distance tolerance, using the max-score or the peak margin (top-1 minus the best distinct top-k peak) as confidence. Fit the ATC threshold on the honest proxy (held-out sub-map or synthetic map), not on the leaky band.
- Agreement: train 3–5 models that differ in seed, augmentation or architecture. Measure pairwise *location agreement* (fraction of panoramas whose top-1 predictions are within the tolerance radius of each other) on the proxy and on the test map. A large drop in agreement on the test map relative to the proxy is a strong label-free warning. If agreement-on-the-line holds across the model zoo on proxies, it gives a test-score estimate. Validate the line on the synthetic maps first, since the regression theory shows intercepts can diverge.
- Calibration is the weak point: a model that memorised the training map is *confidently wrong* on a new one. ATC will over-predict. DoC (the change in confidence) is the more robust direction signal.

### Gaps
- Found no paper that applies ATC, DoC or agreement-on-the-line specifically to cross-view or map-based metric localisation.
- Did not verify the exact paper behind the "severely overestimate as accuracy drops" claim; treat it as indicative.

## 5. Practical protocol design for this competition

### Takeaway
Build a validation ladder whose rungs are increasingly honest:
1. the current band, which is leaky;
2. the band with its pixels masked out of the map encoder and normalisation;
3. a leave-one-sub-map-out split, with sub-maps trained fully blind;
4. several matched synthetic DEM maps;
5. label-free diagnostics on the real test map.

Calibrate the ladder against leaderboard submissions, and choose models by the rung that ranks submissions best.

### Cited Findings (supporting principles)
- Remove held-out data from all preprocessing, including normalisation and feature fitting — [Kapoor & Narayanan 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856)
- Make holdout blocks larger than the autocorrelation range, and show performance as a function of train–test distance — [Ploton et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7486894)
- Honest cross-view evaluation uses disjoint reference imagery and regions — [VIGOR](https://ar5iv.labs.arxiv.org/html/2011.12172); [Shi & Li 2022](https://ar5iv.labs.arxiv.org/html/2204.04752)
- Check whether target inputs lie in the training feature space (AOA / DI) — [Meyer & Pebesma 2021](https://arxiv.org/abs/2005.07939)
- Matched simulation ranks models far better than in-distribution validation loss (r 0.92 vs 0.31) — [SIMPLER](https://arxiv.org/html/2405.05941v1)

### Inferences (recommended protocol)
1. **Fix the leakage first (cheap).** Rebuild the band validation so the band's map pixels (plus a margin of at least the encoder's receptive field or tile size) are masked or cropped out of the map encoder input, any per-map mean and std or whitening, PCA, any cached tiled features, and any self-training or pseudo-labelling pass. At inference, encode the band region *as if new*. Only per-map statistics computed from that region alone, as on the test map, are allowed. If normalisation is per-map at test time, do the same per-region at validation. The jump from 4774 toward 9300 shows how much the encoder or normalisation is memorising.
2. **Leave-one-sub-map-out (LOSO).** Split the 8 x 20 km map into 3 sub-maps along its long axis. Train 3 models, each blind to one sub-map's pixels and panoramas, with a buffer gap of 1–2 km between sub-maps. Report mean and spread. Train the map head on only the training sub-maps. If this costs too much compute, use it only for the final candidate shortlist.
3. **Distance curve.** On LOSO or the masked band, plot score against distance to the nearest training pixel or panorama, B-LOO style. The plateau value estimates "new-terrain" performance. If there is no plateau within the available distances, the real test can be expected to be worse still.
4. **Synthetic map suite.** Render 3–5 synthetic DEM maps, at least as large as the test map, with the competition's shading, sun and camera pipeline, and about 1–2k panoramas each. Vary DEM seeds, terrain types and sun parameters, and include at least one regime absent from synthetic training data. These serve as extra "cities". Report per-map scores. If the test map is larger, search-space size matters: the score likely degrades with map area because there are more distractors, so match the area.
5. **Calibrate proxies against the leaderboard.** For each submitted model, record band, masked-band, LOSO, synthetic and actual test scores. Compute Spearman and MMRV. Adopt the proxy with the best rank agreement, and fit a linear map from proxy to test score for rough forecasting.
6. **Label-free diagnostics on the real test map:**
   - (a) Peak-margin and max-score distributions on test vs proxy: a left-shifted margin distribution shows confidence collapse. Apply ATC thresholds fitted on LOSO or synthetic data.
   - (b) Spatial uniformity of predicted locations: if the test map's ground panoramas are spread roughly uniformly, predicted positions should be too. Strong clustering (many predictions collapsing onto a few distinctive features or map borders) signals failure. Measure it with a 2D histogram entropy, a nearest-neighbour distance ratio, or a Ripley-K-style comparison against the proxy's ground truth.
   - (c) Ensemble or seed agreement within the tolerance radius.
   - (d) Test-time augmentation consistency (for example sun-mirrored or rotated panoramas should give consistent predictions).
   - (e) An AOA-style DI between test-map encoder features and training-map features, to flag regions that are out of distribution.
   - (f) Where panoramas come in sequences or have known neighbours, physical-consistency checks on predicted relative positions.
7. **Model-selection rule.** Choose by the calibrated honest proxy (LOSO or the synthetic mean), never by the band. Favour architectures whose band–LOSO–synthetic gap is smallest, since that gap is a direct measure of map memorisation.

### Gaps
- No published source validates spatial-uniformity-of-predictions as a performance estimator. It is a reasoned diagnostic, not an established method.
- The number of sub-maps or synthetic maps needed for a stable ranking is unknown. SIMPLER used about 6 checkpoints for its correlations, so keep the calibration set to at least 5–6 submissions.
- The test map's sun geometry, terrain type and panorama sampling density relative to training are unknown here. These determine how matched the synthetic suite must be.
