# Lunar X-view: independent critique of the current approach

Date: 2026-11-11. Reviewer stance: sceptical by request.

Tags used below:
- **[V]** means I read it on the source page during this review.
- **[K]** means it comes from my prior knowledge of the literature and I did not re-read the source this session.
- **[I]** means my own inference or arithmetic.

---

## 0. The one-paragraph verdict

You are optimising the wrong stage. The public leaderboard shows that other teams solved the problem you are treating as the stretch goal, within ten days of launch:
- Several teams localise 40-66% of test panoramas to within 100 m.
- Two of them place almost all of those localised panoramas inside 5 m.

Your horizon model places 3 of 5,000 public panoramas within 100 m. A crater refinement stage cannot fix that, because it needs a coarse fix your models cannot supply.

The evidence points to dense, translation-equivariant ground-to-map matching, searched exhaustively over the whole test map. In practice that means projecting the panorama's near field to a bird's-eye view (BEV) and correlating it against the map. This is the approach used by Censible, OrienterNet and CCVPE.

Skyline and crater geometry are second-order signals in this dataset. There is also a live rules risk in the plan to train on LROC NAC DTMs, because the organisers say the competition terrain itself comes from LROC NAC DTMs.

---

## 1. What the competition actually says (verified)

### Sources read
- Kelvins pages: https://kelvins.esa.int/lunar-x-view/ (home, challenge, data, scoring, rules, submission-rules, leaderboard, discussion threads 117, 121-125).
- Zenodo record: https://zenodo.org/records/23657140
- Organisers' paper: Nguyen, Märtens, Chin, "Learning Cross-view Correspondences for Geo-localization on Planetary Surfaces", arXiv 2606.29821, to appear at SPAICE 2026. https://arxiv.org/abs/2606.29821

### Task [V]
- Predict metric (x, y) for each of 10,000 unlabelled test panoramas against a single 5 m/px orthographic map. No DEM and no local time are provided.
- The pages say the challenge is meant to be solved "from pixels only".
- The challenge page says the map is "approximately 750km²".
  - [I] The submission pixel-to-metre formula gives x = -5310 + 5(u + 1/2) and y = 26980 - 5(v + 1/2).
  - With 2136 x 10794 px, that is a 10.68 x 53.97 km map, or about 576 km².
  - Your 576 km² figure is right. The 750 km² on the page is loose, possibly train plus test.

### Scoring [V]
- Error: d_i = Euclidean distance in metres.
- β = log(100)/160.
- Penalty:
  - p = 0 if d ≤ 5.
  - p = (1 - e^(-β(d-5))) / (1 - e^(-95β)) if 5 < d < 100.
  - p = 1 if d ≥ 100.
- Public score = 2 x Σ over the public half (5,000 panoramas). Final score = Σ over all 10,000. Lower is better.
- The leaderboard also shows "#loc <100m". It does not affect ranking.

How your understanding compares:
- **The "averaged x 10,000" reading is effectively correct.** The score is an unnormalised sum over 10,000, so it equals the mean penalty x 10,000.
- **The ramp is not log-shaped.** It is an exponential-saturation (concave) curve.
  - The page does not state the log base. [I] With the natural log, the uncapped curve would reach 0.99 at 165 m.
  - [I] Penalty values: 7.5 m → 0.07; 10 m → 0.14; 15 m → 0.27; 20 m → 0.375; 30 m → 0.55; 50 m → 0.78; 70 m → 0.90; 90 m → 0.98.
  - So a 50 m answer is worth almost nothing (0.22 saved). A 10-15 m answer is worth most of the credit.
- **5 m is one map pixel.** [I] Zero penalty requires sub-pixel registration.

### Submission limits [V]
- One submission per 24 h. The organiser post of Nov 6 ("Change in submission limit") reduced it from two.
- The Rules page is internally inconsistent: one section says one, the Teams section still says two. Assume one.
- The leaderboard uses the public 50%. The final ranking uses all 10,000.
- Format: a JSON object keyed by exact filename, with x and y in metres.

### External data and source terrain
- **Zenodo [V]:**
  - The terrain is "based on high-resolution LROC/NAC DEMs", with lower-resolution LROC/WAC DEMs embedded around it for horizons.
  - The location is undisclosed and perturbed.
  - PANGU added small rocks and "synthetic craters not present in the DEM".
  - Lighting: Hapke 0.9 / Lambert 0.1 with opposition effect. Sun angles come from SPICE for an assumed near-polar site.
  - Texture comes from Yutu regolith. Shot, read and dark-current noise were added.
  - Known artefacts: seamlines, texture repetition, blurry mixed-resolution areas, stitching distortion, white-pixel artefacts.
- **Challenge page [V]:**
  - The organisers "heavily modified" the terrain.
  - Quote: "we discourage competitors to identify the foundational DEM of our Lunar regions".
- **Rules page [V]:** silent on external data, pretrained models and manual labelling.
- **Discussion #122 [V]:**
  - The organiser (darioizzo) said "Data augmentation techniques are allowed", including with proprietary tools such as PANGU.
  - They added that the pipeline deliberately perturbs images and DEMs to minimise any advantage from using the same renderer.
- **Discussion #124 [V]:** the organiser said any training-time idea is allowed. A multiview approach, using correlations between panoramas, is also allowed "if the data is dense enough".

### AI disclosure [V]
- Teams that use AI agents **must** disclose models and harness versions in the "AI agent disclosure" thread (#121) to be eligible for the final ranking.
- Non-disclosure is treated as fraud.
- Agents may not hold accounts, post or submit.
- [I] As of today, no "geostar" post appears in that thread. If that is your team and you use Claude Code, this is a zero-effort fix that protects every point you score.

### Organiser hints [V]
- Lighting changes, long shadows, repetitive terrain and huge viewpoint change are flagged as the core difficulties.
- Censible (Mars, 0.36 m mean error) is cited as the inspiration.

### Organisers' paper [V]
- TransGeo trained from scratch on an earlier prototype: 10,438 panoramas, camera at 7.5 m (not 2.5 m), about 130 km².
- One-to-one retrieval: R@1 = 87.9% under matched lighting. **This collapses to 4.0% when the sun azimuth is rotated 180° without retraining.**
- Tile-based off-centre retrieval: only about 10% R@1 even with their "ring mining".
- The authors recommend sun-angle augmentation but did not test it.
- [I] So the organisers themselves found global-descriptor retrieval brittle to lighting and weak off-centre. That matches your own polar-model failure.

### Public leaderboard on 2026-11-11 [V]
The last column is my arithmetic [I]: mean penalty among the panoramas each team places within 100 m.

| Team | Score | #<100 m (of 5,000) | Mean penalty of those within 100 m [I] |
|---|---|---|---|
| Foldons | 4871 | 3314 | 0.23 (~13 m typical) |
| ClairDeLune | 5029 | 2545 | **0.023 (nearly all inside ~5-6 m)** |
| bingbonk | 5845 | 2115 | **0.018** |
| Sumatorikki | 7757 | 1386 | 0.19 |
| Team HRI | 8538 | 2012 | 0.64 |
| ALTEC | 8701 | 675 | 0.04 |
| Knidos / iLunatici / Waldo / ATLAS | 9540-9816 | 230-264 | — |
| geostar (you?) | 9997.8 | 3 | 0.63 |
| Starter kit | 9999.5 | — | — |

Two notes on this table:
- [I] The #<100 m column must be counted over the public 5,000. Over all 10,000, ClairDeLune's and Foldons' numbers would imply negative residual penalty.
- [I] The bimodality is the most important fact here. ClairDeLune and bingbonk are either essentially exact or more than 100 m off, with almost nothing in between.
  - That is the signature of a precise registration method with a capture basin: right answer to sub-pixel, or wrong basin.
  - It shows that sub-5 m localisation from pixels is achievable for about half the test set, with one or a few submissions. The bottleneck is entirely finding the basin.
  - Watchpoint76 disclosed a ResNet-34/18 two-tower InfoNCE retrieval model and scores 9999.5. [V] for the method, [I] for the conclusion: this confirms that global retrieval is a dead end here.

---

## 2. Does the approach fit the scoring function?

[I] Where points come from:
- Every panorama starts at penalty 1.
- Moving one from more than 100 m to 15 m saves 0.73. Moving it from 15 m to 5 m saves another 0.27.
- **About 75% of the available credit is earned just by reaching about 15 m.** The last 10 m (crater refinement territory) is worth about a quarter.

Crater pipeline, best case on its own synthetic numbers:
- It needs ≥2 visible craters, which applies to about 50% of panoramas.
- It needs a correct coarse prior within about 1 km. Honest validation gives that for 10-20%, and on the test leaderboard it is essentially 0% within 100 m.
- With a learned catalogue and a 1 km prior it gets 15% within 5 m. That figure is already conditioned on having the prior.
- Expected fraction within 5 m on test ≈ 0.15 x P(prior correct) ≈ 0.15 x (0.1-0.2) ≈ **1.5-3%**, before any sim-to-real loss.
- That is about 150-300 panoramas out of 10,000, or about **-150 to -300 points**. It would move you from about 9998 to about 9700-9850: mid-table today, and it will sink as others improve.
- An optimistic real-domain discount (detector recall on PANGU panoramas of 50%) halves this again.

Meanwhile the leaders are at 4871-5029. **The crater plan has a hard ceiling far below where the competition already is.** Even a perfect crater stage would need a coarse stage of the quality the leaders already have. With such a stage, you would mostly already be inside 15 m.

The horizon/skyline signal:
- Your zero-shot result: true location in the top 2.5% of the map for 12 of 24 panoramas.
- [I] 2.5% of 576 km² is about 14 km², a radius of about 2 km. That is a useful prior, not a localisation.
- n = 24 gives a 95% CI of roughly 30-70% for the "half" figure.
- On the test region (smoother relief, fewer skyline peaks) skyline information is structurally lower.
- [I] The geometric horizon from 2.5 m on a sphere of radius 1737 km is about 2.9 km. On smooth terrain, much of the skyline is the local horizon a few hundred metres away, which says little about absolute position.

## 3. Biggest technical risks

### 3.1 Sim-to-real gap (your renderer vs PANGU)
Your `lunar_render.py` is a credible approximation. It uses Lommel-Seeliger 0.9 + Lambert 0.1 with opposition surge, cast shadows, randomised noise and synthetic craters. But it differs from PANGU in five ways:
- Hapke vs Lommel-Seeliger.
- Real Yutu texture vs sinusoid micro-texture.
- PANGU's own rocks and crater morphology.
- Blur from mixed resolution layers and seamlines [V, Zenodo].
- The organisers' deliberate perturbations [V, #122].

A detector trained only on your renders and evaluated only on your renders tells you nothing about PANGU recall.

The organisers' own paper shows how sensitive learned models are to rendering conditions: the 180° sun-rotation collapse. [I] Expect a large drop.

**You have 10,808 real PANGU panoramas with exact poses and a PANGU map.** Any panorama crater detector must be trained or at least validated there. You can derive labels by projecting map-detected craters into training panoramas using the known pose.

### 3.2 Crater visibility from 2.5 m
[I] Geometry, at 1108 px/rad horizontal (6965 px / 2π):
- A crater of diameter D at range r occupies a vertical band of roughly h·D/r² rad, where h = 2.5 m.
  - D = 20 m at r = 50 m: about 23 px tall. Detectable.
  - D = 20 m at r = 150 m: about 2.5 px tall. A sliver, often indistinguishable from a shadow band or a rock.
- Map-side detectability needs D ≳ 15-20 m (3-4 px at 5 m/px).
- So the usable overlap is craters of about 20-60 m within about 30-120 m.
  - Your "8-300 m away" range is optimistic at the far end.
  - The ≥2-crater fraction on PANGU panoramas will likely be below your synthetic 50%.

Further problems:
- Low sun angles mean the visible cue is mostly the far wall or the shadowed near wall, which flips with sun azimuth. Matthies et al. 2022 found monocular detection worst with the sun behind the camera [K, cited in your own notes].
- Near-rim occlusion hides the interior.
- PANGU's "synthetic craters not present in the DEM" [V] are the small ones. They will be both the most numerous in the panorama and the least reliable in the map.

### 3.3 The coarse stage is the weakest link, and the plan depends on it
Every refinement method has a capture basin. Your coarse stage puts about 0% of test panoramas within 100 m and about 10-20% within 1 km on honest validation, which is likely lower on test.

[I] A pair-wise constellation search inside a 1 km radius (about 3 km²) is already ambiguous on self-similar crater fields: the organisers warn about repetitiveness [V]. Your own 30% → 15% drop when moving from true to learned catalogues shows it.

Without the prior you face 576 km², about 190 times more area. The density of map craters ≥20 m will be in the tens of thousands. [I] Pair hashing with two bearings and noisy size ranges will produce many consistent false hypotheses. You would need triples and full-consensus verification, and even then lost-in-space with 2-4 noisy detections is underdetermined.

### 3.4 Validation that does not predict test
Your numbers:
- Leaky val about 9741 vs test 9997.8.
- Honest val about 9800 equivalent.
- Polar validation: 0.37% within 100 m (in `polar_results/validation_metrics.json`).

[I] Even honest validation is optimistic by about 200 points because the test region differs in relief and contrast. The train map is also only 8 km wide, so any train-split "band" is spatially close to its training data.

### 3.5 Test-domain shift is structural, not cosmetic
Map lighting is identical in both regions: azimuth 90°, elevation 20° [V]. The shift is in terrain statistics and contrast. Shape-from-shading trained on train relief will mis-scale heights on the smoother, larger test relief. That directly corrupts ray-cast skylines.

## 4. What the literature says works

Fine-grained metric cross-view localisation (the most relevant family):
- **Shi & Li**, "Beyond Cross-view Image Retrieval: Highly Accurate Vehicle Localization Using Satellite Image", CVPR 2022. Projects overhead features to the ground view and refines pose with differentiable Levenberg-Marquardt. arXiv 2204.04752 [V via your notes].
- **Xia, Booij, Kooij**, "Convolutional Cross-View Pose Estimation" (CCVPE), IEEE TPAMI 46(5), 2024. A dense, multi-modal heatmap over the aerial tile. arXiv 2303.05915 [V via notes].
- **Sarlin et al.**, "OrienterNet", CVPR 2023. Lifts the image to a neural BEV and matches it exhaustively over position and rotation by correlation against a map feature raster. arXiv 2304.02009 [V via notes].
- **Lentsch et al.**, "SliceMatch", CVPR 2023 [K].
- **Wang et al.**, "HC-Net: fine-grained cross-view geo-localization using a correlation-aware homography estimator", NeurIPS 2023 [K].
- Shi et al., "Boosting 3-DoF ground-to-satellite camera localization accuracy via geometry-guided cross-view transformer", ICCV 2023 [K].

What these share:
- Translation-equivariant features.
- Explicit ground-to-BEV geometry.
- Dense correlation instead of a single global embedding.
- They report metre-level median errors inside a known tile. Their weakness is tile-level coarse search, which in your case is exhaustive correlation over the whole map.

Global retrieval (TransGeo, Zhu et al. CVPR 2022 [K]; Sample4Geo, Deuser et al. ICCV 2023 [K]; VIGOR, Zhu et al. CVPR 2021 [K]):
- The organisers' own paper shows it failing off-centre and under lighting change [V].
- Your polar model and Watchpoint76 confirm it.

Planetary:
- **Censible**: Nash et al., "Censible: A Robust and Practical Global Localization Framework for Planetary Surface Missions", ICRA 2024, https://www-robotics.jpl.nasa.gov/media/documents/2024_Global_Localization_ICRA.pdf [V via notes; Censible cited on the challenge page, V].
  - Pipeline: panorama to orthographic BEV, then census/SSD template matching against the ortho map. Sub-metre on Mars.
  - It uses stereo for the BEV. Here you substitute the flat-ground or estimated-height inverse projection from a known 2.5 m camera height with zero pitch and roll [V].
  - **The organisers explicitly name this as the inspiration. It is the most obvious template, and it fits the bimodal leaderboard signature.**
- Skyline-to-DEM: Stein & Medioni, IEEE T-RA 1995; Cozman, Krotkov, Guestrin, Autonomous Robots 2000 [A in notes].
  - ESA's ALPER review (Germa et al., ASTRA 2023 [A]) concludes skyline matching alone has not reached sufficient accuracy.
  - Here there is no DEM, so it would depend on your shape-from-shading heights.
- Craters from the ground:
  - Matthies et al., IEEE Aerospace 2022, arXiv 2203.10073.
  - Cauligi et al., ShadowNav, IEEE Aerospace 2023, arXiv 2301.04630.
  - Atha et al., ShadowNav, IEEE T-FR 2024, arXiv 2405.01673 [V abstract].
  - All of these use **stereo or lidar for range and a particle filter with an odometry prior**. None does monocular lost-in-space crater localisation from a single panorama.
  - Vander Hook et al., IEEE Aerospace 2022, bearing-only landmarks, reaches about 10 m only in favourable terrain.
  - Your approach is novel, which here mostly means unproven.

**Simpler, higher-expected-value approach.** [I] Build a Censible/OrienterNet hybrid:
1. Inverse-project the lower part of each panorama (below the horizon, up to about 100-300 m range) to a north-up BEV raster at 5 m/px or finer. Use known height, zero pitch and roll, and the known north column.
2. Train a shared or two-branch U-Net to produce translation-equivariant, illumination-invariant feature maps from:
   - the BEV patch, conditioned on the estimated sun azimuth from the panorama;
   - the map.
3. Train with an InfoNCE-over-positions loss on a dense correlation volume (OrienterNet loss), using the train panoramas' known poses.
4. At test time, FFT-correlate each BEV feature template against the whole test map. [I] Feasible: 23 M map pixels; on one H200, roughly seconds per panorama, or hours for 10k.
5. Take the top-k peaks and refine sub-pixel with your existing render-and-compare head.

Why this should work better:
- It solves coarse and fine in one step. A correct peak is near-exact by construction, which matches the leaders' bimodality.
- It uses the strongest signal in a PANGU-rendered world: near-field shading, shadows, rocks and craters seen in both views, not 2-px crater slivers.
- Your crater detector becomes optional: a re-ranking feature or tie-breaker, not the pipeline.

## 5. Rule and ethics risks

1. **LROC NAC DTMs as "generic" training terrain is the highest rules risk in the plan.**
   - The organisers say the competition terrain is derived from LROC NAC DEMs [V] and explicitly discourage identifying the foundational DEM [V].
   - [I] The public NAC DTM catalogue has a few hundred sites. Training on all of them almost certainly includes the source site, perturbed or not.
   - A network trained on it could partly memorise the source terrain, regardless of your intent. If a strong result later looks like source matching, "we never tried to identify it" is hard to prove.
   - Fixes, in order of safety:
     - (a) Ask in Discussion before using it, describe exactly what you will do, and keep the organiser reply.
     - (b) Use only synthetic fBm plus crater-population terrain, or non-lunar DEMs such as Mars HiRISE DTMs.
     - (c) If allowed, exclude near-polar NAC DTMs and log the exclusion list.
   - Also: never run any search that compares the competition map or panoramas to real lunar products.
2. **SLDEM2015 / LOLA** are lower risk at 59-118 m/px, but the same logic applies to WAC-scale horizons [V: WAC embedded].
3. **AI disclosure.** Post the required disclosure now if you have not [V rule]. Agents must not submit or post [V].
4. **Transductive use of test panoramas.** Self-training on unlabelled test images or multi-view joint optimisation is explicitly allowed in spirit [V #124]. It is still worth stating in your write-up.
5. **Dataset artefacts.** Exploiting seamlines, texture repetition or white-pixel artefacts [V] would be legal under the written rules but against the spirit of the competition. Avoid building on them, and note it if a method accidentally keys on them.

## 6. Methodological issues

- **Synthetic-on-synthetic optimism.** "30% within 5 m with the true catalogue" and "78/90 detector P/R" are measured on your own renderer's distribution, where detector and renderer share assumptions. They are upper bounds, not estimates.
- **Tiny samples.**
  - 24 panoramas for the zero-shot physics test gives a 95% CI of about ±20 points.
  - 20-30 synthetic test panoramas cannot resolve a 15% vs 30% difference (binomial SE ≈ 7-9 points).
  - Use 500+ for any decision. Panorama evaluation is cheap compared with your time.
- **Leaky validation already cost you once.** The rule going forward: nothing derived from validation panoramas, including their skylines, may touch any model whose output is evaluated on them.
- **The leaderboard is your best test-domain validator.**
  - [I] With 5,000 public panoramas, the score's standard error is about ±1.4 x √(p(1-p)·5000) ≈ ±70 points at p ≈ 0.5, and much smaller near 0 or 1.
  - Each daily submission is a high-quality, low-noise test-domain measurement. Plan the sequence as experiments, not hopes.
- **Unsupervised test-domain proxies.** Peak sharpness or ratio, agreement between top-k correlation peaks and render-and-compare residual, and consistency between nearby panoramas. Calibrate these on train-split validation so you can predict test score before spending a submission.
- **Spatial split.** The train region is only 8 km wide. Hold out a contiguous block of at least 2-3 km and treat its score as optimistic.

## 7. Prioritised recommendations

Constraints: about 1 submission per day and one H200. Impact is in final-score points [I, rough].

| # | Action | Expected impact | Effort |
|---|---|---|---|
| 0 | Post the AI-agent disclosure (#121). Ask in Discussion whether public LROC NAC DTMs may be used as generic training terrain. Freeze NAC-based work until answered. | Protects eligibility | 30 min |
| 1 | **Build the dense BEV-to-map correlation localiser** (Censible/OrienterNet-style, known yaw and height). Exhaustive FFT search over the whole test map; top-k peaks, then your render-and-compare sub-pixel refinement. Train on train poses with heavy photometric and sun-angle augmentation and map contrast or histogram normalisation. | -2,000 to -5,000 if it reaches the leaders' regime. This is the only item that can. | 4-7 days |
| 2 | Estimate sun azimuth and elevation per panorama (shadow direction, shading gradient; trivial to supervise with your renderer or from the PANGU train set if you can infer it) and condition the BEV features on it. | Large: lighting is the organisers' identified failure mode | 1-2 days |
| 3 | Test-domain adaptation: test-map-only self-supervision (feature consistency under augmentation), then **pseudo-label high-confidence test panoramas** and fine-tune; iterate. | Hundreds to thousands of points; addresses the relief and contrast shift | 2-3 days after #1 |
| 4 | Confidence-gated fusion: keep the horizon/skyline likelihood as a coarse prior multiplied into the correlation heatmap. Do not use it as a hard gate. | Tens to hundreds | 1 day |
| 5 | Multi-view consistency among nearby test panoramas (allowed per #124): mutual agreement of top-k hypotheses for panoramas whose skylines or near-fields overlap. [I] Test spacing is about 120 m nearest-neighbour, so this is weaker than in train (83 m measured). | Tens to hundreds | 2-3 days |
| 6 | Crater pipeline, **demoted to a refinement and re-ranking feature.** Train the panorama detector on real PANGU train panoramas with labels projected from the map catalogue and known poses. Only use it where #1 already gives a sharp peak. | Tens of points (moving 15 m answers to under 5 m) | 3-5 days. Do last. |
| 7 | Stop investing in shape-from-shading DEM quality and global-descriptor retrieval. | Frees time | — |

A suggested use of the next submissions:
1. The current best plus a trivial check (sanity of coordinate convention on a known-good subset, already done).
2. The first dense-correlation model, coarse peak only.
3. The same with render-and-compare refinement.
4. The same with sun conditioning.

Each answers one question with about ±50-point resolution.

---

## Sources

Read in this review:
- Kelvins Lunar X-view: home, challenge, data, scoring, rules, submission rules, leaderboard, discussion #117, #121-125. https://kelvins.esa.int/lunar-x-view/
- Nguyen, Märtens, Fanti et al., "Lunar X-view dataset" v1.0, Zenodo, 2026, doi:10.5281/zenodo.23657140. https://zenodo.org/records/23657140
- Nguyen, Märtens, Chin, "Learning Cross-view Correspondences for Geo-localization on Planetary Surfaces", SPAICE 2026, arXiv 2606.29821. https://arxiv.org/abs/2606.29821
- Atha et al., "ShadowNav: Autonomous Global Localization for Lunar Navigation in Darkness", IEEE T-FR 2024, arXiv 2405.01673 (abstract). https://arxiv.org/abs/2405.01673

From your fact-check notes (`research_notes/Crater navigation fact check/notes.md`), verified there:
- Nash et al., Censible, ICRA 2024.
- Sarlin et al., OrienterNet, CVPR 2023 (arXiv 2304.02009).
- Xia et al., CCVPE, TPAMI 2024 (arXiv 2303.05915).
- Shi & Li, CVPR 2022 (arXiv 2204.04752).
- Matthies et al., IEEE Aerospace 2022 (arXiv 2203.10073).
- Cauligi et al., ShadowNav, IEEE Aerospace 2023 (arXiv 2301.04630).
- Vander Hook et al., IEEE Aerospace 2022.
- Silburt et al., DeepMoon, Icarus 2019.
- Christian et al., J. Astronaut. Sci. 2021.
- Stein & Medioni, IEEE T-RA 1995.
- Cozman, Krotkov, Guestrin, Autonomous Robots 2000.

From prior knowledge, not re-read [K]:
- Zhu, Shah, Chen, TransGeo, CVPR 2022.
- Deuser, Habel, Oswald, Sample4Geo, ICCV 2023.
- Zhu, Yang, Chen, VIGOR, CVPR 2021.
- Lentsch et al., SliceMatch, CVPR 2023.
- Wang et al., HC-Net, NeurIPS 2023.
- Shi et al., ICCV 2023.
