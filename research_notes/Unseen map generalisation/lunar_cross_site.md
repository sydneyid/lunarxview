# Lunar/planetary ground-to-orbit localisation: cross-site transfer, sim-to-real, illumination robustness

Scope note: research done 2026-11-29 with about 22 search/fetch calls. Claims marked **[UNVERIFIED]** come from search-engine snippets or summaries of pages I could not open in full, not from the primary text.

## Q1. Lunar/planetary ground-to-orbit methods (WARG, LunarLoc, ShadowNav, Censible, Matthies 2022, horizon/skyline, LuSNAR-related): inputs, generalisation to unseen regions, accuracy

### Takeaway
Two methods report sub-metre results on real data. Censible (JPL) is a training-free census-transform template matcher with no outliers on 264 real Mars panoramas. WARG is a learned graph-alignment model on a frozen DINOv3 backbone. In WARG's zero-shot test on a new synthetic region, error rose about 10x (0.32 m to 3.63 m), but it still beat the baselines (~33 m). Crater methods (Matthies, ShadowNav) and skyline methods are map-agnostic by construction but coarser: about 2-10 m for craters, about 50-100 m for skylines.

### Cited Findings
**WARG (arXiv 2606.10602, "Globally Localizing Lunar Rover in Pixels via Graph Alignment", Mao Chen et al.)**
- Inputs: one rover RGB image plus a depth map (stereo or LiDAR), known rover rotation and intrinsics, an initial translation guess, and a satellite image. No DEM. WARG-P is a panoramic variant that fuses several views from one location. — [arXiv HTML](https://arxiv.org/html/2606.10602)
- Architecture: a frozen DINOv3 backbone, then a DPT head with weights shared across rover and satellite views. It picks salient rover nodes, reprojects them into the satellite map for each candidate translation, and scores each candidate by saliency-weighted, multi-scale feature similarity. About 1.56M trainable parameters; 5.49 Hz on an RTX A6000 at 1024 px. — [arXiv HTML](https://arxiv.org/html/2606.10602)
- Accuracy in a 100 m x 100 m search region:
  - LuSNAR: 0.32 m, against 20.89 m for OrienterNet.
  - "South" (3,000 synthetic images under south-pole illumination, **zero-shot**): 3.63 m, against about 33.09 m for previous methods and about 38.26 m for random.
  - Real YuTu-2 after fine-tuning on 176 real images: 2.93 m (WARG) and 1.68 m (WARG-P, about one pixel at 1.40 m/px), against 12.89 m for OrienterNet.
  - Source: [arXiv HTML](https://arxiv.org/html/2606.10602)
- Illumination robustness: in a sensitivity test, rover-satellite cosine similarity of the frozen DINOv3 features stayed above about 0.8 under darkness and overexposure, and above about 0.7 when the satellite image was cut to 256 px. — [arXiv HTML](https://arxiv.org/html/2606.10602)
- Limitations the authors state: accuracy fails when the views share no informative terrain; tests cover only a 100 m search area and a small real set; sim-to-real still needed real fine-tuning. — [arXiv HTML](https://arxiv.org/html/2606.10602)
- Baselines compared: OrienterNet, CCVPE and FG2, all on the same frozen DINOv3 backbone. The text gives numbers only for OrienterNet. — [arXiv HTML](https://arxiv.org/html/2606.10602)

**Censible (Nash, Dwight, Saldyt, Wang, Myint, Ansar, Verma, JPL, ICRA 2024)**
- Inputs: a 360° Navcam stereo panorama (usually 5 pairs), absolute heading from sun-finding, a HiRISE orbital map (0.25 m/px, red/NIR channel) and a HiRISE stereo DEM (1 m). The pipeline is radiometric correction (flat-field and exposure), then SGM stereo, then orthoprojection of points 3-40 m from the rover onto a 25 cm grid, then template matching inside the odometry uncertainty window. — [JPL PDF](https://www-robotics.jpl.nasa.gov/media/documents/2024_Global_Localization_ICRA.pdf)
- Similarity measure: a **modified census transform** (3x3, 8 comparisons). A third "no data" state is ignored by the Hamming distance, so occlusions and stereo holes cost nothing. An optional mean-subtracted elevation SSD term is added with a small weight, followed by quadratic subpixel refinement. The minimum principal curvature of the score surface serves as a confidence measure. — [JPL PDF](https://www-robotics.jpl.nasa.gov/media/documents/2024_Global_Localization_ICRA.pdf)
- Results on 264 real Perseverance panoramas over 2.5 years of the mission (every season, many terrains and shadow conditions; rover and orbital sun angles differ, as the paper's Fig. 5 shows):

  | Method | Mean error | 99th percentile | Errors over 5 m |
  |---|---|---|---|
  | Modified census | 0.36 m | 0.93 m | 0/264 |
  | Masked NCC | 24.97 m | 45.90 m | 225/264 |
  | Masked mutual information | 24.33 m | 46.98 m | 216/264 |

  Source: [JPL PDF](https://www-robotics.jpl.nasa.gov/media/documents/2024_Global_Localization_ICRA.pdf)
- Ablation: removing census scoring gives 14.17 m mean error and 185/264 outliers. Removing the DEM term changes nothing (0.36 m). Census is "the key contributor". — [JPL PDF](https://www-robotics.jpl.nasa.gov/media/documents/2024_Global_Localization_ICRA.pdf)
- Sensitivity:

  | Setting | Mean error | Errors over 5 m |
  |---|---|---|
  | 1 stereo pair (instead of 5) | 0.88 m | 6/264 |
  | 10 m maximum stereo range | 0.69 m | 3/264 |
  | 1 m/px map | 0.71 m | 0/264 |
  | 150 m search radius | 0.92 m | 1/264 |

  Coverage of the orthomosaic is the main performance factor. Source: [JPL PDF](https://www-robotics.jpl.nasa.gov/media/documents/2024_Global_Localization_ICRA.pdf)
- It ran onboard Perseverance on sol 914 in shadow mode (744 KB binary, 250 KB map covering 200 m x 200 m), taking 81 s for 5 pairs on a Snapdragon 801. — [JPL PDF](https://www-robotics.jpl.nasa.gov/media/documents/2024_Global_Localization_ICRA.pdf)
- The paper's survey of other approaches:
  - NCC, SSD and mutual-information matching "generally have a significant outlier rate".
  - Horizon methods reach about 100 m accuracy, "at best 10m".
  - Deep CNN methods need lots of (often simulated) training data and are too large for flight.
  - Source: [JPL PDF](https://www-robotics.jpl.nasa.gov/media/documents/2024_Global_Localization_ICRA.pdf)

**LunarLoc (arXiv 2506.16940, MIT)**
- Uses zero-shot instance segmentation of boulders from onboard stereo to build a graph, then aligns it with a reference map **from a previous rover session** using graph-theoretic data association. This is not ground-to-orbit matching. It reports sub-cm accuracy in simulation (a digital twin of the IPEx rover). — [arXiv](https://arxiv.org/html/2506.16940v1)

**ShadowNav (JPL; arXiv 2301.04630 for IEEE Aerospace 2023, and arXiv 2405.01673)**
- Detects crater rims from stereo disparity and range discontinuities under an onboard LED floodlight, matches them to craters from an orbital map (LROC DEMs, about 2-5 m), and uses a particle filter with a "Q-Score". — [arXiv 2405.01673v3](https://arxiv.org/html/2405.01673v3)
- Simulation: 2.84 m mean (5.59 m max) on a 1 km trajectory with three landmarks. Cinder Lakes field data: most runs averaged under 5 m (for example 1.89 m), but a looped run diverged to 12.97 m mean (57 m max), and odometry error of 3% caused divergence. — [arXiv 2405.01673v3](https://arxiv.org/html/2405.01673v3)
- The paper tests only headlight illumination, not sunlit scenes. It notes sim-to-real gaps in lighting, exposure and texture, and says crater spacing (about 10-100 m) limits where the method can work. — [arXiv 2405.01673v3](https://arxiv.org/html/2405.01673v3)
- The 2023 version reports promise for keeping error under 10 m. — [arXiv 2301.04630](https://arxiv.org/abs/2301.04630v1)

**Matthies et al. 2022, "Lunar Rover Localization Using Craters as Landmarks" (IEEE Aerospace 2022)**
- Maps craters from orbit and recognises them with rover cameras or lidar. Reports initial crater-detection results from lidar or stereo point clouds and from shading in monocular images, rather than full localisation accuracy. **[UNVERIFIED: from search summary]** — [arXiv 2203.10073](https://arxiv.org/abs/2203.10073v1)
- Target: about 10 m position knowledge. **[UNVERIFIED snippet]** — [NTRS](https://ntrs.nasa.gov/citations/20230007028)
- The follow-on LunarNav (Daftry et al. 2023) targets under 5 m position error in sunlit areas. **[UNVERIFIED snippet]** — [JPL poster](https://www.jpl.nasa.gov/site/research/media/posters/2022/R21009p.pdf)

**Horizon/skyline-to-DEM**
- "Mars rovers localization by matching local horizon to surface digital elevation models" (IEEE MetroAeroSpace 2017; attributed to Chiodini et al.). It compares the panorama skyline with skylines simulated on a grid over a HiRISE DEM, tested on MER Pancam. Reported error is up to about 50 m. **[UNVERIFIED: from search summary]** — [AMiner](https://www.aminer.cn/pub/5c75707ef56def97986f7f24/mars-rovers-localization-by-matching-local-horizon-to-surface-digital-elevation-models); [Chiodini slides](https://cisas.unipd.it/en/sites/cisas.unipd.it/files/rp_29_Chiodini_Sebastiano_f.pdf)
- NASA Ames horizon work: Bouyssounouse et al. (ICIP 2016) match the navcam horizon against a horizon rendered from an orbital DEM, mainly to estimate orientation. Nefian et al. (ISAIRAS 2014) combine visual odometry, 3D terrain matching and horizon matching, and report about a 60% error reduction over wheel odometry. **[UNVERIFIED snippet]** — [NTRS 20160011500](https://ntrs.nasa.gov/api/citations/20160011500/downloads/20160011500.pdf); [UNR isairas14](https://www.cse.unr.edu/~bebis/isairas14.pdf)

**LuSNAR and lunar cross-view datasets**
- LuSNAR (Liu et al., arXiv 2407.06512) has nine simulated Unreal Engine 4 lunar scenes with stereo, semantics, depth, point clouds and poses. It was built for segmentation and SLAM, not cross-view matching. WARG built its satellite-pairing protocol on top of it. — [arXiv](https://arxiv.org/html/2407.06512v3); [WARG](https://arxiv.org/html/2606.10602)
- Other lunar cross-view datasets: Lunar-CV (Chen et al. 2024, metric cross-view localisation) and LCVL (Zhao et al. 2024, TGRS; a single rover image registered to an orbital image). The Springer page was blocked behind a login, so I have no numbers. — [Springer](https://link.springer.com/article/10.1007/s44267-024-00045-y); [BUAA](https://research.buaa.edu.cn/en/publications/lunar-rover-cross-view-localization-through-integration-of-rover-/)

**Holden, Dayoub, Candela, Harvey, Chin (Univ. Adelaide), arXiv 2601.09107, Jan 2026**
- Uses a dual-encoder TransGeo-style ViT with triplet loss. Training data is PANGU synthetic: 10 procedural scenes x 500 pairs, sun azimuth 0-360°, elevation 40-60°. Real test data is an analogue sandpit. — [arXiv HTML](https://arxiv.org/html/2601.09107v1)
- Sim-to-real results (top-20% retrieval on real images):

  | Training data | Top-20% on real |
  |---|---|
  | Synthetic RGB | 46.9% (top-1: 1.2%) |
  | Synthetic rock masks (LLMDet + SAM 2), tested on real masks | 80.2% |
  | Synthetic, then fine-tuned on real RGB | 99.4% |

  Synthetic-only RGB reaches 100% on synthetic validation but generalises poorly. In particle filtering the synthetic-only RGB model "diverges completely". Source: [arXiv HTML](https://arxiv.org/html/2601.09107v1)

### Inferences
- Of the methods reviewed here, only Censible has a large real, multi-site, multi-illumination evaluation without per-site training, and it is training-free. Its success is mainly due to the illumination-invariant census measure plus metric orthoprojection, not learning.
- The WARG zero-shot "South" result (about 10x worse than in-domain) is the closest published analogue to the X-view train-map/test-map gap. It suggests that even frozen foundation features plus geometric reprojection lose a lot of accuracy on a new region and new illumination.
- Abstracting the input to an illumination-invariant representation (rock masks, crater rims, census bits, skylines) is a recurring and effective tool against domain shift.

### Gaps
- I could not find a "2024 IEEE horizon line matching" lunar paper specifically. The 2017 MetroAeroSpace paper's author list and exact numbers are unverified.
- I have no Lunar-CV or LCVL numbers, and no cross-region results for them (paywalled).
- I did not open the Matthies 2022 full text, so its localisation accuracy figures are unverified.

## Q2. Geometry- or physics-based removal of illumination differences (render the map/DEM under the panorama's sun, relighting, shape-from-shading, hillshade normalisation)

### Takeaway
In the planetary literature the standard physics approach is to render a DEM under the expected sun with a lunar BRDF (Hapke) to make an appearance map that matches the lighting. This is used in landing TRN, and rover-scale ray tracing of shadows has been demonstrated. Censible's view is that non-parametric (census) matching after radiometric correction is enough, without relighting. X-view gives no DEM and discourages reconstructing it, so any relighting has to come from shape-from-shading of the 5 m/px map lit from 90°/20°.

### Cited Findings
- JPL TRN practice: orbital images rarely match landing-time lighting, so a TRN map is produced by rendering an appearance map from an existing DEM at the expected sun angle. A "shading without shape" method is described as simpler, faster and more accurate than shape-from-shading or stereo photogrammetry. **[UNVERIFIED: search summary of the Georgia Tech SIW22 paper]** — [SIW22-26](https://seal.ae.gatech.edu/sites/default/files/2022-10/SIW22-26.pdf)
- CMU FSR 2019, "Ray Tracing and Use of Shadows as Features for Determining Location in Lunar Polar Terrain": ray-traces orbital terrain to predict shadows and registers rover stereo imagery against it, using both near-field and far-field geometry. **[UNVERIFIED: only the search snippet; the PDF redirected and was not fetched]** — [CMU RI](https://www.ri.cmu.edu/app/uploads/2020/05/FSR2019__Ray_Tracing_and_Use_of_Shadows_as_Features_for_Determining_Location_in_Lunar_Polar_Terrain__Camera_Ready.pdf)
- Lunar-G2R (2026 preprint): predicts spatially varying BRDF parameters from a lunar DEM and reports 38% lower photometric rendering error than a Hapke baseline. **[UNVERIFIED snippet]** — [arXiv 2601.10449](https://arxiv.org/pdf/2601.10449)
- The X-view renders themselves use Hapke BRDF plus a small Lambertian term, with the opposition effect. Map lighting is fixed (sun azimuth 90°, elevation 20°); panorama sun azimuth and elevation vary and are not provided. — [Kelvins challenge](https://kelvins.esa.int/lunar-x-view/challenge/); [Kelvins data](https://kelvins.esa.int/lunar-x-view/data/)
- X-view rules: no DEM is provided ("from pixels only"), and "competitors are discouraged from reconstructing the foundational DEM". — [Kelvins challenge](https://kelvins.esa.int/lunar-x-view/challenge/)
- Censible models image formation (flat field, exposure, companding), matches the red channel to HiRISE red/NIR, and leans on census invariance to monotonic intensity changes rather than relighting. Removing radiometric correction alone barely changes the error (0.36 m to 0.38 m). — [JPL PDF](https://www-robotics.jpl.nasa.gov/media/documents/2024_Global_Localization_ICRA.pdf)
- ShadowNav simulation uses a Hapke model ("old highland" parameters) that captures shadow hiding but omits coherent backscatter. — [arXiv 2405.01673v3](https://arxiv.org/html/2405.01673v3)
- WARG offers no explicit physics; it relies on the lighting robustness of frozen DINOv3 features (cosine similarity above about 0.8 under dark or overexposed conditions). — [arXiv HTML](https://arxiv.org/html/2606.10602)

### Inferences
- Because panorama sun direction is unknown in X-view, a physics pipeline has two options. It could estimate sun azimuth and elevation from the panorama (shadow directions, brightness asymmetry versus azimuth; panoramas are north-aligned). Or it could marginalise over a few sun hypotheses: relight a SfS-derived pseudo-DEM of the map, and match against each hypothesis.
- Projecting the panorama into a BEV-like representation of geometric cues that do not depend on lighting (crater rims, rock positions, horizon and occlusion edges) avoids relighting altogether.
- "Discouraged" DEM reconstruction is a wording choice, not a stated ban. Using SfS to derive gradients or normalise shading could still fall in a grey zone that should be checked on the Kelvins discussion board. (This is my inference, not a rule interpretation.)

### Gaps
- I found no paper that relights an orbital map to a ground panorama's unknown sun direction for rover-scale localisation with reported accuracy.
- I found no published hillshade-normalisation results for lunar ground-to-orbit matching.

## Q3. Public information about ESA Lunar X-view, and related competitions/benchmarks

### Takeaway
X-view is run on Kelvins by ESA's Advanced Concepts Team with Institute of Science Tokyo, University of Adelaide and Politecnico di Milano, from 1 Nov 2026 to 31 Mar 2027. Data is PANGU synthetic: 10,808 labelled train panoramas and 10,000 test panoramas in a separate region, scored with a gated exponential penalty (0 within 5 m, 1 beyond 100 m). The rules say nothing about external data, pretrained models or transductive use of test panoramas. I found no organiser baseline paper or leaderboard write-up.

### Cited Findings
- Organisers: ESA ACT, with Institute of Science Tokyo, University of Adelaide and Politecnico di Milano. Stefano Silvestrini (PoliMi) helped design it. Announced 22 Oct 2026; Dario Izzo is quoted. The announcement cites JPL's Perseverance panorama-to-orbital system as motivation. — [ESA news](https://www.esa.int/Enabling_Support/Space_Engineering_Technology/Help_a_lost_lunar_rover_find_its_way_in_new_ESA_competition)
- Data generation:
  - PANGU (University of Dundee) with Hapke BRDF and opposition effect.
  - Small rocks and ridges are distributed in correlation with crater positions.
  - High-resolution texture comes from public Yutu rover footage, with added noise.
  - Base terrain is 5 m/px DEMs of real lunar regions, "heavily modified".
  - Sources: [Kelvins challenge](https://kelvins.esa.int/lunar-x-view/challenge/)
- Search area is about 750 km² on a 5 m/px nadir map. There are "two pseudo-regions": a labelled reference region and a second region with "only a few examples". — [Kelvins challenge](https://kelvins.esa.int/lunar-x-view/challenge/)
- Panoramas:
  - 6965 x 706, 8-bit grayscale, stitched from 16 images into a cylindrical projection.
  - Camera 2.5 m high, zero pitch and roll; the centre column faces north.
  - Sun azimuth and elevation vary; local time is not given.
  - Maps are lit from azimuth 90°, elevation 20°.
  - The dataset is 56.6 GB on Zenodo. The starter kit is at gitlab.com/EuropeanSpaceAgency/lunar-x-view-starter-kit.
  - Sources: [Kelvins data](https://kelvins.esa.int/lunar-x-view/data/); [Zenodo](https://zenodo.org/records/23657140)
- The dataset page notes that results on this dataset alone do not establish generalisation to other terrain or to real rover imagery. **[UNVERIFIED: search summary wording]** — [Zenodo](https://zenodo.org/records/23657140)
- Scoring:
  - Per-panorama penalty p = 0 if d ≤ 5 m; p = (1−e^(−β(d−5)))/(1−e^(−95β)) for 5 < d < 100 m, with β = ln(100)/160; p = 1 if d ≥ 100 m.
  - Public leaderboard: 2·Σp over a 50% public subset. Final: Σp over the full test set. Lowest score wins.
  - Leaderboards also show the count within 100 m.
  - Source: [Kelvins scoring](https://kelvins.esa.int/lunar-x-view/scoring/)
- Rules:
  - One submission per 24 h (previously two). Unlimited team size; no merging teams; no private code sharing.
  - Top teams may be invited to co-publish with ESA.
  - AI agents must be disclosed (model and harness names and versions) on the Discussion board, and may not submit.
  - Sources: [Kelvins rules](https://kelvins.esa.int/lunar-x-view/rules/)
- Related benchmark from a partner institution: the Adelaide group (Chin et al.) already uses PANGU to generate ground and aerial pairs with varied sun for cross-view localisation. — [arXiv 2601.09107](https://arxiv.org/html/2601.09107v1)
- Related Kelvins challenges: the Pose Estimation challenges, ELOPE and the Collision Avoidance Challenge. — [ESA news](https://www.esa.int/Enabling_Support/Space_Engineering_Technology/Help_a_lost_lunar_rover_find_its_way_in_new_ESA_competition)

### Inferences
- The test map is a different region and likely has different modified-DEM statistics. Only the panorama lighting varies; the map lighting is fixed, so map-side features are lit consistently across train and test regions.
- The "few examples" in the second region (if labelled and released) are a natural few-shot calibration set for the test map. The starter kit or data files should be checked for them.
- Tat-Jun Chin's Adelaide group is a likely contributor of organiser know-how (PANGU cross-view pipeline). **[UNVERIFIED: his involvement in X-view is not stated in the sources I read.]**
- With a 5 m zero-penalty radius on a 5 m/px map, a one-pixel-accurate peak is enough. The score is dominated by gross outliers (≥100 m gives a full penalty), so robust candidate verification matters more than sub-pixel refinement.

### Gaps
- I found no public leaderboard approaches, discussion-board write-ups, organiser papers or talks (the competition is about 1 month old as of this writing).
- The Rules page says nothing about external data, pretrained weights, or self-training on test panoramas.
- I found no PANGU documentation describing X-view-specific render settings.

## Q4. Classical, training-free, map-agnostic baselines (BEV template/census matching, skyline matching) and reported accuracy

### Takeaway
The strongest documented training-free baseline is Censible's pipeline: orthoproject ground observations into a metric BEV, apply a census transform with occlusion-aware Hamming distance, and template-match within a search window. It gets 0.36 m mean error and 0/264 outliers on real Mars data. It beats masked NCC and mutual information by more than 60x in mean error. Skyline/horizon matching is training-free and map-agnostic but reaches only about 10-100 m.

### Cited Findings
- Censible: 0.36 m mean error and 0/264 errors over 5 m, against 24.97 m mean and 225/264 outliers for masked NCC. Census "consistently produces the least ambiguous correlation peaks". It remains robust up to a 100 m search radius (0.36 m) and degrades a little at 150 m (0.92 m, 1 outlier). — [JPL PDF](https://www-robotics.jpl.nasa.gov/media/documents/2024_Global_Localization_ICRA.pdf)
- Censible's BEV construction depends on stereo depth. With stereo range cut to 10 m, error rose to 0.69 m with 3 outliers. With 1 stereo pair instead of 5, error rose to 0.88 m with 6 outliers. — [JPL PDF](https://www-robotics.jpl.nasa.gov/media/documents/2024_Global_Localization_ICRA.pdf)
- Horizon methods in general: about 100 m accuracy, at best 10 m; better for orientation than position. — [JPL PDF](https://www-robotics.jpl.nasa.gov/media/documents/2024_Global_Localization_ICRA.pdf)
- Skyline-to-HiRISE-DEM grid search on MER data: up to about 50 m error. **[UNVERIFIED]** — [AMiner](https://www.aminer.cn/pub/5c75707ef56def97986f7f24/mars-rovers-localization-by-matching-local-horizon-to-surface-digital-elevation-models)
- JPL "Topographical Landmarks for Ground Level TRN on Mars" notes skyline matching alone was judged not accurate enough for some purposes. **[UNVERIFIED snippet]** — [JPL PDF](https://www-robotics.jpl.nasa.gov/media/documents/Topographical_Landmarks_for_Ground-Level_Terrain_Relative_Navigation_on_Mars.pdf)
- ESA ASTRA 2023, "ALPER: Vision based Absolute Localisation for Planetary Exploration Rovers" (Germa et al.) is a European classical absolute-localisation effort. I did not open it, so its contents are unread. — [ESA ASTRA PDF](https://robotics.estec.esa.int/ASTRA/Astra2023/2023%20PAPERS/16_Germa_ALPER%20Vision%20based%20Absolute%20Localisation%20for%20Planetary%20Exploration%20Rovers.pdf)

### Inferences
- X-view panoramas are monocular, so a Censible-style BEV needs a ground-plane or flat-terrain inverse perspective projection, or a monocular depth estimate. At 2.5 m camera height, flat-ground IPM is metrically meaningful only within a few tens of metres, which is only a few map pixels at 5 m/px. Matching therefore has to rely on large structures (crater rims, ridges, shadowed slopes) in the far field. Censible's 10 m-range ablation shows accuracy falls when the BEV footprint shrinks.
- A census or rank transform of both the projected BEV and the map is cheap, needs no training, and transfers to any map by construction. It is a natural map-agnostic fallback or verifier to fuse with a learned model's top-k candidates. It is not validated for monocular lunar panoramas at 5 m/px; that is my inference.
- Sun-direction differences flip which slopes are bright or dark, not just intensity monotonically, so census invariance alone will not cancel a 90° versus arbitrary-azimuth lighting change. Geometric cues (edges, horizon, crater outlines) or hypothesised relighting would still be needed.

### Gaps
- I found no published accuracy for training-free matching of monocular panoramas to coarse (around 5 m/px) lunar orbital imagery.
- I did not open the ALPER (ESA ASTRA 2023) paper, so its accuracy figures are unknown.
