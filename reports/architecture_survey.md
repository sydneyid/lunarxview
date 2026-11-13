# Lunar X-view: architecture survey and recommendations

Date: 2026-11-13. Scope: literature and technique survey to close the region, lighting and search-ambiguity gap of the dense BEV-to-map correlation localiser (`bev.py`). No code was changed.

Verification tags:
- **[V]** I opened the source this session (arXiv abstract page, CVF/ECVA page, or the Kelvins/Zenodo page). For [V] papers, I verified the title, authors, venue/year and arXiv id. Quantitative claims are only as good as the abstract or summary I read.
- **[K]** From prior knowledge. I did not re-verify it this session.
- **[I]** My own inference or arithmetic.
- **[D]** Measured this session on the local `example_train_images/` data (train `labels.csv`, all 10,808 rows; 24 sample panoramas).

---

## 0. New facts found during this survey (read these first)

These come from the competition pages and from the local data. Several are cheap wins, or change which architecture makes sense.

1. **The sun disc is visible in most panoramas, so sun azimuth and elevation can be measured per image. [D]**
   - In 22 of 24 sample train panoramas, the sky region (rows < 300) has a saturated blob of about 60-80 px at 255.
   - Converting the blob position (centre column = north, clockwise, about 1108 px/rad) gives sun azimuth ≈ 100-160° or 230-250°, and elevation ≈ 3-17°.
   - The map is always lit from azimuth 90°, elevation 20° [V, Data page and Zenodo].
   - So **roughly half the panoramas are lit from the opposite side to the map**. That is exactly the case where the organisers' own TransGeo model collapsed from 87.9% R@1 to 4.0% (180° sun rotation; arXiv 2606.29821 [V], numbers via the earlier critique).
   - Sun direction is therefore a free, exact conditioning variable. The current model has to infer it implicitly.
   - Check the same statistic on the **test** panoramas. "Strong side-lighting" probably means the sun azimuth sits near 0° or 180° relative to the map's east light.
2. **Train viewpoints are blue-noise (Poisson-disk-like) sampled, uniform, and kept away from the map border. [D]**
   - Nearest-neighbour distance: median 82 m, 5th-95th percentile 56-109 m, minimum 41.9 m.
   - Density over a 4x10 grid is flat (260-279 per cell).
   - Ordering by panorama id is random: consecutive ids are kilometres apart. **There are no traverses or trajectories**, and no page says otherwise [V].
   - Labels span x ∈ [-3486, 3478] and y ∈ [-9353, 9352]. The map spans [-3990, 3980] x [-9855, 9855]. That is **a ~500 m margin with no panoramas on any side**.
   - [I] If the test region was sampled the same way, the true positions lie in a uniform field over about 9.7 x 53 km. Density is about 19.5/km², so nearest-neighbour spacing should be roughly 170 m. No position should be within about 500 m of the map edge.
   - **Your test predictions are "pulled to map edges". Each of those is almost certainly wrong.**
   - The edge region is also where the NAC DEM is embedded in the blurrier WAC DEM, with seamlines [V, Zenodo]. That makes it a natural attractor for a correlation score.
3. **The organisers' stance on multi-view.** Discussion #124 [V]: "In training, you are allowed to implement any idea... A multi-view approach as well, in case data are dense enough."
   - That does not clearly cover **test-time** joint optimisation over the 10,000 test panoramas.
   - Anything transductive below is flagged **rules-risk: ask the organisers**. A human on the team has to post that question; agents may not post.
4. **Leaderboard on 2026-11-13 [V]:** Foldons 2547 (4002/5000 within 100 m), ClairDeLune 3529, Sumatorikki 4033, bingbonk 4950. geostar is at 9301 (356/5000).
   - The leaders localise 65-80% of test panoramas from pixels.
   - So the region and lighting gap is solvable. It is not an intrinsic limit of the data.
5. **PANGU.** Using PANGU or any augmentation is allowed. The organisers say their pipeline adds noise and perturbations so that having the same renderer gives little advantage (#122 [V]).
   - The regolith texture **repeats** [V, Zenodo]. A high-capacity map encoder can memorise texture tiles and seamlines, which do not transfer.

---

## 1. Diagnosis: why the current system does not transfer

There is a 7x collapse from validation to test: 52% → 7% within 100 m. Test margins are also 3.6x smaller (median 0.0075 vs 0.027). This is not a calibration or hyperparameter problem. My ranking of causes, most likely first:

**(a) The map encoder memorises one map. (region gap; strongest evidence)**
- There is exactly one labelled map. The 32-channel U-Net sees the same 8 x 20 km of pixels every step.
- The "honest" validation band is still the same map, rendered with the same texture, seamlines, noise realisation and relief statistics. It is only 2 km away from the training data.
- Evidence:
  - Train within-5 m reaches 90% while validation degrades over training (42% at step 6000).
  - Mined hard negatives become trivially easy by step 1250. The model can tell *training-map places* apart by memorised appearance, not by matching geometry to the panorama.
  - Test margins are uniformly low. On the test map, the encoder's features are less distinctive for *every* panorama, which points to a map-side representation shift rather than a few hard panoramas.

**(b) Lighting is entangled with appearance. (lighting gap)**
- The BEV template is built from image intensities lifted to the ground.
- With the sun 180° from the map light, every slope-shading and shadow cue inverts its sign relative to the map.
- The model has to learn a sun-dependent mapping implicitly from about 8k examples. Dark, side-lit test panoramas sit in the tail of that distribution.
- Your own bins show it: dark terrain 31% vs 62%; side-lit 39% vs 59%.

**(c) The template has too little information for the search area. (search ambiguity)**
- The template is ±160 m (325 m square). The test search space is 2136 x 10794 ≈ 23 M positions, about 3.7x the train map and far more than the validation band.
- [I] The number of false peaks that beat a given true score grows roughly linearly with the number of positions, while the true score does not improve. So even with no domain shift, accuracy at a fixed template quality drops as the area grows.
- The panorama sees out to the ~3 km horizon, but the model uses only the ±160 m near field.
- Map texture repeats [V], and the test region is reportedly smoother and darker. Both reduce the information in the near field.

**(d) Map-edge and hub attractors. (search ambiguity; easy fix)**
- Edge-aware normalisation plus blurry WAC border regions produce generically high scores at the edges.
- "Hub" positions shared by many panoramas are classic **hubness**: some map locations correlate well with almost any template.
- Neither can be true:
  - The border margin has no panoramas [D, if test sampling matches train].
  - Panoramas are at least about 40 m apart [D].

**(e) Self-training amplified (a)-(d).**
- On test, the pseudo-label selection (top margin) favours exactly the attractors: edges and hubs.
- Training on them reinforces those attractors. This is textbook confirmation bias (Arazo et al. 2020 [V]).

**A quick sanity check is still worth doing.**
- 356/5000 within 100 m is about 1000x chance (chance is about 0.3 panoramas). So the coordinate pipeline is not fundamentally broken.
- Still, confirm three things:
  - The test map is normalised like the train map, using *local* statistics. Global statistics over a darker map would shift everything.
  - The u,v → x,y conversion uses the test metadata (x = -5310 + 5(u+½), y = 26980 - 5(v+½)).
  - FFT padding does not wrap around.

---

## 2. Literature survey (condensed)

### 2.1 Fine-grained cross-view metric localisation (ground-to-aerial)

| Work | What it does | Cross-area evidence | Relevance |
|---|---|---|---|
| OrienterNet, Sarlin et al., CVPR 2023, [arXiv 2304.02009](https://arxiv.org/abs/2304.02009) [V] | Image → neural BEV, then exhaustive correlation against a map raster; supervised only by pose. | Generalises across cities and datasets, but the map is semantic OSM, not appearance. | This is your current design. Its map is a *symbolic, lighting-free* raster; yours is an appearance image, which is the root of gap (a)/(b). |
| CCVPE, Xia, Booij, Kooij, TPAMI 2024, [arXiv 2303.05915](https://arxiv.org/abs/2303.05915) [V] | Dense multi-scale heatmap over an aerial tile. | VIGOR cross-area degrades relative to same-area (code has a `crossarea` split [V]). Reported numbers vary by protocol. | Same family. Tile-local search only. |
| SliceMatch, Lentsch et al., CVPR 2023, [arXiv 2211.14651](https://arxiv.org/abs/2211.14651) [V] | Azimuth slices with geometry-guided aerial pooling. | VIGOR / KITTI. | Your heading is known, so slicing by azimuth is natural. |
| HC-Net, Wang et al., NeurIPS 2023, [arXiv 2308.16906](https://arxiv.org/abs/2308.16906) [V] | BEV homography plus correlation-aware refinement. | VIGOR cross-area 3.35 m mean (third-party summary, unverified). | Refinement stage only. |
| PureACL, Wang et al., ICCV 2023, [arXiv 2308.08110](https://arxiv.org/abs/2308.08110) [V] | Sparse view-consistent keypoints; discards off-ground objects. | KITTI / Ford seasonal. | Seasonal (appearance) robustness via sparse, geometry-consistent points. |
| Boosting 3-DoF, Shi et al., ICCV 2023, [arXiv 2307.08015](https://arxiv.org/abs/2307.08015) [V] | Geometry-guided cross-view transformer plus uncertainty-guided correlation. | KITTI. | Refinement. |
| Fervers et al., CVPR 2023, [arXiv 2211.12145](https://arxiv.org/abs/2211.12145) [V] | BEV transformer that outputs a pose distribution. | Beats SOTA "without data from the test region". | Shows metric BEV matching *can* transfer across regions when the representation is good. |
| Xia et al., "Adapting fine-grained cross-view localization to areas without fine GT", ECCV 2024, [arXiv 2406.00474](https://arxiv.org/abs/2406.00474) [V] | Self-distillation on the target area with **mode-based pseudo-GT** and **outlier filtering**. | Improves target-area accuracy. | Directly relevant: a principled form of your self-training. |
| GeoDistill, Tong et al., ICCV 2025, [arXiv 2507.10935](https://arxiv.org/abs/2507.10935) [V] | Teacher on the full panorama, student on a masked FoV; weak supervision. | Same- and cross-area VIGOR (numbers not read). | Masked-FoV consistency is a label-free target-domain signal. |
| FG², Xia & Alahi, CVPR 2025, [arXiv 2503.18725](https://arxiv.org/abs/2503.18725) [V] | 3D lift → BEV point pooling → sparse matches → Procrustes. | 28% lower mean error on VIGOR cross-area (abstract). | Sparse, interpretable matches act as a verifier. |
| CROSS, Chen et al., 2026, [arXiv 2607.12429](https://arxiv.org/abs/2607.12429) [V, preprint] | Foundation backbone (DINOv2/v3) plus DPT, 3D-grounded alignment, hypothesis ranking. | Cross-area figures from a search summary (2.25 / 1.22 m), not verified in the paper. | Evidence that foundation-feature BEV matching is current SOTA. |
| Slice-Loc, 2025, [arXiv 2508.05369](https://arxiv.org/abs/2508.05369) [V, title only] | Redundant slices plus **a-contrario validation**. | Cross-area. | A-contrario (NFA) validation is a principled false-peak test for large search areas. |
| VIGOR, Zhu et al., CVPR 2021, [arXiv 2011.12172](https://arxiv.org/abs/2011.12172) [V] | Defines the same-area / cross-area protocol and off-centre retrieval-then-offset. | — | Protocol reference. |
| Statewide Visual Geolocalization, Fervers et al., ECCV 2024, [arXiv 2409.16763](https://arxiv.org/abs/2409.16763) [V] | Retrieval over a state-sized cell grid at multiple levels of detail. | 60.6% within 50 m over Massachusetts. | The only work I found that searches areas much larger than yours. It is coarse-to-fine **retrieval then refine**, not one global correlation. |

**Takeaway [I].** Every fine-grained method assumes a ~50-100 m tile prior. Large-area work (Statewide) is retrieval-first. Cross-area gaps in VIGOR are modest (around 1.5-2x error), because street-view and satellite RGB are photometrically stable and the backbones are ImageNet- or DINO-pretrained. Your gap (7x) is much larger. The extra ingredients are one training map plus a lighting inversion. Urban results therefore say little about lunar transfer.

### 2.2 Foundation-model features

- DINOv2, [arXiv 2304.07193](https://arxiv.org/abs/2304.07193) [K]. DINOv3, Siméoni et al. 2025, [arXiv 2508.10104](https://arxiv.org/abs/2508.10104) [V]: high-quality dense features, Gram anchoring.
- AnyLoc, Keetha et al., RA-L 2023, [arXiv 2308.00688](https://arxiv.org/abs/2308.00688) [V]: frozen DINOv2 features plus VLAD give up to 4x gains in *unstructured* domains (aerial, underwater, subterranean). This is the strongest evidence that frozen self-supervised features transfer to unusual imagery.
- RoMa, Edstedt et al., CVPR 2024, [arXiv 2305.15404](https://arxiv.org/abs/2305.15404) [V]: **frozen** DINOv2 coarse features plus ConvNet fine features. SOTA on WxBS, the extreme-appearance-change benchmark. This is the model for a robust verifier and refiner.
- WARG, Chen et al. 2026, [arXiv 2606.10602](https://arxiv.org/abs/2606.10602) [V, preprint]:
  - **Lunar** rover-to-satellite localisation with a **frozen DINOv3 + DPT** shared between both views, a depth-based geometric graph and hypothesis scoring.
  - LuSNAR sim 0.32 m; zero-shot south-polar sim 3.63 m vs 33 m for the prior SOTA; real Yutu-2 1.68 m, but within a 100 m x 100 m search area.
  - This is the closest published analogue to your problem. Note its search area is tiny.
- Holden et al. 2026, [arXiv 2601.09107](https://arxiv.org/abs/2601.09107) [V, preprint]:
  - Planetary ground-aerial localisation.
  - Synthetic-only RGB got 46.9% top-20% on real data. **Segmentation masks (SAM 2) as a domain-bridging input** got 80.2% with no real labels.
  - Lesson: a *structured intermediate representation* beat raw appearance for sim-to-real. This is lab analogue data only.
- Depth Anything V2, NeurIPS 2024, [arXiv 2406.09414](https://arxiv.org/abs/2406.09414) [V]: relative depth trained on synthetic data plus pseudo-labelled real data. On grey regolith with low sun, monocular depth foundation models are untested [I]. Your 2.5 m camera with zero pitch and roll already gives the flat-ground range per row exactly, so their main use would be *relief deviations*, which are the hard part.

**Frozen vs fine-tuned.** The consistent pattern (RoMa, AnyLoc, WARG, GeoDistill, CROSS) is a **frozen** foundation backbone with a small trainable head (DPT or adapters). With a single training map, a frozen backbone removes most of the capacity that can memorise map texture. That is the property you need.

Caveat: DINO was pretrained on natural RGB. Grayscale lunar renders with extreme dynamic range are out of distribution. Feature quality on dark, shadowed regions must be measured, not assumed (see experiment E2).

### 2.3 Planetary / lunar localisation

- **Censible**, Nash et al., ICRA 2024 ([JPL PDF](https://www-robotics.jpl.nasa.gov/media/documents/2024_Global_Localization_ICRA.pdf)) [V].
  - Perseverance: stereo ortho-mosaic of the panorama registered to HiRISE with a modified census transform. Sub-metre, on 264 real images.
  - Prior uncertainty is tens of metres, not tens of km. Cited by the organisers as inspiration [V via earlier critique].
- **Organisers' precursor**, Nguyen, Märtens, Chin, SPAICE 2026, [arXiv 2606.29821](https://arxiv.org/abs/2606.29821) [V]: TransGeo retrieval on PANGU renders, with lighting collapse (see §0).
- **Lunar-CV** (Chang'e-2 7 m/px orthophotos, 8,100 simulated panoramas), Springer 2024, [doi 10.1007/s44267-024-00045-y](https://doi.org/10.1007/s44267-024-00045-y). Exists per Springer listing; journal (probably *Visual Intelligence*), authors and results **not verified** (paywall redirect).
- **Skyline / horizon to DEM**:
  - Baatz et al., ECCV 2012 [V]; Saurer et al., IJCV 2016 [V]. Switzerland-scale (40,000 km²) skyline retrieval from a DEM.
  - NASA lunar horizon navigation (NTRS 20240011910) [V, exists].
  - FSR 2019 CMU "Ray tracing and use of shadows as features... lunar polar terrain" [V, exists]: shadows break skyline extraction, so treat them as semantic features.
  - In your problem there is no DEM, so skylines need a height field estimated from the shaded map. Your `HORIZON.md` attempt (3/5000) shows this is hard when used *alone*.
- **Crater-based**: ShadowNav, [arXiv 2301.04630](https://arxiv.org/abs/2301.04630) and [arXiv 2405.01673](https://arxiv.org/abs/2405.01673) [V]. Uses stereo or illuminated craters, a particle filter and an odometry prior. Not lost-in-space.
- **Illumination-robust registration**: Geo-LoFTR (Mars helicopter), Pisanti et al., [arXiv 2502.09795](https://arxiv.org/abs/2502.09795) [V]. Geometry-aided matcher trained on renders over a simulated Martian day, which improves robustness to large lighting differences.
- **Single-image lunar topography**: ELunarDTMNet, Chen et al. 2026, [arXiv 2601.09468](https://arxiv.org/abs/2601.09468) [V exists]. CNN SfS is more robust to illumination than classical SfS, but it needs a coarse DTM input.
- **ESA ALPER** (Magellium, ASTRA 2023) [exists, not read]: absolute localisation review. The earlier critique reports that it found skyline-only accuracy insufficient.

### 2.4 Domain generalisation / adaptation / self-training

- RandConv, Xu et al., ICLR 2021, [arXiv 2007.13003](https://arxiv.org/abs/2007.13003) [V]: random-convolution texture randomisation that preserves shape. This is well matched to "do not memorise regolith texture".
- MixStyle, ICLR 2021, [arXiv 2104.02008](https://arxiv.org/abs/2104.02008) [K]. DANN, Ganin et al., JMLR 2016, [arXiv 1505.07818](https://arxiv.org/abs/1505.07818) [K].
- Mean Teacher, [arXiv 1703.01780](https://arxiv.org/abs/1703.01780) [K]. TENT, [arXiv 2006.10726](https://arxiv.org/abs/2006.10726) [K].
- Arazo et al., confirmation bias in pseudo-labelling, IJCNN 2020, [arXiv 1908.02983](https://arxiv.org/abs/1908.02983) [V]. Xia et al. ECCV 2024 (above) [V].
- Hubness correction: CSLS from "Word translation without parallel data", Conneau et al., ICLR 2018, [arXiv 1710.04087](https://arxiv.org/abs/1710.04087) [K]. Sinkhorn / optimal transport assignment [K].

---

## 3. Candidate architectural changes

Gaps addressed: **R** = region, **L** = lighting, **S** = search ambiguity.

| # | Idea | Key refs | Expected impact here | Cost (days) | Risk | Gaps |
|---|---|---|---|---|---|---|
| C0 | **Search-space priors (not an architecture, do it first).** Mask the ~500 m border margin. Normalise scores per location (CSLS-style), using a *training* panorama bank, not test. Cap how many predictions can share one ~40 m cell. | [D] label stats; CSLS [K] | Removes edge and hub attractors. Small but certain, and needs no submission to sanity-check. | 0.5 | Low. Assumes test sampling matches train (the margin is the only assumption). | S |
| C1 | **Explicit sun conditioning.** Detect the sun disc → (az, el). FiLM-condition the BEV encoder on sun azimuth relative to the map light (90°) and on elevation. For hidden-sun panoramas, regress the sun direction from the shading. | [D]; organisers' 180° collapse [V] | Directly targets the 31-39% bins. Turns an implicit, data-hungry mapping into a conditioned one. | 1-2 | Low | L |
| C2 | **Frozen foundation backbone on both branches** (DINOv3 ViT-S/16 or ViT-B, or DINOv2), with a small trainable DPT/adapter head of 16-32 channels. The map branch is the same frozen backbone plus a light head. | RoMa, AnyLoc, WARG, CROSS [V] | Removes the map-memorisation capacity. Likely the largest single fix for (a). | 3-4 | Medium: DINO on grayscale lunar renders is unproven, and ViT stride 14-16 is coarser than 5 m cells (needs a DPT or a fine CNN branch, as in RoMa). | R (+L) |
| C3 | **Lighting-consistent geometry augmentation.** N-S mirror of map + panorama (keeps the east map light) [I]. Plus RandConv/texture randomisation and contrast/gamma on *both* map and BEV. Plus random synthetic shadows on the map side. | RandConv [V] | Doubles the effective terrain without breaking the fixed-light prior. Texture randomisation targets the repeated regolith texture. | 1 | Low. Note that 90° rotations and E-W mirrors move the map light off 90°. They are fine as regularisers but create unseen map-light worlds. | R |
| C4 | **Procedural multi-map synthetic pretraining.** Generate dozens to hundreds of procedural terrains (fractal relief, crater size-frequency, rocks) with your renderer (`lunar_render.py`): map at az 90°/el 20°, panoramas at random low suns. No real DEMs (rules). Pretrain, then fine-tune on PANGU train. | Domain randomisation [K]; Depth Anything V2 synthetic-first [V]; Geo-LoFTR [V] | Breaks the one-map problem. The map encoder must learn shading → geometry, not identity. | 5-8 | Medium-high: sim-to-PANGU gap (Hapke vs your BRDF, texture). Mitigate by mixing in real train data and testing on honest val. | R, L |
| C5 | **Geometry bottleneck: match in a lighting-free representation.** The map branch predicts relative height / E-W slope (SfS with the *known* map light; you already have a self-supervised SfS loss). The panorama branch predicts per-azimuth range/height profile and slope bins. Correlate geometry features instead of (or concatenated with) appearance features. | OrienterNet (symbolic map) [V]; ELunarDTMNet [V]; Holden et al. masks [V] | Makes lighting invariant *by construction* on the map side. Lighting enters only the panorama branch, which is sun-conditioned (C1). | 4-6 | Medium: SfS height scale differs on test relief (prior critique). Use slope/curvature, which is scale-robust, not absolute height. | L, R |
| C6 | **Bigger, multi-scale template (near + far field).** Add a coarse far-field BEV (e.g. 20 m cells to ±1.3 km, from rows nearer the horizon), plus the skyline as a polar channel matched to a map-derived occlusion profile. Search coarse first, then fine. | Statewide (multi-LOD) [V]; Baatz skyline [V] | More bits per hypothesis. False peaks fall roughly exponentially with independent evidence [I]. Also a hedge against smooth, dark near fields. | 3-5 | Medium: far-field geometry from a shaded map is noisy (horizon model 3/5000 alone), so use it as an extra channel, not a replacement. | S |
| C7 | **Top-K re-ranking verifier.** For the top K = 64-256 distinct peaks, run a cross-attention verifier between panorama polar features and the map sampled in the *same* polar grid (±1-2 km), sun-conditioned. Train on the base model's own false peaks, mined over the train map, a mirrored map and synthetic maps. Add an a-contrario / NFA test. | FG² [V]; Slice-Loc a-contrario [V]; RoMa [V] | Your top-5 within 100 m (65%) vs top-1 (52%) shows ≥13 pp of headroom from re-ranking on val. Larger K plus a stronger model captures more. Also gives sub-5 m refinement. | 4-6 | Medium: the verifier can overfit like the base model. Keep its backbone frozen (C2). | S (+R) |
| C8 | **Robust self-training (after the base transfers).** Mean-teacher EMA. Pseudo-labels only if stable under TTA (sun jitter, N-S mirror, FoV masking as in GeoDistill), mode-based, with outlier filtering. Spatially stratify and cap per map cell (anti-hub). Always mix in labelled source. | Xia ECCV 2024 [V]; GeoDistill [V]; Arazo [V] | Moderate gain once the base is above ~30% on test. Harmful below that (as you saw). | 2-3 | Medium | R |
| C9 | **Transductive joint localisation.** Pairwise relative pose between nearby test panoramas from shared far-field/horizon. Assemble constellations and match them rigidly. Global Sinkhorn with a minimum-spacing prior. | [I]; Sinkhorn [K] | Potentially large for S: a constellation of 5 panoramas has ~5x the evidence. | 6-10 | **High: rules ambiguity (#124)**. Test spacing of ~170 m gives limited overlap. | S |
| C10 | Feature-level adversarial alignment (DANN) between train-map and test-map features. | DANN [K] | Aligns marginals; does not guarantee correct correspondences. Weak for metric matching. | 2 | Medium-high: can collapse discriminative detail. | R |

Rejected or deprioritised:
- Global descriptor retrieval: the organisers' paper, Watchpoint76 and your polar model all show it fails here.
- Crater-only lost-in-space localisation: see the earlier critique.
- Monocular depth foundation models as the main signal: untested on lunar renders, and flat-ground geometry is already exact.

---

## 4. Ranked recommendations

The ordering is meant to give the most transfer per day and to make every step measurable on honest validation first.

### Prerequisite: a validation that predicts test (half a day; do before anything else)

The current honest validation (same map, 2 km buffer) cannot detect map-encoder memorisation. Add two label-free test proxies:

1. **Distractor-augmented validation.** Search each validation panorama over *[validation band of the train map] ∪ [entire test map]*.
   - The test map contains no true positives, so every top-1 landing on it is a measured false positive caused by region shift.
   - It also reproduces the test-scale search area.
   - Report: within 5 m, within 100 m, % of top-1 on the test map, and margin distribution.
   - The current model should show a large "% on test map" if diagnosis (a)/(d) is right.
2. **Label-free test diagnostics.** These are cheap to compute every run:
   - fraction of predictions inside the 500 m margin;
   - hub count (cells with ≥2 predictions within 40 m);
   - spatial uniformity of predictions (KS statistic vs uniform over the inner region);
   - TTA agreement rate (original vs N-S-mirrored map + panorama agree within 5 m);
   - test margin median.
3. Optionally, a **mirrored-map split.** Train on the N-S-mirrored train map only, validate on the original. This is a cheap proxy for an unseen map with the same terrain statistics, though weaker than the distractor test.

Gate every submission on improvement in (1) and in at least three of the diagnostics in (2).

### Rank 1: frozen-foundation, sun-conditioned BEV matcher (C2 + C1 + C3 + C0)

**Design sketch:**
- **Inputs:**
  - Panorama ground band (as now), plus a sun token (az − 90°, el) from the sun-disc detector. If no disc is found, a small regressor predicts it from shading.
  - Test map tiles with local contrast normalisation.
- **Backbone:**
  - Frozen DINOv3 ViT-S/16 (or DINOv2 ViT-S/14) on both the panorama and the map. Grayscale replicated to 3 channels.
  - A trainable fine CNN branch, a few layers at stride 2-4, RoMa-style. Restrict it with RandConv augmentation and weight decay so it cannot memorise texture.
  - A DPT head of 32 channels.
  - FiLM layers in the panorama head conditioned on the sun token.
- **Representation:**
  - Same polar → BEV lift (learned depth bins with a flat-ground prior). Keep 5 m cells.
  - Map features: frozen backbone plus a light head of 1-2 conv layers. **This deliberately limits map-side capacity.**
- **Training:**
  - Local softmax (as now), plus hard negatives from the model's own top-K false peaks over the whole train map, refreshed every N steps. The current random far crops are too easy.
  - Augmentations: N-S mirror (light-consistent), RandConv, gamma/contrast on both views, synthetic dark/low-sun panorama relighting.
- **Inference:**
  - FFT correlation over the inner region (500 m margin masked).
  - Per-location CSLS normalisation using a bank of about 2,000 training panoramas' scores (single-view, no test transduction).
  - Top-K distinct peaks, then sub-pixel quadratic refinement.

**Minimal experiment (2-3 days):**
- Swap only the encoders (frozen DINO + light heads), keeping the BEV lift and the loss.
- Compare against the baseline on distractor-augmented validation and on the test diagnostics.
- Ablate: (i) frozen vs fine-tuned last blocks, (ii) with and without the sun token, (iii) with and without CSLS + margin mask.
- Success means "% top-1 on test map" drops sharply and the test median margin rises toward validation levels.
- Also measure DINO feature quality in dark regions: nearest-neighbour patch matching between map and BEV at the true pose, binned by brightness.

### Rank 2: top-K re-ranking verifier with long-range polar context (C7 + C6)

**Design sketch:**
- **Candidates:** top 128 distinct peaks from Rank 1 (or from the current model).
- **Verifier input:**
  - The panorama's polar features (64-128 azimuth bins x rows, frozen backbone).
  - For each candidate, the map features sampled on the *same* log-polar grid out to ±1.5 km. Heading is known, so the azimuths align exactly.
  - Two sun tokens.
  - Optionally a map-derived occlusion/skyline profile from your SfS height (the `HORIZON.md` machinery) as an extra channel.
- **Model:** a 4-6 layer cross-attention transformer over azimuth bins (panorama queries, map keys). Output a scalar score per candidate plus a 2D offset (≤10 m) for refinement.
- **Training:** listwise softmax over {true pose + the base model's own top-127 false peaks on train}, re-mined periodically. Include mirrored and, later, synthetic maps.
- **Inference:** re-score the 128 candidates and refine the winner. If there is no clear winner, still output the best candidate; abstention earns nothing.

**Why:**
- Your top-5 within 100 m is 13 pp above top-1 on validation. A verifier with 5-10x more spatial context (±1.5 km vs ±160 m) attacks the search ambiguity directly.
- The polar sampling of the map at known heading is the same geometry that made the polar model learn in-domain. Here it only has to separate 128 candidates, not 23 M positions.

**Minimal experiment (2 days):**
- Train the verifier on the current model's top-128 lists on train.
- Evaluate on distractor-augmented validation: within 100 m after re-ranking vs before, and recall@128 (the ceiling).
- If recall@128 on the distractor validation is below about 70%, Rank 1 must come first.

### Rank 3: procedural multi-map synthetic pretraining (C4), optionally with the geometry bottleneck (C5)

**Design sketch:**
- Build 50-200 procedural terrains of 10 x 10 km. All procedural, **no real DEMs**:
  - fractal (fBm) base relief with varied roughness, including deliberately smooth, dark mare-like regions to mimic the test set;
  - craters from a power-law size-frequency distribution with degraded profiles;
  - rock fields correlated with craters (as PANGU does [V]);
  - random texture tiles.
- Render each map at az 90°/el 20° and about 2-5k panoramas at random sun (az uniform, el 2-20°) with your BRDF and sensor noise.
- Pretrain Rank-1's heads (and the verifier) on all maps, then fine-tune on PANGU train with the synthetic maps still in the mix (for example 30%).
- **Geometry-bottleneck variant:** add an auxiliary head that predicts the synthetic ground-truth slope and curvature from the map, and per-ray range/elevation-angle profiles from the panorama. Match on [appearance features ‖ geometry features]. The synthetic data provides exact geometry labels, which PANGU train lacks.

**Minimal experiment (about 5 days including the generator):**
- Train with synthetic maps only and evaluate zero-shot on PANGU honest validation.
  - Any non-trivial within 100 m (say >10%) shows the sim features transfer.
- Then sim+real vs real-only on distractor-augmented validation.
- Kill criterion: if sim+real is not better than real-only on the distractor metric, drop the synthetic data.

### Rank 4: robust self-training, once Rank 1-2 lifts test above about 25-30% (C8)

**Design sketch:**
- A teacher (EMA of the student) produces pseudo-labels on test. Accept a pseudo-label only if all of these hold:
  - (i) the top-1 agrees within 5 m across ≥3 TTA views: N-S mirror, two gamma/contrast settings, and a 50% FoV-masked panorama (GeoDistill idea);
  - (ii) the verifier score is above a threshold;
  - (iii) it is not in the margin and is not a hub (≤1 accepted label per 40 m cell).
- Stratify acceptance across sun bins and brightness bins so it does not only learn the easy, bright, front-lit cases.
- Each batch contains ≥50% labelled train data (Arazo).
- Re-mine hard negatives on test from the teacher's top-K false peaks. These are hard negatives in the *target* region, which the current miner never sees.

**Minimal experiment:**
- Simulate on validation: treat the validation band as "unlabelled target" and run one round.
- Check that accepted-label precision is ≥95% and that within 5 m on the held-out half of the band improves.
- Only then apply it to test.

### Rank 5 (optional, rules permitting): transductive constellation matching (C9)

**Ask the organisers first.** #124 only clearly covers training.

**Design sketch:**
- For each test panorama, find candidate neighbours whose top-K sets overlap.
- Estimate relative offsets between panorama pairs by correlating their BEV/far-field features against each other. Heading is known, so this is a 2D translation search.
- Jointly choose one hypothesis per panorama by belief propagation or a Sinkhorn assignment, with a pairwise term (relative offset consistency) and a minimum-spacing prior (no two within about 40 m).

**Minimal experiment:** on validation, simulate test density by subsampling to about 19.5/km² and measure the gain over independent Rank-2 predictions.

---

## 5. Honest caveats

- **Domain mismatch of evidence.** Almost all quantitative cross-area evidence (VIGOR, KITTI) is urban RGB with stable illumination and roughly 50-100 m tile priors. None of it covers a 23 M-position search, a single training map, or a 180° lighting inversion.
  - The closest lunar analogue (WARG, [V] preprint) reports strong zero-shot sim-to-sim transfer with frozen DINOv3, but within a 100 m x 100 m search area. Its results do not say whether frozen DINO features keep discriminating at 54 km scale on dark terrain.
- **Preprints.** WARG, CROSS, Holden et al., ELunarDTMNet and Slice-Loc are 2025-2026 arXiv preprints. I read their abstracts or summaries, not their full results tables. The cross-area numbers quoted for CROSS, HC-Net and CCVPE come from search summaries and are **not verified** against the papers.
- **Not verified:**
  - The Lunar-CV paper's authors, journal and results (Springer paywall redirect).
  - The ESA ALPER conclusions (taken from the earlier critique).
  - Every [K] reference (DINOv2, MixStyle, DANN, Mean Teacher, TENT, CSLS). These are well known, but I did not reopen them this session.
- **My own measurements are limited:**
  - The sun-disc measurement uses 24 sample train panoramas. The test sun distribution is unmeasured.
  - The 500 m margin and blue-noise sampling are measured on train only. Applying them to test is an assumption: plausible because both regions come from the same generation pipeline, but unconfirmed. If test viewpoints were sampled differently, the margin mask could cost points. Check it on the high-margin subset of your current test predictions before relying on it.
- **Rules.**
  - Procedural synthetic terrain is clearly fine. Real lunar DEMs of any kind remain out of bounds, by your own constraint and the organisers' guidance.
  - Test-time transductive methods (C9, and any test-statistic CSLS) are ambiguous under #124. The single-view CSLS variant using a *training* panorama bank avoids this.
- **Leaders' methods are unknown.** The leaderboard shows the problem is solvable. It does not say how.
- **Cost estimates** assume the existing `bev.py` infrastructure and one GPU node (H200 on Apollo). The procedural generator in Rank 3 is the most likely to overrun.

## Sources (main)
- Kelvins Lunar X-view: [home](https://kelvins.esa.int/lunar-x-view/), [challenge](https://kelvins.esa.int/lunar-x-view/challenge/), [data](https://kelvins.esa.int/lunar-x-view/data/), [scoring](https://kelvins.esa.int/lunar-x-view/scoring/), [rules](https://kelvins.esa.int/lunar-x-view/rules/), [discussion #122](https://kelvins.esa.int/lunar-x-view/discussion/122/), [#124](https://kelvins.esa.int/lunar-x-view/discussion/124/), [leaderboard](https://kelvins.esa.int/lunar-x-view/leaderboard/leaderboard); [Zenodo record](https://zenodo.org/records/23657140).
- All papers are linked inline in §2 and §3.
