# Cross-area (unseen-region) generalisation in fine-grained cross-view ground-to-aerial localisation

Context for the reader: the lunar task trains on ONE map and tests on a DIFFERENT map. That is a more extreme version of the "cross-area" splits below. VIGOR cross-area means training on 2 US cities and testing on 2 other cities. KITTI Test2 means training and testing on different KITTI regions. Ford Multi-AV (FMAVS) cross-area means different routes. Every benchmark below still trains on many thousands of distinct aerial patches from several areas, so the lunar single-map setting is harsher than any published split.

## Q1. Same-area vs cross-area numbers (VIGOR, KITTI, Ford, RobotCar; OrienterNet, CCVPE, HC-Net, Shi & Li, SliceMatch, Boosting/GGCVT, PureACL, FG2, GeoDTR, Sample4Geo, 2024-2026 methods)

### Takeaway
On VIGOR (panoramas, like the lunar input) the drop from same-area to cross-area is moderate: mean error rises about 7-40% and the median barely moves. On KITTI (front camera, narrow FoV) the drop is severe: CCVPE's mean error goes from 1.22 m to 9.16 m and HC-Net's from 0.80 m to 8.47 m. The damage shows up mostly as more large-error outliers and wrong modes, not as a uniform blur. That matches the lunar symptoms: low margins and predictions bunching in a few regions.

### Cited Findings

**VIGOR, positives only, known orientation, mean / median error (m), same-area vs cross-area** (table compiled in FG2, CVPR 2025):
- SliceMatch (CVPR 2023): 5.18 / 2.58 same vs 5.53 / 2.55 cross — [FG2](https://arxiv.org/html/2503.18725)
- CCVPE (TPAMI 2023): 3.60 / 1.36 same vs 4.97 / 1.68 cross — [FG2](https://arxiv.org/html/2503.18725); same numbers in [CCVPE](https://arxiv.org/html/2303.05915v3)
- GGCVT / "Boosting 3-DoF" (Shi et al., ICCV 2023): 4.12 / 1.34 same vs 5.16 / 1.40 cross — [FG2](https://arxiv.org/html/2503.18725)
- DenseFlow (Song et al., NeurIPS 2023): 3.03 / 0.97 same vs 5.01 / 2.42 cross. This is the largest relative median jump among these methods — [FG2](https://arxiv.org/html/2503.18725)
- HC-Net (NeurIPS 2023): 2.65 / 1.17 same vs 3.35 / 1.59 cross — [FG2](https://arxiv.org/html/2503.18725)
- FG2 (CVPR 2025): 1.95 / 1.08 same vs 2.41 / 1.37 cross. The authors claim 26% (same) and 28% (cross) lower mean error than HC-Net — [FG2](https://arxiv.org/html/2503.18725)
- CVR: 8.82 / 7.68 same vs 9.45 / 8.33 cross. Eff-CVR: 7.89 / 6.25 vs 8.27 / 6.60 — [CCVPE](https://arxiv.org/html/2303.05915v3)
- CCVPE's probability at the ground-truth location (P@GT, x10^-3, mean/median) falls from 1.60 / 1.12 (same) to 1.08 / 0.71 (cross). The heatmap becomes less peaked in a new area — [CCVPE](https://arxiv.org/html/2303.05915v3)

**VIGOR, unknown orientation (360°), loc mean / median (m); orientation mean / median (°):**
- CCVPE: same 3.74 / 1.42, 12.83° / 6.62°; cross 5.41 / 1.89, 27.78° / 13.58° — [CCVPE](https://arxiv.org/html/2303.05915v3)
- SliceMatch: same 8.41 / 5.07 and cross 8.48 / 5.64 [per CCVPE](https://arxiv.org/html/2303.05915v3). FG2's table instead lists 6.49 / 3.13 and 7.22 / 3.31 — [FG2](https://arxiv.org/html/2503.18725). The two sources disagree, probably because of different SliceMatch versions or settings.
- DenseFlow: same 4.97 / 1.90, cross 7.67 / 3.67 — [FG2](https://arxiv.org/html/2503.18725)
- FG2 one-step: same 8.95 / 7.32, cross 10.02 / 8.14. FG2 two-step: same 3.78 / 1.70, cross 5.95 / 2.40. With unknown orientation, CCVPE beats all local-feature methods — [FG2](https://arxiv.org/html/2503.18725)

**KITTI (±20 m search, ±10° orientation prior), Test1 = same-area vs Test2 = cross-area:**
- Shi & Li 2022, "HighlyAccurate"/LM (CVPR 2022): mean / median 12.08 / 11.42 same vs 12.58 / 12.11 cross. Lateral R@1m 35.54 vs 27.82. Longitudinal R@1m 5.22 vs 5.75 — [CCVPE](https://arxiv.org/html/2303.05915v3), [PIDLoc](https://arxiv.org/html/2503.02388)
- SliceMatch: 7.96 / 4.39 same vs 13.50 / 9.77 cross. Lateral R@1m 49.09 vs 32.43 — [CCVPE](https://arxiv.org/html/2303.05915v3)
- Boosting/GGCVT: 10.01 / 5.19 same vs 13.01 / 9.06 cross. Lateral R@1m 76.44 vs 57.72. Longitudinal R@1m 23.54 vs 14.15 — [PIDLoc](https://arxiv.org/html/2503.02388)
- CCVPE: 1.22 / 0.62 same vs 9.16 / 3.33 cross. Lateral R@1m 97.35 vs 44.06. Longitudinal R@1m 77.13 vs 23.08. Longitudinal R@5m 97.16 vs 64.31 — [CCVPE](https://arxiv.org/html/2303.05915v3)
- CCVPE with 360° unknown orientation: 6.88 / 3.47 same vs 13.94 / 10.98 cross. Cross-area orientation mean 77.84°, so orientation estimation essentially collapses in new areas — [CCVPE](https://arxiv.org/html/2303.05915v3)
- HC-Net: 0.80 / 0.50 same vs 8.47 / 4.57 cross. Lateral R@1m 99.01 vs 75.00. Longitudinal R@1m 92.20 vs 58.93 — [FG2](https://arxiv.org/html/2503.18725)
- DenseFlow (Song et al.): 1.48 / 0.47 same vs 7.97 / 3.52 cross — [FG2](https://arxiv.org/html/2503.18725)
- FG2: 0.75 / 0.52 same vs 7.45 / 4.03 cross. Lateral R@1m 89.46 but longitudinal R@1m only 12.42 cross — [FG2](https://arxiv.org/html/2503.18725)
- PureACL (ICCV 2023), as reproduced by PIDLoc: 11.57 / 11.33 same vs 11.71 / 11.57 cross. SIBCL: 9.14 / 7.43 vs 9.73 / 8.24 — [PIDLoc](https://arxiv.org/html/2503.02388)
- PIDLoc (CVPR 2025): 1.15 / 0.36 same vs 4.96 / 1.17 cross. Lateral R@1m 71.01 and longitudinal R@1m 50.02 cross. The authors credit global context and spatial relationships, and say LM-optimiser methods "converg[e] to a local optimum in repetitive patterns" — [PIDLoc](https://arxiv.org/html/2503.02388)
- Retrieval baselines on KITTI cross-area, lateral / longitudinal R@1m: DSM 10.77 / 3.87 — [OrienterNet](https://arxiv.org/html/2304.02009)
- CROSS (2026, preprint) reports KITTI mean error under ±180° orientation noise of 7.93 m cross-area and 7.19 m same-area. This is from a search snippet and was not verified in the paper — [CROSS arXiv 2607.12429](https://arxiv.org/pdf/2607.12429)
- OGH-Net (IEEE TIP 2026) claims 11% lower mean localisation error on VIGOR and 27% lower on KITTI in the cross-area unknown-orientation setting. These are search-snippet figures and were not verified — [OGH-Net](https://doi.org/10.1109/tip.2026.3697650)

**Ford Multi-AV Seasonal (FMAVS), mean / median (m), same vs cross:**
- Shi & Li HighlyAccurate: 5.12 / 4.18 vs 6.58 / 5.62 — [PIDLoc](https://arxiv.org/html/2503.02388)
- PureACL with 1 camera: 5.45 / 4.68 vs 6.50 / 6.33. PureACL with 4 cameras: 3.43 / 2.08 vs 6.43 / 4.87 — [PIDLoc](https://arxiv.org/html/2503.02388)
- SIBCL: 4.19 / 1.08 vs 15.20 / 13.69, a catastrophic cross-area failure — [PIDLoc](https://arxiv.org/html/2503.02388)
- PIDLoc: 1.42 / 0.88 vs 4.81 / 2.95 — [PIDLoc](https://arxiv.org/html/2503.02388)
- The original PureACL abstract claims median lateral and longitudinal errors below 0.5 m and median orientation error below 2° on KITTI and Ford. That uses the original authors' setting, which differs from PIDLoc's reproduction — [PureACL ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Wang_View_Consistent_Purification_for_Accurate_Cross-View_Localization_ICCV_2023_paper.html)

**Oxford RobotCar:**
- CCVPE reports median lateral and longitudinal error below 1 m and median orientation error about 1° on three test traversals, at 14 FPS. These are sequential traversals of the same general area, not a strict cross-area split — [CCVPE](https://arxiv.org/html/2303.05915v3)

**OrienterNet (CVPR 2023, OSM maps):**
- The training set (MGL) has 12 cities and about 760k-855k images; the counts differ between sections of the paper — [OrienterNet](https://arxiv.org/html/2304.02009)
- On KITTI Test2 (cross-area), zero-shot from MGL: lateral R@1/3/5m 53.51 / 88.85 / 94.47 and longitudinal 26.25 / 59.84 / 70.76. Trained only on KITTI: lateral 51.26 / 84.77 / 91.81 and longitudinal 22.39 / 46.79 / 57.81. MGL then KITTI: lateral 65.91 / 92.76 / 96.54 and longitudinal 33.07 / 65.18 / 75.15 — [OrienterNet](https://arxiv.org/html/2304.02009)
- Quote: "training OrienterNet solely on KITTI results in overfitting, as the dataset is too small to learn rich semantic representations" — [OrienterNet](https://arxiv.org/html/2304.02009)

**Retrieval methods (coarse geo-localisation), VIGOR R@1 same vs cross:**
- SAFA: 18.69 vs 2.77. SAFA+mining: 38.02 vs 9.23. VIGOR baseline: 41.07 vs 11.00. TransGeo: 61.48 vs 18.99. SAIG: 55.60 vs 22.35. GeoDTR: 56.51 vs 30.02. GeoDTR+: 59.01 vs 36.01 — [GeoDTR+](https://arxiv.org/html/2308.09624)
- Sample4Geo (ICCV 2023): cross-area R@1 61.70 and hit rate 69.87 [per alphaXiv summary](https://alphaxiv.org/overview/2303.11851v2). Same-area R@1 77.86 appears in its supplementary ablation for k=64 neighbours — [Sample4Geo supp.](https://openaccess.thecvf.com/content/ICCV2023/supplemental/Deuser_Sample4Geo_Hard_Negative_ICCV_2023_supplemental.pdf)
- Retrieval methods lose 40-85% of R@1 cross-area, much more than fine-grained metric methods on VIGOR.

### Inferences
- Methods with explicit geometry (polar/BEV correlation such as CCVPE, homography/BEV such as HC-Net, 3D points such as FG2) lose roughly 25-40% in mean error on VIGOR cross-area. Retrieval descriptors lose much more. Correlating dense spatial features against the map is the more transferable design, so the current BEV-correlation architecture is the right family.
- The KITTI cross-area collapse (about 7-10x mean error) is dominated by longitudinal ambiguity and by priors learned from layout, such as road direction. Lunar terrain has no roads, but craters and slope shading can play the same role: a "typical terrain" prior that fits the training map.
- The median rises less than the mean in nearly every case. Failures are multi-modal outliers, so judge improvements by R@5m and R@25m and by the fraction of outliers, not the median alone.

### Gaps
- I found no published single-map-to-different-map result; every benchmark trains on many areas.
- I could not verify the original Sample4Geo main-table same-area R@1 (77.86 comes from the supplementary ablation), or exact numbers for OGH-Net, CROSS, GeoFlow, ARC-Loc or "Beyond Local Refinement" (2026 preprints).
- I found no strict cross-area protocol for Oxford RobotCar.

## Q2. Which ingredients are credited with better cross-area transfer

### Takeaway
The best-supported levers are: (a) more and more diverse training areas, which is the single strongest effect; (b) strong pretrained features, where DINO features nearly erase the same/cross gap for G2SWeakly on VIGOR; (c) explicit geometry or local-feature matching rather than global descriptors; (d) layout and semantic augmentation and hard negatives for retrieval; (e) FoV and orientation randomisation; (f) RANSAC or robust aggregation and heatmap outputs that expose uncertainty.

### Cited Findings
- **Pretrained or foundation features:** G2SWeakly with a VGG backbone gets VIGOR mean / median 4.81 / 1.61 same vs 5.20 / 1.44 cross. With a DINO backbone it gets 3.61 / 1.59 same vs 3.58 / 1.45 cross, so cross-area is no worse than same-area. GeoDistill on top of DINO reaches 2.68 / 1.20 cross. Whether the DINO backbone was frozen was not confirmed in the text I read — [GeoDistill](https://arxiv.org/html/2507.10935v1)
- **Many cities / diverse data:** OrienterNet trained on 12-city MGL outperforms zero-shot the same model trained on KITTI itself. Pretraining on MGL and fine-tuning on KITTI gives the best result: longitudinal R@1m 33.07 vs 22.39 for KITTI-only — [OrienterNet](https://arxiv.org/html/2304.02009)
- **Diverse data (2026):** OpenCVL (Xia, Zaffar, Fu, Alahi, Kooij; preprint, Aug 2026) trains the Loc2 model on a large, diverse multi-region dataset. With a ±10° prior, KITTI cross-area mean / median is 5.07 / 2.84 m when pretrained on OpenCVL vs 5.60 / 3.01 m when trained on KITTI only. Same-area improves too: 0.93 / 0.61 vs 1.13 / 0.77 — [OpenCVL](https://arxiv.org/html/2608.25274)
- On OpenCVL's own cross-area test set, a KITTI-trained model gets 15.57 / 13.60 m vs 6.72 / 4.30 m when trained on OpenCVL with 0.3 weighting of noisy data. Adding noisy-label data "enhances overall robustness rather than causing overfitting to noisy supervision" — [OpenCVL](https://arxiv.org/html/2608.25274)
- The OpenCVL authors note that KITTI's orientation prior may let Loc2 learn fixed associations between the camera frustum and the aerial image, which hurts generalisation — [OpenCVL](https://arxiv.org/html/2608.25274)
- **Explicit BEV vs planar vs retrieval (OrienterNet ablation, MGL val, position R@1/3/5m):** retrieval 2.02 / 15.21 / 24.21; featuremetric refinement 8.09 / 26.02 / 35.31; planar BEV 14.28 / 44.59 / 56.08; full OrienterNet BEV 15.78 / 47.75 / 58.98. These are same-distribution numbers, not cross-area — [OrienterNet](https://arxiv.org/html/2304.02009)
- **Geometric layout vs low-level details (retrieval):** GeoDTR+ attributes cross-area failure to "the lack of ability to extract the geometric layout of visual features and models' overfitting to low-level details" — [GeoDTR+](https://arxiv.org/html/2308.09624)
- **GeoDTR+ augmentation and sampling ablation** (CVUSA→CVACT R@1): raw 53.65; semantic augmentation 55.77; layout simulation 58.09; both, as "CHSG" contrastive hard-sample generation, 61.17. CVACT→CVUSA goes from 42.11 to 53.89 with CHSG. Same-area stays flat (95.77 vs 95.40). A bigger batch (64) alone gives 57.18 and does not substitute — [GeoDTR+](https://arxiv.org/html/2308.09624)
- **Hard negatives:** Sample4Geo reports that combining geographic-neighbour and visual-similarity hard-negative mining gives a larger gain in the cross-area setting than in same-area — [Sample4Geo](https://arxiv.org/abs/2303.11851)
- **FoV and orientation randomisation:** CCVPE finds that training on random FoVs between 108° and 360° works well across all test FoVs, and that a more accurate orientation prior improves localisation without retraining — [CCVPE](https://arxiv.org/html/2303.05915v3)
- GeoDistill finds that FoV masking as plain augmentation hurts, but inside teacher-student distillation it helps. Error rises when the FoV is below 90° or above 240°, so it samples 180-240° — [GeoDistill](https://arxiv.org/html/2507.10935v1)
- **Robust aggregation:** FG2 with RANSAC lowers cross-area mean error from 2.74 to 2.41 m and same-area from 2.18 to 1.95 m, at 9.26 vs 0.32 FPS. FG2's VCE loss beats L1 and L2 losses (2.17 vs 2.68 / 2.58 m on validation) — [FG2](https://arxiv.org/html/2503.18725)
- **Heatmap / uncertainty outputs:** CCVPE says its probability output "can represent localization ambiguity, and enables rejecting possible erroneous predictions" — [CCVPE](https://arxiv.org/abs/2303.05915)
- Cross-area heatmaps are multi-modal, and the argmax lands in the wrong mode — [Xia et al. ECCV 2024](https://arxiv.org/html/2406.00474v1)
- **Orientation handling:** in the unknown-orientation case, CCVPE (dense orientation field) beats local-feature methods cross-area: 5.41 / 1.89 vs FG2 two-step 5.95 / 2.40 — [FG2](https://arxiv.org/html/2503.18725)
- FG2 notes that the KITTI baselines exploit a road-direction bias for orientation, which is a learned dataset prior — [FG2](https://arxiv.org/html/2503.18725)
- **Multi-camera / wider view:** PureACL with 4 cameras degrades less cross-area on Ford than with 1 camera: median 4.87 vs 6.33 m — [PIDLoc](https://arxiv.org/html/2503.02388)
- **Global context:** PIDLoc attributes its cross-area gains (KITTI 4.96 / 1.17 vs CCVPE 9.16 / 3.33) to global context and spatial relationships — [PIDLoc](https://arxiv.org/html/2503.02388)
- **Map content:** in OrienterNet, buildings and roads, the most structural map classes, contribute most to accuracy — [OrienterNet](https://arxiv.org/html/2304.02009)

### Inferences
- The lunar model already uses frozen DINOv2, which is the ingredient with the strongest same/cross parity evidence. The remaining gap is probably in the trainable heads (BEV projection head, map head, sun-conditioning) overfitting to the one training map's statistics, such as crater density, albedo or slope distribution, or to its absolute layout. Reduce head capacity, or regularise the heads more heavily than the backbone.
- Diversity of training areas is the most reliable lever in the literature. With one map, the substitute is synthetic diversity: crop many sub-maps; rotate or flip the map with matching panorama transforms (yaw shift plus mirror, which is already partly done with N-S mirroring); render or obtain extra lunar DEMs; vary sun azimuth and elevation in the shaded map.
- Orientation-free or orientation-robust design matters less here because the panoramas are north-aligned. North-alignment does remove one large failure mode seen in the literature: orientation collapse cross-area, e.g. CCVPE 360° KITTI ori mean 77.84°.

### Gaps
- I found no controlled ablation of "frozen vs fine-tuned backbone" for cross-area in fine-grained metric localisation; the G2SWeakly DINO vs VGG comparison confounds backbone architecture with pretraining.
- I found no explicit multi-scale-feature ablation targeted at cross-area.

## Q3. Evidence that single-area training memorises, and mitigations

### Takeaway
Several papers explicitly diagnose overfitting or memorisation of training areas or low-level details. GeoDTR+ says so for retrieval, OrienterNet for KITTI-only training, CCVPE for layout priors from seen aerial scenes, and OpenCVL for frustum-aerial associations. Reported mitigations: more and diverse areas, layout-simulation and semantic augmentation with hard-sample contrastive learning, FoV randomisation, self-distillation with masking, and outlier-robust estimation.

### Cited Findings
- GeoDTR+: "the failure of generalizing to unseen areas might indicate overfitting of the model under consideration." It also notes a field-wide lack of methods for cross-area generalisation — [GeoDTR+](https://arxiv.org/html/2308.09624)
- OrienterNet: KITTI-only training "results in overfitting" because the dataset is too small — [OrienterNet](https://arxiv.org/html/2304.02009)
- CCVPE: all models degrade cross-area, because the model "can learn priors from scene layout in the aerial image" that help less on unseen aerial images. More cross-area predictions face the opposite direction — [CCVPE](https://arxiv.org/html/2303.05915v3)
- OpenCVL: the orientation prior lets models learn fixed frustum-to-aerial associations, which hurts generalisation. Training data diversity fixes much of this (cross-area 15.57 m → 6.72 m mean) — [OpenCVL](https://arxiv.org/html/2608.25274)
- FG2: baselines exploit road-direction bias on KITTI — [FG2](https://arxiv.org/html/2503.18725)
- SIBCL on Ford goes from a 1.08 m median same-area to 13.69 m cross-area. The large same-to-cross collapse is consistent with fitting area-specific cues; this is my inference from [PIDLoc](https://arxiv.org/html/2503.02388)
- **Mitigation, layout simulation plus semantic augmentation plus hard-sample contrast (CHSG):** +7.5 to +11.8 R@1 cross-dataset with no same-area cost — [GeoDTR+](https://arxiv.org/html/2308.09624)
- **Mitigation, hard negative mining (geographic plus visual):** larger gains cross-area than same-area — [Sample4Geo](https://arxiv.org/abs/2303.11851)
- **Mitigation, FoV masking inside self-distillation:** forces focus on informative local features (lane lines) and away from textureless regions. CCVPE VIGOR cross-area improves from 4.97 / 1.68 to 4.05 / 1.57, and KITTI cross-area from 8.94 / 3.33 to 6.99 / 3.14 (CCVPE baseline as reproduced in GeoDistill). This retrains on source data only, with no target-area labels — [GeoDistill](https://arxiv.org/html/2507.10935v1)
- **Mitigation, training-data mixing including noisy labels:** see the OpenCVL numbers above — [OpenCVL](https://arxiv.org/html/2608.25274)
- **Entropy minimisation does not fix it:** it sharpens heatmaps but does not correct wrong modes — [Xia et al. ECCV 2024](https://arxiv.org/html/2406.00474v1)

### Inferences
- The lunar symptom of predictions bunching in a few map regions on the unseen map looks like a learned prior over "map-patch appearance that tends to match", a hubness effect. Likely causes are map-feature head overfitting, or a learned dependence of the BEV logits on absolute map statistics. Candidate mitigations drawn from the literature:
  - per-map feature normalisation (standardise map features over the test map);
  - feature dropout and masking on both views (the GeoDistill-style FoV/sector masking idea);
  - an InfoNCE-style loss over all map positions with hard negatives drawn from visually similar distant locations (Sample4Geo, GeoDTR+);
  - photometric and illumination domain randomisation of the shaded map;
  - many random sub-map crops and rotations so the head cannot memorise absolute layout.
- Calibrated heatmaps plus RANSAC or robust voting reduce outlier damage (FG2 RANSAC: -12% mean cross-area).

### Gaps
- I found no paper that directly measures memorisation, for example a probe showing that a model localises from map-only cues; the evidence is indirect (same-to-cross gaps and author diagnoses).
- I found no feature-dropout-specific ablation for cross-area in fine-grained localisation.

## Q4. Test-time or unsupervised adaptation to a new area

### Takeaway
The main fine-grained work is Xia et al. (ECCV 2024): teacher-student self-distillation on target-area ground-aerial pairs with only a rough prior and no fine ground truth. It uses mode-based pseudo-GT and outlier filtering and gives 5-20% error reduction. GeoDistill (ICCV 2025) extends this with FoV-masked self-distillation. For retrieval, several unsupervised pseudo-label methods exist. I found no true online test-time adaptation method for metric cross-view localisation.

### Cited Findings
- **Xia, Shi, Li, Kooij, "Adapting Fine-Grained Cross-View Localization to Areas without Fine Ground Truth" (ECCV 2024).** Cross-area VIGOR, teacher → student, mean / median (m):
  - CCVPE known orientation: 4.38 / 1.76 → 3.85 / 1.57 (-12% / -11%)
  - CCVPE unknown orientation: 5.35 / 1.97 → 4.27 / 1.67 (-20% / -15%)
  - GGCVT: 5.19 / 1.39 → 4.34 / 1.32
  - Supervised oracle in the target area: CCVPE 2.31, GGCVT 2.91

  — [arXiv 2406.00474](https://arxiv.org/html/2406.00474v1)
- KITTI cross-area longitudinal improvements are smaller. CCVPE: 6.55 / 2.55 → 6.18 / 2.35. GGCVT: 9.27 / 4.66 → 8.56 / 4.35 — [arXiv 2406.00474](https://arxiv.org/html/2406.00474v1)
- **Method details:**
  - Pseudo-GT is a Gaussian (σ = 4 px) at the teacher's argmax, i.e. mode-based rather than the full heatmap.
  - Losses are applied only at coarse levels.
  - Outlier filter: train an auxiliary student on all target data and keep the 70-80% of samples where the auxiliary student and teacher agree most.
  - The target split is 70/10/20 for training, validation and test.
  - Adaptation costs about 6 h on top of 16 h of training (CCVPE, VIGOR).

  — [arXiv 2406.00474](https://arxiv.org/html/2406.00474v1)
- **Ablation (GGCVT, VIGOR val):** teacher 5.16 / 1.40; student without mode or filter 5.34 / 1.48, which is worse than the teacher; with mode, no filter 4.67 / 1.32; full method 4.28 / 1.28. Naive self-training hurts, so mode-based pseudo-labels plus filtering are essential — [arXiv 2406.00474](https://arxiv.org/html/2406.00474v1)
- **Failure case:** the method fails when the teacher is near random, e.g. KITTI→Ford transfer. Supervised fine-tuning on noisy GT (about 2.5 m offsets) did worse than the weakly supervised method — [arXiv 2406.00474](https://arxiv.org/html/2406.00474v1)
- **GeoDistill (Tong et al., ICCV 2025):** a weakly supervised teacher-student method with FoV masking plus an orientation network that needs no precise position GT. Results: CCVPE+GeoDistill VIGOR cross 4.05 / 1.57; G2SWeakly(DINO)+GeoDistill VIGOR cross 2.68 / 1.20; KITTI cross CCVPE+GeoDistill 6.99 / 3.14. Target-domain adaptation is evaluated in its Appendix D. Code: github.com/tongshw/GeoDistill — [GeoDistill](https://arxiv.org/html/2507.10935v1), [ICCV paper](https://openaccess.thecvf.com/content/ICCV2025/html/Tong_GeoDistill_Geometry-Guided_Self-Distillation_for_Weakly_Supervised_Cross-View_Localization_ICCV_2025_paper.html)
- **G2SWeakly (Shi et al., ECCV 2024):** weakly supervised ground-to-satellite registration using only noisy GPS-level labels. Note that it is poor on KITTI (cross 12.54 / 10.56 m with VGG) but good on VIGOR — [GeoDistill](https://arxiv.org/html/2507.10935v1)
- **Retrieval, unsupervised:**
  - "Unleashing Unlabeled Data" (Li, Qian, Xia, arXiv 2403.14198): cross-view projection for initial pseudo-labels, then re-ranking under a unique-scene assumption — [arXiv 2403.14198](https://arxiv.org/html/2403.14198v1)
  - UniABG (arXiv 2511.12054): adversarial view bridging plus graph correspondence to filter noisy pseudo-labels — [UniABG](https://arxiv.org/html/2511.12054v1)
  - Coarse-to-fine cluster-contrastive pseudo-labelling (AAAI-25) — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/32865/35020)

### Inferences
- The Xia et al. recipe maps directly onto the lunar setting. If unlabelled test-map panoramas are available (the competition gives test panoramas, and the localisation prior is the whole map), the recipe is:
  1. Run the trained model on the test panoramas.
  2. Take confident argmax modes, ranked by match margin.
  3. Filter by teacher/auxiliary-student agreement, or by agreement under augmentation (FoV/sector masking, sun-direction perturbation).
  4. Fine-tune only the light heads on the test map.

  Caveat: this only works if the teacher is clearly better than random on the new map. The KITTI→Ford failure is the warning. A large, unconstrained search area (the whole map) makes the prior much weaker than the ±20 m priors in these papers, so the confident-subset selection is critical.
- A lighter, label-free alternative is to recompute map-feature normalisation or BatchNorm statistics on the test map, a TTA-style step. I found no cross-view paper evaluating this.

### Gaps
- I found no published online test-time adaptation (TENT-style) for metric cross-view localisation; Xia et al. report that entropy minimisation alone fails.
- I found no adaptation results under a whole-map (very weak) prior; all fine-grained adaptation papers assume a GNSS-level prior.
