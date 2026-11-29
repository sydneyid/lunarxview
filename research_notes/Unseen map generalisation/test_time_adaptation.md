# Test-time adaptation, per-domain normalisation and robust self-training for localisation on an unseen, unlabelled map

Problem context: frozen DINOv2 features, PCA-whitened with training-map statistics, plus light trainable heads. Panorama is matched to a dense 5 m/px orthographic map. One labelled training map. The test map has 10k unlabelled panoramas available at inference. On the test map, the best vs second-best margin is ~3x lower than on validation and predictions collapse onto a few regions. On the training map the top-25% margin predictions were 100% correct.

Source note: items marked **[fetched]** were read in this session (abstract, HTML full text or search snippet). Items marked **[prior knowledge, not re-fetched]** are well-known papers cited from background knowledge. Their links are the canonical arXiv pages, but the report writer should treat any numbers on them as unverified in this session.

## 1. AdaBN, per-domain statistics re-estimation, re-whitening / PCA refitting, standardising frozen foundation-model features

### Takeaway
Re-estimating normalisation statistics on the target domain is the cheapest and most reliable label-free adaptation. It is the base layer of almost every TTA method (TENT starts from it). Most of the evidence is from classification and from networks with BatchNorm. For regression and dense outputs, the main pitfall is that naive full-dimensional alignment can hurt. Alignment should be restricted to the output-relevant subspace. In this setup the direct analogue is to refit the mean, and possibly the whitening, of the DINOv2 PCA on test-map features: separately for panorama features and map features, done per map. Whether to re-fit the PCA basis or only re-centre and re-scale in the training basis is an empirical question to validate on a held-out map region.

### Cited Findings
- TENT "estimates normalization statistics and optimizes channel-wise affine transformations" per batch. It reports reduced error on corrupted ImageNet and CIFAR-10/100, a then state-of-the-art ImageNet-C error, and results on SVHN to MNIST/MNIST-M/USPS, GTA to Cityscapes segmentation and VisDA-C, all from one epoch of test-time optimisation **[fetched abstract]**. The abstract gives no numbers. — [Wang et al., TENT, ICLR 2021](https://arxiv.org/abs/2006.10726)
- AdaBN, which replaces BN statistics with target-domain statistics and needs no training, is the original form of this idea **[prior knowledge, not re-fetched]**. — [Li et al., AdaBN, 2016](https://arxiv.org/abs/1603.04779)
- For regression, Adachi et al. argue that feature-alignment TTA designed for classification is "ineffective or even worse for regression." Their reason is that regression features lie in a small subspace and many raw dimensions contribute little to the output. Their Significant-subspace Alignment (SSA) does three things: detects the output-relevant subspace, aligns source and target feature statistics only within it, and weights dimensions by output significance. In their tables naive alignment "sometimes diverged" while SSA improved R² in most cases **[fetched abstract + search snippet; per-dataset R² not retrieved]**. — [Adachi et al., ICLR 2025](https://arxiv.org/abs/2410.03263); [slides](https://iclr.cc/media/iclr-2025/Slides/29596.pdf)
- A 2026 follow-up (SATTS) extends alignment-based TTA to high-dimensional simulation surrogates using D-optimal statistics and source-knowledge preservation, updating only the representation learner and keeping the predictor fixed **[fetched snippet]**. — [arXiv 2602.15820](https://arxiv.org/pdf/2602.15820)
- SAR finds that GroupNorm and LayerNorm are more stable than BatchNorm under mixed shifts, small batches and imbalanced labels. BN-statistic re-estimation is fragile when the test batch is not i.i.d. or class-balanced **[fetched snippet]**. — [Niu et al., SAR, ICLR 2023](https://arxiv.org/abs/2302.12400)
- TTAB identifies three pitfalls. Choosing TTA hyperparameters is hard "even given the labels of test examples" because of batch dependency in online adaptation. TTA effectiveness depends strongly on the base model. Augmentation practices that are good for OOD generalisation can have adverse effects on TTA **[fetched snippet]**. — [Zhao et al., On Pitfalls of TTA, ICML 2023](https://proceedings.mlr.press/v202/zhao23d.html)
- A 2026 anomaly-detection paper using frozen DINOv2 patch features notes that benign acquisition changes enlarge feature distances, so domain variation is confounded with the signal of interest. Distance-based matching on frozen DINOv2 is sensitive to such shifts **[fetched snippet]**. — [ShiftSplit-AD, arXiv 2608.27610](https://arxiv.org/pdf/2608.27610)
- SINDER documents "singular defects" in DINOv2 features: a few dominant directions or high-norm tokens. These dominate un-normalised statistics **[fetched title/snippet only]**. — [SINDER, arXiv 2407.16826](https://arxiv.org/pdf/2407.16826)
- I found no paper that directly measures re-fitting PCA-whitening on target data for frozen DINOv2 features in a matching or localisation task (see Gaps).

### Inferences
- Applied here: whitening fitted on the training map is centred on training-map feature statistics. If the test map has different albedo, crater density or illumination, its features are off-centre in that basis. Cosine similarity then becomes dominated by a shared offset direction, which makes all locations look alike (low margin) and favours a few "hub" locations (collapse). Re-centring and re-scaling per map, and per modality (panorama vs map), is the AdaBN analogue. It costs nothing and is the first thing to try.
- Fitting the panorama-side statistics on all 10k test panoramas and the map-side statistics on all test-map tiles is legitimate transductive use of the unlabelled test data.
- Following SSA: if the trainable heads only use a subspace, refitting the full PCA basis on test data can rotate output-irrelevant variance into the top components and hurt. Safer variants, in increasing risk: (a) mean-only re-centring; (b) mean plus per-dimension variance in the training basis; (c) full re-whitening in the training basis; (d) re-fitting the basis. Check each with a proxy, for example the margin distribution or top-k peak diversity on the test map, and the accuracy drop on a held-out training-map region with synthetic shifts.
- Because TTAB shows hyperparameter selection is unreliable without labels, prefer adaptation options with almost no hyperparameters (statistics re-estimation) over gradient-based TTA.

### Gaps
- No direct evidence found for PCA re-whitening of frozen ViT/DINOv2 features in dense matching or retrieval under domain shift. The per-dataset R² numbers for SSA were not retrieved.
- No source found that quantifies AdaBN-style gains specifically for cross-view geolocalisation.

## 2. TTA methods (TENT, MEMO, CoTTA, EATA, SAR, ...) and whether they apply to dense matching / regression

### Takeaway
The headline TTA methods are almost entirely designed and evaluated for classification, and nearly all rely on entropy minimisation over a fixed label set. Their main failure mode is collapse to a trivial solution that predicts one class, which mirrors the reported "predictions collapse onto a few regions." For matching or localisation, the softmax over map locations can be treated as the "class" distribution. Entropy minimisation on it is then risky without the safeguards SAR and EATA add: entropy filtering, sharpness-aware updates and reset on collapse. Dense-correspondence TTA (stereo, flow) instead uses self-supervised geometric or photometric consistency losses and has had mixed results.

### Cited Findings
- SAR, the canonical study of collapse **[fetched snippet]**. — [Niu et al., ICLR 2023](https://arxiv.org/abs/2302.12400); [code](https://github.com/mr-eggplant/sar); [extended 2025 version](https://arxiv.org/html/2509.04977v1)
  - A small set of noisy test samples with large gradient norms drives the model to "collapsed trivial solutions" that predict one class for all samples.
  - Fix 1: filter samples by entropy as a proxy for gradient norm. The threshold is easy to set because entropy is bounded by log(#classes).
  - Fix 2: minimise entropy and its sharpness, which pushes towards flat minima.
  - Fix 3: reset model weights when a moving average of entropy drops below a small threshold, because collapsed models have very low entropy.
- EATA selects reliable, non-redundant samples by entropy and adds a Fisher-weighted anti-forgetting regulariser. It is the baseline SAR builds on **[repo confirms EATA as baseline; method details from prior knowledge, not re-fetched]**. — [Niu et al., EATA, ICML 2022](https://arxiv.org/abs/2204.02610)
- MEMO minimises the entropy of the prediction averaged over augmentations of a single test sample. It is episodic, needs no batch and resets per sample **[prior knowledge, not re-fetched]**. — [Zhang et al., MEMO, NeurIPS 2022](https://arxiv.org/abs/2110.09506)
- CoTTA for continual TTA combines an EMA (mean-teacher) model, augmentation-averaged pseudo-labels and stochastic restoration of a fraction of weights to the source values, to avoid error accumulation **[prior knowledge, not re-fetched]**. — [Wang et al., CoTTA, CVPR 2022](https://arxiv.org/abs/2203.13591)
- TTA for regression: entropy minimisation does not apply. SSA uses feature-statistic alignment instead and reports that naive alignment can diverge (see Q1) **[fetched]**. — [Adachi et al., ICLR 2025](https://arxiv.org/abs/2410.03263)
- Dense correspondence: Deep Matching Prior performs per-pair test-time optimisation for dense correspondence. It notes that prior self-supervised test-time adaptation attempts for correspondence (CRW, RANSAC-Flow) had limited success **[fetched snippet]**. — [Hong & Kim, DMP, arXiv 2106.03090](https://arxiv.org/pdf/2106.03090)
- Stereo: MADNet adapts deep stereo online in real time using self-supervised photometric losses **[fetched title/snippet]**. — [Tonioni et al., Real-time self-adaptive deep stereo](https://arxiv.org/pdf/1810.05424)
- Optical flow: TTA-MV adapts flow at test time with a self-supervised task built from compressed-video motion vectors **[fetched snippet]**. — [TTA for Optical Flow using Motion Vectors, IEEE TIP 2023](https://doi.org/10.1109/tip.2023.3309108)
- Scene flow: output fine-tuning was reported as about two orders of magnitude faster than parameter fine-tuning for self-supervised test-time domain adaptation **[fetched snippet]**. — [Chen et al., Consistency Guided Scene Flow, arXiv 2006.11242](https://arxiv.org/pdf/2006.11242)
- TTAB: oracle hyperparameter selection was used in earlier benchmarks. A realistic-evaluation follow-up reports that earlier conclusions do not hold at higher adaptation difficulty and can "result in degenerated solutions" **[fetched snippet]**. — [Zhao et al., ICML 2023](https://proceedings.mlr.press/v202/zhao23d.html); [Realistic Evaluation of TTA, arXiv 2407.14231](https://arxiv.org/pdf/2407.14231)

### Inferences
- Applied here: treating the location heatmap softmax as a "class" distribution and running TENT-style entropy minimisation on the light heads would sharpen whatever the model already believes. With low margins and existing collapse, that is the classic SAR failure: it amplifies the hub regions. If entropy-based TTA is used at all, it needs entropy or margin filtering, a reset trigger and, most importantly, an anti-collapse marginal constraint (see Q4).
- The evidence base for entropy TTA is classification-only (ImageNet-C, CIFAR-C) plus a little segmentation. None of the fetched sources evaluates TENT, EATA, SAR, MEMO or CoTTA on retrieval, geolocalisation or dense matching.
- MEMO's augmentation-marginal idea translates naturally to the N-S mirror augmentation and to small panorama yaw jitter. Averaging heatmaps over augmentations as a test-time ensemble is safe without any gradient update.
- With frozen DINOv2 there are no BN layers to adapt, so "TTA" reduces to (a) statistics re-estimation of the PCA/whitening (Q1), or (b) updating the light heads with self-training (Q3). (b) is better supported for localisation by the cross-view evidence below.

### Gaps
- No TENT/EATA/SAR/CoTTA numbers were retrieved in this session. No study found applies them to cross-view geolocalisation or to heatmap-regression localisation.

## 3. Self-training / pseudo-labelling under domain shift: confidence selection, balancing, curriculum, mean teacher, augmentation consistency, confirmation bias; geolocalisation uses

### Takeaway
Self-training is the best-evidenced label-free adaptation for cross-view localisation. Two papers give concrete recipes and numbers.
- Xia et al. 2024: a teacher's mode-based pseudo-labels plus outlier filtering by teacher-student disagreement, keeping the most consistent 70–80%. Mean error drops 12–20% on VIGOR cross-area and 3–13% on KITTI.
- Li et al. CVPR 2024: mutual-nearest-neighbour pairing plus a top1-top2 margin threshold plus a curriculum that lowers the threshold. This reaches near-supervised R@1 with 0% labels.
Both ablations show that removing the filtering or curriculum components produces large drops. Naive self-training can be worse than the teacher. Class or region balancing is what prevents collapse in segmentation UDA.

### Cited Findings
- **Xia, Shi, Li, Kooij, "Adapting Fine-Grained Cross-View Localization to Areas without Fine Ground Truth" (arXiv 2406.00474, 2024) [fetched full HTML]** — [arXiv](https://arxiv.org/html/2406.00474)
  - Setup: knowledge self-distillation. A pre-trained teacher's predictions supervise a student copy on target-area images. Only noisy target locations (tens of metres) are assumed, not accurate GT.
  - Pseudo-GT: the mode (argmax) of the teacher's finest heatmap, with Gaussian label smoothing σ = 4 px (chosen from {1, 4, 8, 12, 20, one-hot}). Supervision is applied only to coarse levels (K′ = 2 or 3).
  - Outlier filtering: train an auxiliary student on all pseudo-labels, compute the L2 distance between the teacher's and auxiliary student's predictions, and keep the top T% most consistent samples (T = 80% CCVPE, 70% GGCVT). Keeping too little data risks overfitting.
  - VIGOR cross-area mean/median error (m):
    - CCVPE, known orientation: 4.38/1.76 to 3.85/1.57 (−12%/−11%).
    - CCVPE, unknown orientation: 5.35/1.97 to 4.27/1.67 (−20%/−15%).
    - GGCVT: 5.19/1.39 to 4.34/1.32 (−16%/−5%).
    - Supervised oracles: 2.31 (CCVPE) and 2.91 (GGCVT) mean. Self-training closes roughly a quarter to a third of the gap.
  - KITTI cross-area: 3–13% mean-error reductions (e.g. GGCVT lateral 2.19 to 1.90 m).
  - Ablation (GGCVT, mean/median):
    - Teacher: 5.16/1.40.
    - Naive self-training with no mode and no filtering: 5.34/1.48, i.e. worse than the teacher, which is confirmation bias in action.
    - Mode only: 4.67/1.32.
    - Full method: 4.28/1.28.
  - Entropy-based uncertainty filtering was worse than the disagreement filter (CCVPE 4.17 vs 3.85; GGCVT 4.52 vs 4.34).
- **Li, Qian, Xia, "Unleashing Unlabeled Data: A Paradigm for Cross-View Geo-Localization" (CVPR 2024) [fetched full HTML]** — [arXiv 2403.14198](https://arxiv.org/html/2403.14198v1)
  - Pipeline: BEV projection plus CycleGAN "fake satellite" cold start, then intra- and cross-view contrastive learning. Then Adaptive-Mutual-Matching:
    - (i) a pair is kept only if each image is the other's top-1 (mutual NN);
    - (ii) it is kept only if the top1–top2 similarity gap exceeds a threshold (0.05 CVUSA, 0.025 CVACT, 0.035 VIGOR);
    - (iii) curriculum: start with a high threshold and lower it over iterations, with label smoothing for noise.
  - Unsupervised R@1 (0% labels): CVUSA 92.56 (base) / 87.90 (small), CVACT val 84.58 / 82.96, CVACT test 60.53 / 58.85. Supervised Sample4Geo: 97.83 / 87.49 / 60.57.
  - Pseudo-label precision: mutual matching raised correct pairs from 11% to 25% (CVUSA) and 30% to 53% (CVACT). The margin threshold raised them further to 65% (CVUSA) and 80% (CVACT).
  - Ablation of final R@1 (CVUSA/CVACT): without mutual matching 14.40/61.90; without threshold 36.52/82.46; without curriculum 32.56/63.14; full 87.90/82.96.
  - The cold start alone gave only 17.96 R@1 on CVUSA, yet self-training lifted that to 87.90.
- **Li, Xu, Yang, Yu, Xia, "Learning Cross-view Visual Geo-localization without Ground Truth" (arXiv 2403.12702, 2024) [fetched snippet]** — [arXiv](https://arxiv.org/abs/2403.12702v1)
  - Method: a self-supervised framework that trains a learnable adapter on a *frozen foundation model* with no GT pairs. This is architecturally the closest match to frozen DINOv2 plus light heads.
  - Results claimed: drone-to-satellite performance "on par with supervised methods," and gains for task-specific pre-trained models on new cities, including ground-to-satellite.
  - Numbers and the exact pseudo-labelling mechanism were not retrieved.
- Further 2025–2026 cross-view UDA / pseudo-label papers **[fetched snippets only]**:
  - PPLR (Remote Sensing 2026): progressive pseudo-label filtering with reciprocal-neighbourhood retrieval, using a cold start followed by alternating pseudo-labelling and retraining. It reports CVUSA R@1 96.30 with 0% paired GT. — [MDPI](https://doi.org/10.3390/rs18162714)
  - STEAM (2026): self-training with "elastic matching and adaptive purification." It uses no generation warm-up or clustering, and its label repository discards outdated pseudo-labels. — [arXiv 2607.09057](https://arxiv.org/pdf/2607.09057)
  - Multi-teacher knowledge distillation for cross-view localisation domain adaptation (ACM 2026): heterogeneous teachers produce target pseudo-GT. — [ACM](https://dl.acm.org/doi/10.1145/3820050)
  - Coarse-to-fine matching and alignment for unsupervised cross-view geolocalisation with cluster-based contrastive pseudo-labels. — [AAAI 2025](https://ojs.aaai.org/index.php/AAAI/article/view/32865)
  - Drone-view geolocalisation from limited labels to open domains, which notes that "feature confusion" produces inaccurate pseudo-labels. — [arXiv 2503.07520](https://arxiv.org/html/2503.07520)
- Class balancing against collapse (segmentation UDA) **[fetched snippets]**:
  - Naive pseudo-labelling collapses onto easy classes. Class-balanced pseudo-label sampling is the standard fix.
  - DAFormer's Rare Class Sampling "improves the quality of pseudo-labels and reduces the confirmation bias."
  - On GTA to Cityscapes: DACS 52.1 vs DAFormer 68.3 mIoU, with the largest gains on rare classes (train 16 to 65 IoU).
  - DACS mixes cross-domain samples rather than discarding wrong pseudo-labels.
  - — [DAFormer, arXiv 2111.14887](https://arxiv.org/abs/2111.14887); [code/table](https://github.com/lhoyer/DAFormer); [DACS, arXiv 2007.08702](https://arxiv.org/pdf/2007.08702v2.pdf)
- Mean teacher (EMA teacher, consistency between student and teacher under different augmentations) and the "confirmation bias" analysis of pseudo-labelling (mixup plus a minimum number of labelled samples per batch) are the standard references **[prior knowledge, not re-fetched]**. — [Tarvainen & Valpola, Mean Teacher, 2017](https://arxiv.org/abs/1703.01780); [Arazo et al., Pseudo-labeling and confirmation bias, 2019](https://arxiv.org/abs/1908.02983)

### Inferences
- The project's own observation (top-25% margin predictions 100% correct on the training map) is exactly the signal both cross-view papers exploit: a top1–top2 margin threshold (Li et al.) and prediction stability (Xia et al.). The test-map margin is 3x lower, so the threshold should be set as a quantile on the test-map margin distribution, not an absolute value carried over from validation, with a curriculum that relaxes it over rounds.
- Selection by margin alone will reproduce the collapse, because the confident predictions are probably concentrated in the hub regions. Add region balancing, the analogue of rare-class sampling: bin pseudo-labels into a spatial grid over the test map and cap the number per cell, or sample cells uniformly.
- Agreement filters that apply directly to this model:
  - (a) N-S mirror agreement: the prediction on the mirrored panorama vs mirrored map should map to the same location;
  - (b) teacher vs auxiliary-student agreement, as in Xia et al.;
  - (c) mutual-NN-style cycle consistency, i.e. the predicted map location's descriptor retrieves this panorama among the 10k test panoramas.
  - Xia et al. show the disagreement filter beats entropy filtering. This suggests consistency-based filters beat raw confidence.
- Use the mode with Gaussian smoothing (σ of a few pixels) rather than the full soft heatmap as the target, and an EMA teacher, to avoid self-reinforcing diffuse or biased heatmaps.
- Expect modest gains (Xia et al.: 12–20% mean-error reduction, about 25–35% of the oracle gap) unless the base model's top-confidence set is genuinely accurate on the test map. Li et al.'s large jump came from a very weak starting point under in-domain conditions.
- To check for confirmation bias, measure on the training map with labels hidden: run the full pseudo-label loop on a held-out area and verify that accuracy rises across rounds.

### Gaps
- No geolocalisation self-training paper reports the effect of explicit spatial or region balancing. That piece is borrowed from segmentation UDA.
- Mean-teacher vs hard-teacher comparisons specifically for cross-view localisation were not found.
- The numbers for 2403.12702, PPLR, STEAM and the ACM multi-teacher paper were not retrieved beyond snippets (PPLR CVUSA 96.30 R@1 only).

## 4. Transductive inference over all unlabelled test queries: uniqueness constraints, optimal transport / Sinkhorn, hubness reduction

### Takeaway
There is good evidence that using the whole query set jointly helps retrieval and classification. Three mechanisms recur: mutual-NN constraints, marginal balancing via inverted softmax / Sinkhorn, and query-bank normalisation against hubness. In cross-view geolocalisation, mutual matching was the single most important ingredient for pseudo-label quality (11% to 25% correct pairs). Removing it collapsed final R@1 from 87.9 to 14.4 on CVUSA. "Many queries map to the same few locations" is the textbook hubness symptom, and inverted-softmax / Sinkhorn normalisation over the 10k test panoramas × map locations directly targets it. Caveat: most OT/transductive gains are reported for classification (CLIP zero-shot) or cross-modal retrieval, not dense localisation. Unlike paired retrieval benchmarks, test panoramas may legitimately share or overlap locations, so constraints should be soft (entropic or unbalanced OT), not strict one-to-one.

### Cited Findings
- Mutual nearest-neighbour uniqueness as pseudo-label selection in cross-view geolocalisation is based on the assumption that a ground/satellite pair is a unique scene. Without mutual matching, final unsupervised R@1 fell from 87.90 to 14.40 (CVUSA) and from 82.96 to 61.90 (CVACT) **[fetched]**. — [Li et al., CVPR 2024](https://arxiv.org/html/2403.14198v1)
- QB-Norm: joint embeddings "suffer significantly from the hubness problem," where a few gallery items are nearest neighbours of many queries. Query-bank normalisation with Dynamic Inverted Softmax improves retrieval with no retraining **[fetched snippet; numbers not retrieved]**. — [Bogolin et al., QB-Norm, arXiv 2112.12777](https://arxiv.org/abs/2112.12777v1)
- DBNorm uses both query and gallery banks (dual inverted softmax) and claims state-of-the-art results on eight cross-modal retrieval benchmarks **[fetched snippet]**. — [Wang et al., Balance Act, arXiv 2310.11612](https://arxiv.org/html/2310.11612v1)
- Dual Bank Sinkhorn Normalization (2025) shows inverted softmax balances target retrieval probabilities. It extends this with Sinkhorn to also balance query probabilities. It also notes that using a query bank whose distribution differs from the test queries gives suboptimal hubness estimates, which argues for using the actual test queries **[fetched snippet]**. — [Pan et al., arXiv 2508.02538](https://arxiv.org/html/2508.02538v1)
- Transductive OT for zero-shot classification: OTFusion reports about +10% average over CLIP across 11 zero-shot benchmarks. TransCLIP reports transductive gains over inductive zero- and few-shot CLIP. CLIP-OT casts test-time label assignment as Sinkhorn OT with text anchors. IOTA uses unbalanced OT with soft marginals **[fetched snippets; classification-only]**. — [OTFusion, arXiv 2506.13723](https://arxiv.org/abs/2506.13723); [TransCLIP, arXiv 2406.01837](https://web3.arxiv.org/pdf/2406.01837); [CLIP-OT, arXiv 2411.17002](https://arxiv.org/html/2411.17002v3)
- Sinkhorn has also been used inside cross-view geolocalisation for feature alignment rather than assignment: CVFT transports ground features toward the aerial layout, and S3Geo uses OT soft correspondences because one-to-one alignment is unreliable under viewpoint change. SALAD uses Sinkhorn for aggregation with a dustbin in VPR **[fetched snippets]**. — [Shi et al., CVFT, AAAI 2020](https://arxiv.org/pdf/1907.05021); [S3Geo, arXiv 2610.11608](https://arxiv.org/pdf/2610.11608); [SALAD, arXiv 2311.15937](https://arxiv.org/pdf/2311.15937)
- Sinkhorn-Knopp equipartition is the standard anti-collapse device in self-labelling. SwAV and SeLa force the batch's soft assignments to be spread evenly across prototypes **[prior knowledge, not re-fetched]**. — [Caron et al., SwAV, 2020](https://arxiv.org/abs/2006.09882); [Asano et al., SeLa, 2019](https://arxiv.org/abs/1911.05371)
- CSLS (cross-domain similarity local scaling) subtracts each item's mean similarity to its k nearest cross-domain neighbours to penalise hubs. It was introduced for bilingual word-embedding retrieval **[prior knowledge, not re-fetched]**. — [Conneau et al., Word Translation without Parallel Data, 2017](https://arxiv.org/abs/1710.04087)

### Inferences
- Concrete recipe for this problem. Build the score matrix S (10k test panoramas × coarse map cells, e.g. top-K per query to keep it sparse). Apply one of:
  - (a) CSLS / inverted softmax: divide or subtract each map cell's mean score over all test queries. This penalises hub cells. It is cheap and nearly hyperparameter-free.
  - (b) Entropic OT / Sinkhorn: the row marginal is uniform over queries, and the column marginal is roughly the expected spatial density of queries. That density is uniform over the valid area if panoramas are sampled uniformly. Use unbalanced or relaxed column constraints, because many panoramas can legitimately fall in one cell.
- Then take per-query argmax or use the OT plan as soft pseudo-labels for Q3.
- The column prior is a real assumption. If the test panoramas are generated uniformly over the test map, as in the training map's distribution (verify from training-set coordinates), a uniform prior is justified. If not, the prior should be estimated from the training map's position histogram.
- Uniqueness should be enforced at the resolution at which panoramas differ. With 10k queries on a map of N cells, mutual-NN at cell level is too strict if density exceeds one query per cell. Use a k-reciprocal or capacity-constrained version instead.
- Transductive rebalancing also works as a diagnostic. If OT rebalancing changes the argmax for most queries, the original predictions were hub-driven. If the rebalanced high-margin set shows mirror agreement, it is a good pseudo-label seed.
- Query-side consistency is another option: panoramas that are near-duplicates in descriptor space should map to nearby locations. A kNN graph over test queries can smooth the heatmaps (label propagation). This is a speculative extension; no source found applies it to geolocalisation.

### Gaps
- No paper found that applies Sinkhorn/OT assignment over the whole test query set for cross-view geolocalisation or dense map localisation. Effect sizes for QB-Norm, DBNorm and DBSN were not retrieved. CSLS was not verified in this session.

## 5. Unsupervised domain adaptation specifically for cross-view geolocalisation (2021–2026)

### Takeaway
Since 2024 there has been an active line of label-free cross-view geolocalisation work. All of it converges on cold-start alignment, then iteratively filtered pseudo-labels using mutual matching, margin thresholds or teacher-student consistency, with curriculum and noise-robust losses. The best methods approach supervised R@1 on CVUSA/CVACT with 0% paired labels. Fine-grained metric localisation gains are smaller (12–20% mean-error reduction cross-area). None of this work is on planetary or lunar terrain.

### Cited Findings
- Li, Qian, Xia (CVPR 2024): 0%-label R@1 92.56 CVUSA / 84.58 CVACT-val vs supervised Sample4Geo 97.83 / 87.49 (details in Q3/Q4) **[fetched]**. — [arXiv 2403.14198](https://arxiv.org/html/2403.14198v1)
- Xia et al. (2024): fine-grained cross-view localisation adapted to new areas by self-distillation. VIGOR cross-area mean error −12% to −20%, KITTI −3% to −13% (details in Q3) **[fetched]**. — [arXiv 2406.00474](https://arxiv.org/html/2406.00474)
- Li, Xu, Yang, Yu, Xia (2024): frozen foundation model plus learnable adapter, self-supervised without GT, "on par with supervised" for drone-to-satellite, plus cross-city improvement for ground-to-satellite **[fetched snippet]**. — [arXiv 2403.12702](https://arxiv.org/abs/2403.12702v1)
- PPLR (Remote Sensing 2026): progressive pseudo-label filtering with reciprocal neighbourhoods. CVUSA R@1 96.30 with 0% paired GT **[fetched snippet]**. — [MDPI](https://doi.org/10.3390/rs18162714)
- STEAM (arXiv 2607.09057, 2026): stable self-training with elastic matching and adaptive purification. It uses a pseudo-label repository that discards outdated labels **[fetched snippet]**. — [arXiv](https://arxiv.org/pdf/2607.09057)
- Multi-teacher knowledge distillation for cross-view localisation domain adaptation (ACM 2026) **[fetched snippet]**. — [ACM](https://dl.acm.org/doi/10.1145/3820050)
- Coarse-to-fine matching and alignment for unsupervised cross-view geolocalisation (AAAI 2025): cluster-based contrastive pseudo-labels **[fetched snippet]**. — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/32865)
- Drone-view geolocalisation from limited labels to open domains (arXiv 2503.07520) **[fetched snippet]**. — [arXiv](https://arxiv.org/html/2503.07520)
- ConGeo (2024) targets robustness to ground-view variations (FoV, orientation) rather than UDA. It is relevant as an augmentation-consistency approach **[fetched title only]**. — [arXiv 2403.13965](https://arxiv.org/pdf/2403.13965)

### Inferences
- The lunar setting differs from these benchmarks in three ways that favour transductive and self-training approaches. (1) The target is a single contiguous map, so pseudo-labels have spatial structure and can be region-balanced. (2) All 10k queries are available at once, so mutual-matching and OT constraints can be applied globally. (3) Rendered imagery has no seasonal or semantic gap, so the shift is mostly in terrain statistics and illumination, which favours statistics re-estimation (Q1) as a strong first step.
- A suggested order of experiments, cheapest and safest first:
  1. Per-map, per-modality re-centring and re-whitening of the DINOv2 PCA.
  2. Hubness correction (CSLS / inverted softmax) over the 10k test queries.
  3. Sinkhorn-balanced assignment with a spatial prior.
  4. Margin-quantile + mirror-agreement + region-capped pseudo-labels, then EMA-teacher self-training of the light heads with a curriculum.
  5. Optionally, Xia-style auxiliary-student disagreement filtering.
- Avoid unfiltered entropy-minimisation TTA.

### Gaps
- No lunar, planetary or rendered-terrain cross-view UDA papers were found. No 2025–2026 numbers were retrieved for STEAM, the ACM multi-teacher paper, the AAAI coarse-to-fine paper or 2403.12702 beyond abstracts.
- The CVPR 2024 paper reports no unsupervised VIGOR result, which is the closest benchmark to dense metric localisation.
