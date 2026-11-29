# Hubness and false-match "attractor" locations in retrieval and dense correlation localisation

Framing used throughout: each map position is a gallery item, and each panorama's BEV template is a query. In this framing the observed collapse (68% of 10,000 predictions in 2 of 10 S-N bands; 492 positions each picked by 3+ panoramas, the largest by 21) is a textbook skewed k-occurrence distribution, which is how hubness is defined. Margins are low, so a per-location offset of a few hundredths in the score could change the argmax. That makes inference-time score calibration a cheap first thing to try.

## 1. Hubness in high-dimensional NN search and hubness-reduction methods (CSLS, mutual proximity, local scaling, inverted softmax, centring) with reported gains

### Takeaway
Hubness happens when the k-occurrence distribution becomes skewed, so a few points sit near the "centre" of the data, or of a density gradient, and become everyone's nearest neighbour. Methods that rescale each gallery item's score by how similar it is to other queries consistently cut hubness and raise top-1 accuracy, typically by +3 to +8 R@1 points in retrieval, with no retraining. Of these, CSLS, inverted softmax and NNN-style bias subtraction are the simplest.

### Cited Findings
- Radovanović, Nanopoulos & Ivanović (JMLR 11, 2010, pp. 2487–2531) define hubness as a dimensionality-curse effect on the distribution of k-occurrences (how often a point appears in others' k-NN lists). They show this distribution becomes considerably skewed as dimensionality grows, which creates hubs: points with very high k-occurrence — [JMLR](https://jmlr.org/papers/v11/radovanovic10a.html)
- Secondary sources: hubness depends on intrinsic, not embedding, dimension. Points near the sample mean, or near the means of mixture components, tend to become hubs ("spatial centrality"), while antihubs sit far from the centres. A dissenting paper attributes hubness to a boundary or density-gradient effect — [search summary of citing works; primary: JMLR PDF](https://jmlr2020.csail.mit.edu/papers/volume11/radovanovic10a/radovanovic10a.pdf). (I only read the citing summaries, not the full original text.)
- Schnitzer et al. (JMLR 13, 2012) introduced **mutual proximity (MP)**, which turns distances into "probability that x is a NN of y and y is a NN of x". They report that both local scaling and global scaling (MP) significantly decrease hubness and raise k-NN classification accuracy — [JMLR](https://www.jmlr.org/beta/papers/v13/schnitzer12a.html)
- Feldbauer & Flexer (Knowledge and Information Systems, 2019) ran a large-scale comparison of unsupervised hubness-reduction methods. Scaling methods (local scaling/NICDM, MP) and density-gradient-flattening methods improved hubness and k-NN accuracy consistently across domains. **Centring only helped under specific settings** — [Springer](https://link.springer.com/10.1007/s10115-018-1205-y)
- Sentence-BERT study (2023): MP still leaves some large hubs, so a single method may not remove every hub — [arXiv 2311.18364](https://arxiv.org/pdf/2311.18364)
- **CSLS** (Conneau et al., ICLR 2018): CSLS(x,y) = 2cos(x,y) − r_T(x) − r_S(y), where r_S(y) is the mean cosine of gallery item y to its K nearest queries and K = 10 (results "barely change" for K = 5 or 50). There are no tuned hyperparameters — [ar5iv 1710.04087](https://ar5iv.labs.arxiv.org/html/1710.04087)
- CSLS P@1 vs plain NN (Procrustes, fastText): en-es 77.4→81.4, en-fr 74.9→81.1, en-de 68.4→73.5, en-ru 47.0→51.7, en-zh 40.6→42.7, en-eo 22.1→29.3. **Inverted softmax (ISF)** gave similar gains (en-es 81.1, en-de 71.1). ISF beat CSLS on ru-en, zh-en and eo-en, but on en-zh it fell below plain NN (35.7 vs 40.6) — [ar5iv 1710.04087](https://ar5iv.labs.arxiv.org/html/1710.04087)
- Inverted softmax (Smith et al. 2017, as restated in QB-Norm): η_q(j) = exp(β·s_q(j)) / Σ_i exp(β·s(b_i, g_j)), i.e. each gallery item's score is normalised by its softmax mass over a bank of queries. β is an inverse temperature — [QB-Norm, arXiv 2112.12777](https://arxiv.org/abs/2112.12777)
- Pan et al. (ACM MM 2025) show that inverted softmax is a special case of balancing per-target retrieval probability: it injects a target-specific hubness scalar, the LogSumExp of the target's similarities over the query set — [arXiv 2508.02538](https://arxiv.org/html/2508.02538v1)

### Inferences
- In the lunar setting, r_S(y) is a per-map-position "how much does this position respond to arbitrary panoramas" term. Positions in the two over-predicted S-N bands probably have high r_S. Subtracting it (CSLS) or dividing by its softmax mass (IS) directly targets the 492 attractor positions.
- Feldbauer & Flexer found centring unreliable, so subtracting the mean map feature alone may not be enough. Per-location scaling looks like a better first bet.

### Gaps
- I did not get exact Feldbauer & Flexer skewness or accuracy numbers (paywall redirect).
- I found no published head-to-head of CSLS vs mutual proximity on the same benchmark.

## 2. Dense-correlation analogues: per-location score calibration / location prior, query-bank normalisation (QB-Norm, DIS, DBNorm, NNN), dual softmax, Sinkhorn/OT

### Takeaway
Query-bank methods turn directly into correlation-map operations. Run M bank templates over the map once, store a per-location statistic (mean of top-k responses, or LogSumExp over the bank), and at test time subtract or divide by it. In retrieval this gives +2 to +8 R@1 points. The bank must cover the gallery, though: a far-domain or low-coverage bank can make results **worse** than no normalisation, unless a "do-no-harm" gate like Dynamic Inverted Softmax is used. Sinkhorn, which balances both rows and columns, is strongest when many test queries can be processed jointly.

### Cited Findings
- **QB-Norm** (Bogolin et al., CVPR 2022) builds a querybank B, precomputes the probe matrix P(j,i) = sim(b_i, g_j) for every gallery item j, then renormalises each test query's similarity vector with P. No retraining is needed — [arXiv 2112.12777](https://arxiv.org/abs/2112.12777); [CVPR](https://openaccess.thecvf.com/content/CVPR2022/html/Bogolin_Cross_Modal_Retrieval_With_Querybank_Normalisation_CVPR_2022_paper.html)
- QB-Norm Table 1 (MSR-VTT, TT-CE+, DIS): no bank 14.9 R@1. Training-set bank (60k) 17.3, val bank (10k) 16.6, test bank (60k) 17.5. A **bank of training queries works almost as well as test queries**, and "a few thousand random training samples" already give strong results, saturating as the bank grows — [arXiv 2112.12777](https://arxiv.org/pdf/2112.12777)
- QB-Norm Table 2 (5k-sample banks, MSR-VTT test R@1, baseline 14.9):
  - In-domain bank: GC 15.8, CSLS 16.8, IS 17.1, DIS 17.0.
  - Far-domain bank (LSMDC): CSLS 13.4, **IS 11.6 (below baseline)**, DIS 14.9.
  - "Adversarial" low-coverage bank (the queries that retrieved the fewest distinct videos): CSLS 14.4, IS 12.3, DIS 14.9.
  - The failure cause was that the bank queries retrieved only a small subset of the gallery, so they could not probe for hubs.
  - Best β ≈ 20, and performance varies smoothly with β — [arXiv 2112.12777](https://arxiv.org/pdf/2112.12777)
- **Dynamic Inverted Softmax (DIS)** first precomputes a gallery activation set A: the top-k gallery items for each bank query (i.e. suspected hubs). It applies IS only when the query's raw argmax falls in A, and otherwise keeps the raw score. The aim is to "do no harm" with a poor bank — [arXiv 2112.12777](https://arxiv.org/pdf/2112.12777)
- **DBNorm / dual inverted softmax** (Wang et al., EMNLP 2023) uses two banks, one of queries and one of gallery items, to normalise similarities at inference — [ACL Anthology](https://aclanthology.org/2023.emnlp-main.652); [arXiv 2310.11612](https://arxiv.org/pdf/2310.11612)
- **Nearest Neighbor Normalization (NNN)** (Chowdhury et al., EMNLP 2024): b(r) = α·mean of s(q_j, r) over the k reference queries most similar to candidate r, and s_D(q,r) = s(q,r) − b(r). There is no training, the biases are precomputed offline, and Faiss makes it sublinear — [arXiv 2410.24114](https://arxiv.org/html/2410.24114v1)
- NNN numbers:
  - CLIP text→image R@1: COCO 30.43→37.53 (DBNorm 37.82), Flickr30k 58.82→64.60 (DBNorm 65.26).
  - Hubness on COCO: max captions per image fell 162→48 and kurtosis 59.8→9.5.
  - k sensitivity: k=1 gives 35.47, k=16 37.36, k=128 37.77, so gains flatten after about 16.
  - Out-of-distribution reference banks preferred smaller α (0.25–0.5) and k (8–16). An in-distribution bank helps more (COCO with a Flickr bank: only 33.45).
  - Bank size barely matters: a 10% bank still gives 37.43.
  - Almost no gain for a cross-attention reranker (BLIP ITM 66.16→66.24) — [arXiv 2410.24114](https://arxiv.org/html/2410.24114v1)
- **Sinkhorn Normalization (SN) / Dual Bank SN** (Pan et al., ACM MM 2025) balance both query and target marginals with Sinkhorn-Knopp:
  - Query-aware results (test queries jointly available): CLIP4Clip on MSR-VTT R@1 43.9 → IS 48.1, DIS 48.5, SN 49.6. Zero-shot CLIP Flickr30k 58.8 → IS 66.8, SN 69.3. COCO 30.5 → IS 38.6, SN 40.8. Skewness on Flickr fell 2.24 → IS 0.50 → SN 0.07.
  - Query-agnostic results (training query bank): SN 44.5 is slightly below IS/DIS 44.8 because of the train/test query gap. DBSN, which adds a target bank, reaches 45.2 — [arXiv 2508.02538](https://arxiv.org/html/2508.02538v1)
- Dense matching: **LoFTR** offers either a SuperGlue-style OT/Sinkhorn layer or **dual-softmax**, i.e. a softmax over both dimensions of the score matrix, giving a soft mutual-nearest-neighbour probability. Dual-softmax is faster (reported around 116 vs 130 ms per 640×480 pair) — [LoFTR arXiv 2104.00680](https://arxiv.org/pdf/2104.00680); [LoFTR suppmat](https://zju3dv.github.io/loftr/files/LoFTR-suppmat.pdf)
- **SuperGlue** solves matching as a partial assignment relaxed to OT and solved with Sinkhorn, with an extra "dustbin" row and column for unmatched points — [arXiv 1911.11763](https://arxiv.org/pdf/1911.11763)
- **NeighborRetr** (2025) balances hub centrality during training for cross-modal retrieval. It is a training-time alternative — [arXiv 2503.10526](https://arxiv.org/html/2503.10526v1)

### Inferences (concrete recipes for the lunar correlation map; none tested here)
- **Location prior via NNN/CSLS (cheapest).** Correlate M bank BEV templates over the test map. The bank could be held-out training panoramas, or panoramas rendered or simulated on the test map without labels. For each map position x, compute b(x) = mean of the top-k bank responses at x (k ≈ 8–16), or the mean over all bank templates. Predict argmax_x [s_q(x) − α·b(x)], with α tuned on a validation map (start at 0.25–0.5, since the test map is out of distribution). This is the "divide or subtract each location's average response" idea, and NNN gives it published support and hyperparameter guidance.
- **Inverted softmax over the bank.** Score s_q(x)·β − logsumexp_i(β·s_{b_i}(x)). Use DIS-style gating so the correction is applied only when the raw argmax falls in the bank's hub set (e.g. the 492 positions picked 3+ times), which protects against a poor bank.
- **Transductive Sinkhorn.** If the 10,000 test panoramas can legitimately be scored together, form the 10,000 × N_positions score matrix (or a top-K sparse version) and run a few Sinkhorn iterations with a uniform position marginal. This is the setting where SN gave its largest gains (+7 to +10 R@1). Whether the challenge rules allow joint use of test queries needs checking.
- **Bank coverage is critical.** QB-Norm's failure mode (a low-coverage bank makes things worse) applies directly. Bank templates that all fall into the same two bands would reinforce the hubs rather than expose them. A useful diagnostic is to check how many distinct positions the bank's argmaxes cover.
- A dense correlation map also has spatial structure. Because hub positions cluster in bands, b(x) could be smoothed spatially, or computed per band. This is my extrapolation; I found no paper that does it for correlation-based geolocalisation.

### Gaps
- I found no paper that applies query-bank or CSLS-style per-location calibration specifically to dense template-correlation localisation (cross-view or planetary). The mapping above is my inference.
- I found no published ablation isolating the dustbin, or dual-softmax vs OT, in LoFTR's numbers.

## 3. Re-ranking and geometric verification for VPR and cross-view geolocalisation

### Takeaway
Re-ranking the top-k global candidates with a finer matcher consistently adds about 5–10 R@1 points in VPR. Learned re-rankers beat RANSAC. In cross-view localisation, repetitive or look-alike layouts are a recognised failure mode, and newer methods use multi-hypothesis search plus verification rather than a single argmax.

### Cited Findings
- **R2Former** (Zhu et al., CVPR 2023) re-ranks the top-100 candidates with a transformer that scores each candidate pair from feature correlations, attention values and xy coordinates — [arXiv 2304.03410](https://arxiv.org/pdf/2304.03410)
- R2Former on MSLS Val, top-100 re-ranked, same backbone (R@1): no re-ranking 79.3, RANSAC 84.9, RRT 81.2, CVNet 73.4 (worse than no re-ranking), R2Former 89.7. With ViT-Base: 84.9 without re-ranking, 87.0 with RANSAC, 90.0 with R2Former. Hard-negative mining during re-ranker training adds 86.6→88.4 — [arXiv 2304.03410](https://arxiv.org/pdf/2304.03410)
- R2Former, trained on MSLS and tested zero-shot (R@1, without → with re-ranking): Pitts30k 76.3→88.4, MSLS Challenge 56.2→73.0, Tokyo 24/7 45.7→72.7, R-SF 47.5→72.1, St Lucia 94.3→99.7. **Re-ranking gives its biggest gains on out-of-domain test sets**, which matches the unseen-map situation. Cost is under 22% of RANSAC re-ranking latency, with 4.79 GB memory for the 18,871-image MSLS Val — [arXiv 2304.03410](https://arxiv.org/pdf/2304.03410)
- **CCVPE** (fine-grained cross-view pose) outputs a multi-modal location distribution, which "can represent localization ambiguity, and enables rejecting possible erroneous predictions" — [arXiv 2303.05915](https://arxiv.org/pdf/2303.05915)
- A VIGOR case study reports that repetitive visual patterns, such as a long passage, cause severe spatial ambiguity and large localisation shifts — [arXiv 2505.07622](https://arxiv.org/pdf/2505.07622)
- **RingMatch / "Beyond Local Refinement"** (arXiv, Nov 2026): over wider aerial regions, look-alike locations create ambiguity, and local-alignment methods such as HC-Net and FG² degrade as the aerial region grows. Their method:
  - uses predictive uncertainty to propose plausible locations,
  - progressively zooms in to build a compact candidate set,
  - verifies candidates with a geometric "depth ring" layout signature and an LVLM verifier, evaluated on VIGOR-Pro (regions up to 400 m).
  - The abstract reports no numbers — [arXiv 2611.04759](https://arxiv.org/abs/2611.04759)

### Inferences
- For the lunar model, take the top-K distinct peaks of the correlation map (the code already extracts distinct top-k peaks), then re-score each with a finer or independent check. Options include higher-resolution correlation over a local window, consistency across rotations or sun-conditioned variants, or agreement between independently computed feature maps. Pick the best re-scored peak.
- Combining calibration (section 2) before peak extraction with re-ranking after it attacks both the location prior and the low-margin ambiguity.

### Gaps
- I found no reported re-ranking gains specific to BEV-template correlation localisation or planetary terrain.
- RingMatch numbers were not available from the abstract.

## 4. Feature magnitude/norm effects, texture-rich or high-contrast dominance, and fixes (normalisation, per-map whitening, temperature)

### Takeaway
"Bursty" or high-energy elements are well known to dominate similarity scores. Standard fixes are power-law normalisation followed by L2 normalisation, re-weighting of frequently matched elements, and calibrated temperature. I found weaker direct evidence for dense correlation localisation, so this section leans more on inference.

### Cited Findings
- Jégou, Douze & Schmid (CVPR 2009) define **burstiness**: a visual element appears more often than an independence model predicts, which distorts image similarity. They distinguish intra-image burstiness from inter-image burstiness (elements that match many database images). Their fix re-weights descriptors that fall in the same visual word within an image, and **descriptors that match many images** — [HAL inria-00394211](https://hal.archives-ouvertes.fr/inria-00394211)
- Shi, Avrithis & Jégou (CVPR 2015): bursts "tend to dominate the image similarity", and power-law normalisation discounts them — [CVF](https://openaccess.thecvf.com/content_cvpr_2015/html/Shi_Early_Burst_Detection_2015_CVPR_paper.html)
- For CNN features, burstiness is weaker than for SIFT. Power-law normalisation followed by L2 normalisation is an effective fix — [arXiv 1707.00809](https://arxiv.org/pdf/1707.00809)
- QB-Norm: retrieval with inverted softmax varies smoothly with inverse temperature β and peaks at β ≈ 20 on MSR-VTT, so temperature is a key hyperparameter for any softmax-style calibration — [arXiv 2112.12777](https://arxiv.org/pdf/2112.12777)

### Inferences
- Inter-image burstiness, where a map location matches many query images, is conceptually the same thing as the hub positions seen here, and Jégou's re-weighting is an early form of the location prior in section 2.
- If correlation uses un-normalised dot products, high-norm map cells (bright or high-contrast crater rims, the shadowed side under a given sun angle) inflate scores for all queries. Possible fixes:
  - per-cell L2 normalisation of map features, i.e. cosine instead of dot product, or normalised cross-correlation per window;
  - per-map channel standardisation or whitening (subtract the test map's mean feature, divide by its per-channel std, optionally PCA-whiten using the test map's own features, which is legitimate because it needs no labels);
  - power-law (signed sqrt) on features before correlation.

  A quick diagnostic is to check whether the hub positions have above-average feature norm or local contrast.
- Band-structured collapse along S-N may track the illumination geometry, e.g. a sun-azimuth-dependent shading gradient. In Radovanović-style terms, a density gradient can create hubs, which ties to the "boundary / density-gradient" explanation of hubness. This is speculative.

### Gaps
- I found no paper that quantifies how feature-norm or contrast dominance affects dense cross-view or terrain correlation, and none reporting gains from per-map whitening for localisation. These remain hypotheses to test empirically.
- I did not verify learned-temperature results for correlation-based localisation (e.g. CCVPE/VIGOR ablations).
