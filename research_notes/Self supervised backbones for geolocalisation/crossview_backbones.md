# Vision backbones (supervised vs self-supervised) in cross-view geo-localisation, 2019-2026

Method note: primary sources were mostly read in full text (arXiv PDFs, plus the MDPI PDF for GenGeo), and every number below comes from the paper's own tables unless marked otherwise. "Reported" means the number is in the cited paper. "Inference" means my own reading across papers. Venues for 2026 arXiv preprints are given only where the PDF states them.

---

## Q1. What backbones do the leading methods use on CVUSA, CVACT, VIGOR, University-1652, SUES-200, KITTI and newer benchmarks?

### Takeaway
The field moved in three phases. 2019-2021 used ImageNet-supervised CNNs (VGG/ResNet) plus a polar transform (SAFA, DSM). 2022-2023 used ImageNet-supervised ViT/DeiT (TransGeo, L2LTR) and then ImageNet-pretrained ConvNeXt-B (Sample4Geo, which became the de facto baseline). From late 2024 there is a clear move to self-supervised DINOv2 and, from late 2025, DINOv3 (CV-Cities, GenGeo, KV-routing, BGG, DINO-GFSA, CROSS, ViReLoc). Most of these keep the backbone partly frozen or adapted. Several strong 2024-2026 methods still use ConvNeXt-B (EP-BEV/P-BEV, ConGeo, Warp-free consensus mining, AuxGeo).

### Cited Findings
**Supervised-ImageNet era (reported)**
- SAFA (Shi et al., NeurIPS 2019) uses a polar transform on the aerial image and a VGG-style CNN. Reported in Sample4Geo's table: CVUSA R@1 89.84, CVACT val 81.03, VIGOR same 33.93 and cross 8.20. — [Sample4Geo, Deuser et al., ICCV 2023](https://arxiv.org/abs/2303.11851)
- TransGeo (Zhu, Shah, Chen, CVPR 2022) is a pure-transformer dual encoder (DeiT-S-like: 12 layers, 6 heads, dim 384, patch 16) initialised from DeiT ImageNet-1K weights, with no polar transform. CVUSA R@1 94.08, CVACT val 84.95, VIGOR same 61.48, VIGOR cross 18.99. — [TransGeo, arXiv 2204.00097](https://arxiv.org/abs/2204.00097); numbers also in [Sample4Geo](https://arxiv.org/abs/2303.11851)
- L2LTR (Yang, Lu, Zhu, NeurIPS 2021) uses a ResNet+ViT hybrid. CVUSA→CVACT R@1 47.55 without polar and 52.58 with polar. — reported in [Sample4Geo Table 6](https://arxiv.org/abs/2303.11851)
- GeoDTR / GeoDTR+ (Zhang et al., AAAI 2023 / TPAMI-track arXiv 2023). GeoDTR used ResNet-34. GeoDTR+ upgrades to ConvNeXt-T "to align with" L2LTR (ViT) and TransGeo (DeiT). GeoDTR CVUSA R@1 93.76 (95.43 with polar), CVACT test 62.96 (64.52 with polar). — [GeoDTR+, arXiv 2308.09624](https://arxiv.org/abs/2308.09624); GeoDTR numbers in [Sample4Geo](https://arxiv.org/abs/2303.11851)
- Sample4Geo (Deuser, Habel, Oswald, ICCV 2023) uses one weight-shared ConvNeXt-B (88M), InfoNCE and hard-negative sampling, with no polar transform. Inputs are 140×768 for the panorama and 384×384 for the satellite image. Results: CVUSA R@1 98.68; CVACT val 90.81, test 71.51; VIGOR same 77.86, cross 61.70 (Hit 69.87); University-1652 drone→sat R@1 92.65 / AP 93.81; CVUSA→CVACT 56.62; CVACT→CVUSA 44.95. — [Sample4Geo](https://arxiv.org/abs/2303.11851)
- EP-BEV / P-BEV (Ye et al., ECCV 2024) turns the panorama into a BEV image using a ground-plane assumption and runs a panorama branch and a BEV branch with a shared encoder. The backbone is "ConvNeXt-B". As tabulated in GenGeo, P-BEV reaches VIGOR cross R@1 72.19 and CVUSA→CVACT R@1 67.79. — [EP-BEV, arXiv 2408.05475](https://arxiv.org/abs/2408.05475); [GenGeo, Remote Sensing 2026](https://www.mdpi.com/2072-4292/18/8/1116)
- ConGeo (Mi, Xu et al., ECCV 2024, EPFL) uses Sample4Geo (ConvNeXt-B) as its base and also plugs into TransGeo (ViT). Its supplementary Table S5 swaps ConvNeXt for Swin inside Sample4Geo. — [ConGeo, arXiv 2403.13965](https://arxiv.org/abs/2403.13965)
- Warp-free consensus mining (Song et al., Sun Yat-sen Univ., arXiv 2608.09321, 2026) still uses ConvNeXt-B truncated at the penultimate block, with "all blocks except the last one" frozen and weights shared. — [arXiv 2608.09321](https://arxiv.org/abs/2608.09321)
- Game4Loc / GTA-UAV (Ji, He, Tan, Wu, Xiamen Univ., arXiv 2409.16925; likely AAAI 2025, not verified in the PDF) builds a UAV benchmark from game imagery and uses ViT-B/16 by default. — [Game4Loc](https://arxiv.org/abs/2409.16925)

**Self-supervised foundation-model era (reported)**
- CV-Cities (Huang, Zhou, Zhao, Gan; arXiv 2411.12431; listed as accepted at IEEE JSTARS) appears to be the first widely cited DINOv2 CVGL method. It uses DINOv2 ViT-B/14 or ViT-S/14 plus a feature-mixer, weight-shared. The authors say ViT-g/14 and ViT-L/14 "accuracy ... was not high" in preliminary tests. ViT-B/14-mix results: CVUSA 99.19; CVACT val 92.59, test 73.70; VIGOR same 78.27, cross 64.61 (Hit 75.97); University-1652 D2S 97.43 / AP 95.01; CV-Cities 6-city average R@1 82.91 (Sample4Geo: 74.49). — [CV-Cities](https://arxiv.org/abs/2411.12431)
- GenGeo (Wang, Yuan, Yuan, Liu, Xi, Zhu; Remote Sensing 18(8):1116, April 2026) uses DINOv2 ViT-B/14 with the last 4 blocks fine-tuned and SALAD aggregation with a shared clustering space. Results: CVUSA 98.94; CVACT test 71.92; VIGOR cross 63.39; CVUSA→CVACT 71.27; CVACT→CVUSA 55.66; CVUSA→VIGOR 11.38 (Sample4Geo 0.00); VIGOR→CVUSA 38.28 (Sample4Geo 3.85). — [GenGeo](https://www.mdpi.com/2072-4292/18/8/1116)
- KV-routing BoQ (Ye, Liu et al., arXiv 2512.23938) uses DINOv2 ViT-B/14 with a convolution adapter. University-1652 S→D R@1 96.72, D→S 94.41, with about 10.6M trainable params. — [arXiv 2512.23938](https://arxiv.org/abs/2512.23938)
- BGG (Wang, Quan et al., Xidian; arXiv 2605.10345) keeps DINOv3 ViT-B/16 frozen and trains a multi-granularity dilated-conv adapter (MFEA) plus frequency-aware aggregation (FASA), 10.67M trainable params. Evaluated on University-1652 and SUES-200, including U1652→SUES-200 cross-domain transfer. — [BGG](https://arxiv.org/abs/2605.10345)
- DINO-GFSA (Hu et al., Sun Yat-sen Univ.; arXiv 2606.00784) describes itself as "the first attempt to investigate DINOv3" for UAV CVGL. It uses DINOv3 ViT-L with LoRA, multi-layer fusion and a Mamba aggregation head, and reports SOTA on University-1652 and DenseUAV (DenseUAV R@1 97.17). — [DINO-GFSA](https://arxiv.org/abs/2606.00784)
- CROSS (Chen, Zhang, Liu, Liu, Yang; CASIA; arXiv 2607.12429) does fine-grained metric localisation on KITTI and VIGOR with a frozen DINOv2 or DINOv3 encoder and a DPT decoder. It says existing fine-grained baselines "predominantly adopt DINOv2". KITTI cross-area ±10°: CROSS-DINOv2 mean/median 3.24/2.00 m; CROSS-DINOv3 3.11/1.82 m; Loc² (ICLR'26) 5.60/3.01 m. KITTI cross-area ±180°: 3.50 m (v2) vs 3.37 m (v3) vs 11.71 m (Loc²). — [CROSS](https://arxiv.org/abs/2607.12429)
- ViReLoc (Pahari, Srinivas; arXiv 2512.24404) uses a frozen DINOv3 satellite ViT backbone, a ViT-7B on the server side distilled to a ViT-S ground encoder. A search snippet claims 99.36% top-1 on CVUSA; I did not verify this in the table. This is a lower-tier preprint. — [ViReLoc](https://arxiv.org/abs/2512.24404)
- DINOv3 (Siméoni et al., Meta, arXiv 2508.10104, Aug 2025) releases a web model (LVD-1689M) and a separate satellite 7B model trained on SAT-493M (493M 512×512 satellite images), plus distilled smaller satellite variants. Both are relevant to aerial branches. — [DINOv3](https://arxiv.org/abs/2508.10104)

### Inferences
- On saturated benchmarks (CVUSA ~99 R@1, CVACT val ~91-93), DINOv2 versus ConvNeXt-B moves in-domain numbers by less than 1 point. The differences appear on cross-area and cross-dataset splits and on new large multi-city sets (CV-Cities: +8.4 R@1 average over Sample4Geo).
- ConvNeXt-B remains competitive, especially when paired with explicit geometry (P-BEV's 72.19 VIGOR cross R@1 beats every DINOv2 method I found on that split). Backbone choice and geometric priors look complementary, not substitutes.
- Ground-to-satellite retrieval benchmark papers mostly use DINOv2. DINOv3 adoption (2025-26) is so far concentrated in UAV↔satellite work (BGG, DINO-GFSA) and fine-grained metric localisation (CROSS, WARG).

### Gaps
- I found no paper that uses MAE, iBOT, I-JEPA, SigLIP or a SAM encoder as the main retrieval backbone for ground-to-aerial CVGL with a controlled ablation. CLIP shows up only in VPR baselines (AnyLoc). SAM 2 appears only as a segmentation pre-processor (planetary work, Q5).
- I did not verify DSM (Shi et al., CVPR 2020) backbone details in its primary source. From prior knowledge it is VGG16 with polar transform plus dynamic similarity matching for orientation; treat this as unverified here.
- I did not check Game4Loc's ViT-B/16 pretraining source (ImageNet-21k or otherwise).

---

## Q2. Are there ablations of supervised vs self-supervised backbones, and what are the gains, especially on cross-domain / unseen-area splits?

### Takeaway
Yes, but there are few clean, same-recipe comparisons in cross-view. The best one, GenGeo Table 6, shows that a fine-tuned DINOv2 with a CLS-token descriptor is not better than ConvNeXt-B. It is slightly worse on CVUSA→CVACT: 53.64 vs 56.62 R@1. DINOv2 only pulls clearly ahead once paired with a patch-token aggregator (SALAD), reaching 71.27 (+14.65). In VPR the pattern is the same and better documented: DINOv2 beats ResNet/ConvNeXt by large margins on hard-domain sets (Nordland, aerial, night) when the last few blocks are fine-tuned with a good aggregator.

### Cited Findings
**Cross-view (reported)**
- GenGeo Table 6 trains everything on CVUSA:
  - ConvNeXt: CVUSA 98.68; CVUSA→CVACT 56.62
  - DINOv2 (fine-tuned, CLS): 98.23; 53.64
  - ConvNeXt+SALAD: 98.46; 48.81
  - DINOv2+SALAD: 98.94; 71.27

  The authors say: "compared with ConvNeXt, DINOv2 exhibits weaker generalization ... in the CVUSA→CVACT cross-dataset evaluation". They attribute this to the CLS token and find SALAD helps only with DINOv2. — [GenGeo](https://www.mdpi.com/2072-4292/18/8/1116)
- GenGeo also beats Sample4Geo by 10.7 R@1 on CVACT→CVUSA (55.66 vs 44.95). Under the stronger shift to VIGOR, Sample4Geo collapses (CVUSA→VIGOR R@1 0.00 vs 11.38; VIGOR→CVUSA 3.85 vs 38.28). — [GenGeo](https://www.mdpi.com/2072-4292/18/8/1116)
- CV-Cities (DINOv2-B) versus Sample4Geo (ConvNeXt-B), with different heads:
  - VIGOR cross R@1: 64.61 vs 61.70 (+2.9); Hit: 75.97 vs 69.87
  - CVACT test: 73.70 vs 71.51
  - CV-Cities unseen-city average: 82.91 vs 74.49
  - DINOv2-S/14 (22.7M) roughly matches ConvNeXt-B Sample4Geo: VIGOR cross 58.82, CV-Cities 75.01.

  — [CV-Cities](https://arxiv.org/abs/2411.12431)
- Sample4Geo, same recipe on VIGOR same-area: ImageNet ViT gets R@1 69.89 vs 75.81 for ConvNeXt-B (both non-shared weights). Shared-weight ConvNeXt-B gets 77.86, Large 78.27, Tiny 73.90, Nano 70.70. This is supervised ViT vs CNN, not SSL. — [Sample4Geo Table 4](https://arxiv.org/abs/2303.11851)
- ConGeo Table S5 (CVUSA, same Sample4Geo recipe): ConvNeXt R@1 98.7 vs Swin 97.6 north-aligned. Under FoV=90° with ConGeo training, CNN 55.9 vs Swin 51.0. The authors note the ViT variant "seems to be more robust with different training angles". — [ConGeo](https://arxiv.org/abs/2403.13965)
- Game4Loc (GTA-UAV, same recipe):
  - Cross-area R@1: ResNet-101 13.74, ConvNeXt-B 55.36, Swinv2-B 53.70, ViT-B/16 55.91
  - Same-area R@1: 58.10 / 83.94 / 81.73 / 84.95

  Supervised ViT and ConvNeXt are close; ResNet is far behind. — [Game4Loc Table 5](https://arxiv.org/abs/2409.16925)
- CROSS (fine-grained, frozen encoders): moving from DINOv2 to DINOv3 cuts KITTI same-area ±10° mean error from 2.86 to 2.28 m. Cross-area gains are smaller (3.24→3.11 m). — [CROSS](https://arxiv.org/abs/2607.12429)
- DINO-GFSA (DenseUAV, DINOv3 + LoRA) scales with size: R@1 89.06 for Small, 94.72 for Base, 97.17 for ViT-L. — [DINO-GFSA Table 6](https://arxiv.org/abs/2606.00784)

**VPR (reported)**
- AnyLoc (Keetha et al., RA-L 2023; arXiv 2308.00688) uses no VPR training at all: DINOv2 ViT-G/14, layer 31 value-facet features, VLAD.
  - On aerial sets, DINOv2-CLS alone gets VP-Air R@1 45.2 vs MixVPR 10.3, NetVLAD 6.4, CosPlace 8.1, CLIP-CLS 36.6. On Nardo-Air it gets 73.2 vs MixVPR 32.4.
  - On structured urban benchmarks, AnyLoc-VLAD-DINOv2 averages 86.5 R@1 vs MixVPR 83.9.
  - Facet analysis: CLIP and DINOv2 beat MAE (token-level only) for this use.

  — [AnyLoc](https://arxiv.org/abs/2308.00688)
- SALAD (Izquierdo, Civera, CVPR 2024; arXiv 2311.15937), same training, MSLS-challenge / Nordland R@1:
  - ResNet SALAD: 57.4 / 33.3
  - ConvNeXt SALAD: 63.9 / 47.8
  - DINOv2 SALAD: 75.0 / 76.0
  - DINOv2 GeM: 62.6 / 35.4
  - AnyLoc: 42.2 / 16.1

  — [SALAD Table 4](https://arxiv.org/abs/2311.15937)
- BoQ (Ali-bey, Chaib-draa, Giguère, CVPR 2024; arXiv 2405.07364), DINOv2-B with the last 2 blocks trained vs ResNet-50, R@1:
  - Nordland* 81.3 vs 70.7; SVOX-night 97.7 vs 87.1; AmsterTime 63.0 vs 52.2; SPED 92.5 vs 86.5
  - MSLS-val 93.8 vs 91.2; Pitts30k 93.7 vs 92.4

  — [BoQ Table 9](https://arxiv.org/abs/2405.07364)
- CricaVPR (Lu et al., CVPR 2024; arXiv 2402.19231): frozen DINOv2 GeM gets MSLS-val R@1 40.8. With adaptation plus their pipeline it reaches 89.9. — [CricaVPR](https://arxiv.org/abs/2402.19231)

### Inferences
- The gain from self-supervised backbones is mostly about robustness under domain shift (unseen cities, rural→urban, day→night, aerial), not about in-domain accuracy. In cross-view the measured cross-dataset gain is +3 to +15 R@1. It depends heavily on the aggregation head: a CLS-token DINOv2 can underperform ConvNeXt.
- Supervised ImageNet ViT vs ConvNeXt is roughly a wash in cross-view (Game4Loc, ConGeo). The step change in the literature comes with DINOv2 pretraining plus patch-token aggregation, not with switching from CNN to ViT.
- For a domain far from web imagery (e.g. lunar), the AnyLoc aerial and unstructured results are the most relevant evidence that DINO-family features transfer zero-shot better than VPR-trained CNNs. This is still Earth imagery.

### Gaps
- I found no cross-view paper that ablates DINOv2 against MAE, iBOT, CLIP or SigLIP under one recipe.
- No paper reports a DINOv2 vs ConvNeXt ablation on VIGOR cross-area specifically. The CV-Cities comparison uses different heads.
- I did not extract EffoVPR's and SelaVPR's headline numbers (only their fine-tuning findings).

---

## Q3. Frozen, fully fine-tuned, partially fine-tuned, or adapted (LoRA, adapters)? What worked best?

### Takeaway
Across cross-view and VPR the evidence is consistent: a fully frozen DINOv2/v3 is clearly worst. Full fine-tuning is fine in-domain but hurts cross-domain transfer (catastrophic forgetting). The best results come from partial fine-tuning of the last 2-8 blocks or from PEFT (adapters, LoRA). The optimal depth grows with training-set size.

### Cited Findings
- GenGeo, DINOv2-B on CVUSA, R@1 on CVUSA / CVUSA→CVACT:
  - Frozen: 94.65 / 41.56
  - Full FT: 98.45 / 52.85
  - Partial FT (last 4 blocks): 98.94 / 71.27

  Full fine-tuning "tends to overfit to the source dataset". — [GenGeo Table 8](https://www.mdpi.com/2072-4292/18/8/1116)
- CV-Cities, DINOv2-B, R@1 on CV-Cities avg / CVUSA / University-1652 D2S:

  | Trainable part | CV-Cities avg | CVUSA | U1652 D2S |
  |---|---|---|---|
  | Mixer only | 8.54 | 64.01 | 85.78 |
  | Last 2 blocks | 50.63 | 98.66 | 93.70 |
  | Last 4 blocks | 62.19 | 98.87 | 97.43 |
  | Last 8 blocks | 81.59 | 99.18 | 95.93 |
  | All | 82.91 | 99.19 | 94.39 |

  The authors conclude: update more on large training sets; freeze more on small ones. — [CV-Cities Table VII](https://arxiv.org/abs/2411.12431)
- DINO-GFSA, DINOv3 ViT-L on DenseUAV, R@1:
  - Frozen: 92.36
  - Unfreeze 4 layers: 92.41; 8 layers: 94.94; 12 layers: 96.35
  - Full FT: 96.40 (346.5M params)
  - LoRA: 97.17 (about 2.36M extra params)

  — [DINO-GFSA Table 4](https://arxiv.org/abs/2606.00784)
- BGG, frozen DINOv3-B on University-1652, R@1:
  - Frozen + GeM-type: D→S 38.05
  - + FASA aggregator: 84.91
  - + MFEA adapter: 95.64
  - Full model: 96.24

  The paper also argues that full supervised fine-tuning attends to background textures. — [BGG Table VII](https://arxiv.org/abs/2605.10345)
- KV-routing (DINOv2-B, University-1652): LoRA S→D 95.29 / D→S 93.87; conv-adapter 95.57 / 94.28. — [arXiv 2512.23938 Table IV](https://arxiv.org/abs/2512.23938)
- SALAD, MSLS-val R@1:
  - Frozen: 88.5
  - Last 2 blocks: 92.0; last 4: 92.2; last 6: 91.6
  - All blocks: 89.2

  The paper notes that "the DINOv2's authors reported that fine-tuning ... brings dim improvements" but that for VPR there are "substantial gains in selectively unfreezing" the last blocks. — [SALAD Table 6](https://arxiv.org/abs/2311.15937)
- BoQ trains the last 2 DINOv2-B blocks. — [BoQ](https://arxiv.org/abs/2405.07364)
- EffoVPR (Tzachor et al., ICLR 2025; arXiv 2405.18065): fine-tuning the entire model "drastically harms the performance". The last five layers are the "sweet-spot". The n−1 layer's value facet is the best local feature for re-ranking. — [EffoVPR](https://arxiv.org/abs/2405.18065)
- CricaVPR, R@1 on Pitts30k / Tokyo24/7 / MSLS-val:
  - Frozen DINOv2: 79.2 / 80.0 / 58.8
  - Full FT: 94.1 / 76.8 / 86.2 (worse than frozen on night-time Tokyo, i.e. "catastrophic forgetting")
  - MulConv adapter: 94.8 / 93.0 / 89.9

  — [CricaVPR Table 5](https://arxiv.org/abs/2402.19231)
- SelaVPR (Lu et al., ICLR 2024; arXiv 2402.14505) keeps DINOv2 ViT-L/14 frozen with hybrid global and local adapters, and uses the local features for re-ranking without RANSAC. — [SelaVPR](https://arxiv.org/abs/2402.14505)
- Even ConvNeXt baselines now partially freeze: Warp-free freezes all ConvNeXt-B blocks except the last. — [arXiv 2608.09321](https://arxiv.org/abs/2608.09321)
- Fine-grained metric localisation methods (CROSS; WARG) keep DINOv2/v3 fully frozen and train a DPT or graph head. — [CROSS](https://arxiv.org/abs/2607.12429); [WARG, arXiv 2606.10602](https://arxiv.org/abs/2606.10602)

### Inferences
- A practical default for a small or synthetic cross-view training set: DINOv2/v3-B, freeze the early blocks, then either train the last 2-4 blocks or use LoRA or conv adapters, with a patch-token aggregator (SALAD/BoQ/mixer, not CLS). Retrieval with a frozen backbone plus a light head is weak (8-40 R@1 in several tables). Dense metric localisation with a frozen backbone plus a strong dense head can work.
- The forgetting effect (CricaVPR on Tokyo night; GenGeo cross-dataset) means the domain-generalisation argument for SSL backbones depends on not fine-tuning them all the way.

### Gaps
- No head-to-head of LoRA vs partial fine-tuning on VIGOR cross-area or CVUSA→CVACT.

---

## Q4. How do methods handle the polar transform and panoramas with ViT patch tokens?

### Takeaway
The trend is away from the polar transform. TransGeo showed that learnable positional embeddings make polar redundant for ViTs, and Sample4Geo and the DINOv2 methods feed raw panoramas resized to patch-size multiples, with horizontal circular-shift augmentation for unknown heading. The polar transform still helps cross-dataset transfer for older models, and explicit geometry has partly returned as BEV projection (P-BEV), but GenGeo argues SSL features reduce the need for it.

### Cited Findings
- TransGeo, ablation: CVUSA stage-1 R@1 93.18 without polar vs 93.24 with polar. For SAFA on VIGOR same-area, polar hurts: 33.93→24.13. The polar transform assumes centre alignment, which fails on VIGOR. Inputs: panorama 112×616, aerial 256×256 (VIGOR: 640×320 and 320×320); patch 16. The learnable position embedding lets the model learn the geometric mapping. — [TransGeo Table 5](https://arxiv.org/abs/2204.00097)
- Sample4Geo: "we do not use polar transformation". Approaches that do use it "usually experience a slight improvement". Its CVUSA→CVACT 56.62 beats L2LTR† (52.58) and GeoDTR† (53.16), which do use polar. The authors note the model is biased toward the road course, which is why polar helps others. — [Sample4Geo](https://arxiv.org/abs/2303.11851)
- Polar's effect on transfer for older models: GeoDTR CVACT→CVUSA 29.13 → 44.07 with polar; L2LTR CVUSA→CVACT 47.55 → 52.58. — [Sample4Geo Table 6](https://arxiv.org/abs/2303.11851)
- CV-Cities (DINOv2) uses no polar transform. Unknown north is simulated by rotating the panorama via horizontal crop-and-splice with probability 0.75, with a synchronised rotation of the satellite image. — [CV-Cities](https://arxiv.org/abs/2411.12431)
- GenGeo (DINOv2/14) resizes inputs adaptively to multiples of 14 and uses no polar transform. Its argument: GeoDTR† and P-BEV "leverage polar or BEV projections optimized for specific datasets ... but these approaches often underperform in cross-domain transfers", whereas DINOv2+SALAD "directly matches invariant semantic landmarks". — [GenGeo](https://www.mdpi.com/2072-4292/18/8/1116)
- EP-BEV converts the panorama to BEV using the ground plane, keeping a panorama branch for long-range layout. It gets the best VIGOR cross R@1 in the GenGeo comparison (72.19). — [EP-BEV](https://arxiv.org/abs/2408.05475)
- Warp-free consensus mining argues that warping (polar or BEV) adds "severe visual distortions" and instead mines joint-view consensus in feature space. — [arXiv 2608.09321](https://arxiv.org/abs/2608.09321)
- ConGeo trains for orientation and FoV invariance (random crops and rotations) instead of relying on north-aligned polar correspondence. Its supplementary includes a polar-transform analysis. — [ConGeo](https://arxiv.org/abs/2403.13965)
- Fine-grained methods (CROSS) lift frozen DINO features to 3D-grounded / BEV representations instead of using a polar transform. — [CROSS](https://arxiv.org/abs/2607.12429)

### Inferences
- For ViT patch tokens on equirectangular panoramas, the common recipe is: resize to a multiple of the patch size (for example a 1:4 or 1:2 aspect), interpolate positional embeddings (DINOv2 supports this), circular-shift augmentation, and patch-token aggregation that is roughly permutation-invariant (SALAD/BoQ/mixer). None of the papers I read used circular padding or wrap-around attention. That may be an open opportunity, but I did not search for it specifically.
- On centre-aligned data with a large domain gap, a polar transform or BEV prior may still help a weaker backbone. With an SSL backbone the gain is unproven.

### Gaps
- I found no published ablation of polar vs no-polar with a DINOv2 backbone.

---

## Q5. Cross-view localisation with rendered or synthetic imagery and non-Earth (planetary) imagery: which backbones?

### Takeaway
Synthetic data is now used for both pretraining and benchmarks: game-engine UAV data (Game4Loc) and physically rendered lunar panoramas. Planetary work splits two ways. One path uses small supervised or from-scratch transformers (TransGeo-style); these are fragile under illumination change. The other uses frozen foundation models: DINOv3 for lunar fine-grained matching (WARG), and SAM 2 / LLMDet segmentation to bridge the synthetic-to-real gap. I found no lunar retrieval paper that fine-tunes DINOv2/v3 with a retrieval head.

### Cited Findings
- Game4Loc: GTA-UAV pretraining gives the best zero-shot cross-area transfer to real UAV data. R@1 is 6.15 points higher and AP 9.5 points higher than the next-best pretraining source (ImageNet, University-1652, SUES-200, DenseUAV). Fine-tuning from GTA-UAV also gives the best UAV-VisLoc results (R@1 80.20 vs 73.91-77.09). — [Game4Loc](https://arxiv.org/abs/2409.16925)
- Lunar rendered benchmark (Nguyen, Märtens, Chin; Adelaide AI for Space; SPAICE 2026; arXiv 2606.29821) has 10,438 rendered 360° lunar panoramas with overhead tiles. TransGeo trained from scratch gets R@1 87.88 when illumination matches. With sun azimuth moved from 90° to 270° it drops to 4.04 R@1. On the VIGOR-style tile variant it gets R@1 10.47 with the proposed ring mining. An urban-trained VIGOR model gets 1.56. — [arXiv 2606.29821](https://arxiv.org/abs/2606.29821)
- Planetary ground-aerial teams (Holden, Dayoub, Candela, Harvey, Chin; arXiv 2601.09107): the cross-view network is TransGeo stage-1 style, a dual encoder at 256×256 with 32-D embeddings and soft-margin triplet loss. Vision foundation models are used for rock segmentation (LLMDet + SAM 2), producing domain-invariant inputs that close the PANGU-synthetic-to-real gap. A particle filter runs on top. The paper contributes a real planetary-analogue trajectory dataset. — [arXiv 2601.09107](https://arxiv.org/abs/2601.09107)
- WARG (Chen, Yang, Liu et al., CASIA / Beijing Aerospace Control Center; arXiv 2606.10602) uses a frozen DINOv3 backbone with graph learning and reprojected graph matching. Mean error is 0.32 m on synthetic LuSNAR and 3.63 m zero-shot on a synthetic lunar south-pole set. On real Yutu-2 rover data it reaches 1.68 m in a 100×100 m search area at 1.40 m/px. The paper documents feature-identification limits of raw DINOv3 on lunar satellite imagery (its Fig. 10). — [WARG](https://arxiv.org/abs/2606.10602)
- Mars: a two-stage rover cross-view method (MarsCVFP; Remote Sensing 18(4):668, 2026) reportedly builds its feature extractor on the DINOv2 loss with an added term for Martian texture. I saw only a search snippet, not the full text. — [MDPI rs18040668](https://doi.org/10.3390/rs18040668)
- Lunar-CV metric localisation (Visual Intelligence, 2024) exists; I saw only the listing. — [ResearchGate](https://www.researchgate.net/publication/379763507_Metric_localization_for_lunar_rovers_via_cross-view_image_matching)

### Inferences
- The 87.88→4.04 collapse under a sun-azimuth change is the main risk for lunar cross-view work. Augmenting illumination in rendering and using a backbone with illumination-robust features both seem important. The VPR evidence (frozen DINOv2 holds up on night images where full fine-tuning forgets, CricaVPR) suggests that partial fine-tuning or PEFT on DINOv2/v3 is a sensible next step beyond from-scratch TransGeo. No lunar paper has tested this.
- DINOv3's satellite-pretrained model (SAT-493M) is an obvious candidate for an orbital-image branch. Its transfer to lunar orbital imagery (e.g. LRO NAC) is untested in what I found.

### Gaps
- The MarsCVFP and Lunar-CV details are unverified (snippet or listing only).
- I found no published comparison of backbones (ImageNet vs DINOv2 vs DINOv3) on lunar or planetary cross-view retrieval.

---

### Data-quality flags (apply across sections)
- CV-Cities Table II lists DINOv2 parameter counts (ViT-B14 = 338.2M, ViT-S14 = 86.2M) that look wrong; the real values are about 86M and 22M. Its VIGOR and CVUSA baseline rows also appear shifted (the rows labelled LPN/SAIG-D/MBF carry the SAFA/TransGeo/SAIG-D numbers). Its own results are internally consistent with a 90.5M / 22.7M model total.
- A web-search summary claimed GenGeo shows "DINOv2 weakens generalization vs ConvNeXt". This is true only for the CLS-token variant (53.64 vs 56.62). With SALAD, DINOv2 is much better (71.27).
- Many 2026 papers cited here (2601-2608 arXiv IDs) are preprints without confirmed peer review. The exceptions are GenGeo (Remote Sensing, published), the lunar benchmark (SPAICE 2026, stated in the PDF), and CV-Cities (stated as accepted at JSTARS).
