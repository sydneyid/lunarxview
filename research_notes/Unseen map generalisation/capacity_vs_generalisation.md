# Model capacity vs generalisation for single-map lunar cross-view localisation

Context assumed throughout: frozen DINOv2 ViT-S/14-reg on panorama and map, 0.21M trainable parameters in heads, map features PCA-whitened to 48 dims using the training map only, one training map (~10.8k panoramas), a different unseen test map. Good on the training map, poor on the test map. The hypothesis being assessed is that the model is "not complex enough".

Note on scope: the research was done with a limited budget of searches and fetches (about 16 calls). Where I could not open a paper's tables, the gap is stated. Several numbers come from search-engine extractions of PDFs and are marked as needing checks.

## Q1. Frozen vs partially fine-tuned vs LoRA-tuned foundation models for cross-domain matching, geolocalisation and remote sensing

### Takeaway
Across tasks, the pattern is consistent. Full fine-tuning on a narrow dataset tends to raise in-distribution accuracy and lower out-of-distribution (OOD) accuracy. Low-rank or adapter tuning, or LP-FT and weight interpolation, usually keeps most of the pretrained robustness and adds some task fit. Frozen features are robust but can underfit a task whose image statistics differ from the pretraining data. In remote sensing specifically, foundation models do not reliably beat a supervised UNet, so "bigger pretrained" alone is not a guaranteed win.

### Cited Findings
- **Theory and evidence that fine-tuning distorts features OOD.** Kumar et al. (ICLR 2022) found that on 10 distribution-shift datasets, full fine-tuning averaged about 2% higher in-distribution (ID) accuracy but about 7% lower OOD accuracy than a linear probe. This happens when pretrained features are good and the shift is large. The mechanism is that the lower layers move while a randomly initialised head is still being learned, which distorts the features. LP-FT (train the head first, then fine-tune) gave about 1% better ID and 10% better OOD accuracy than full fine-tuning. The figures differ between paper versions (one version says 6 datasets and a 6% gap). — [Kumar et al., arXiv 2202.10054](https://arxiv.org/abs/2202.10054)
- **WiSE-FT.** Interpolating the weights of the zero-shot (pretrained) model and the fine-tuned model improved OOD accuracy by 2 to 10 pp over standard fine-tuning and raised ID accuracy by nearly 1 pp. It adds no cost at training or inference. — [Wortsman et al., arXiv 2109.01903](https://arxiv.org/abs/2109.01903v2)
- **DINOv2 for BEV segmentation (nuScenes).** Results by setup:
  - Frozen ViT-B: 34.3 mIoU (0 backbone parameters trained)
  - Full fine-tune ViT-B: 41.5 (86M)
  - LoRA ViT-B: 42.3 (1M)
  - LoRA ViT-L: 43.4 (3M)
  - Supervised ResNet-101 SimpleBEV baseline: 42.3 (37M)

  LoRA beat full fine-tuning by 0.8 points. Gains in the LoRA-rank ablation stopped at rank 32, and rank 64 was 0.1 lower. The authors suggest larger updates erode DINOv2's pretrained inductive bias. On nuScenes-C corruptions, LoRA ViT-L kept more than 60% of its clean performance on all corruptions except camera crash and frame loss. ViT-B kept roughly 45% or more. The supervised baseline fell below 30% under darkness. — [Barın et al., Robust BEV Segmentation by Adapting DINOv2, arXiv 2409.10228](https://arxiv.org/html/2409.10228)
- **PEFT study.** A unified study of parameter-efficient fine-tuning (PEFT) reports that full fine-tuning gets significantly worse with DINOv2 backbones, which suggests overfitting. WiSE-style interpolation improves both robustness and ID accuracy of PEFT methods. — [Lessons from a Unifying Study of PEFT, arXiv 2409.16434](https://arxiv.org/pdf/2409.16434) (from a search snippet; tables not checked)
- **Aerial terrain (Archaeoscape, lidar terrain).** LoRA on DINO plateaued and even decreased as rank grew, which the authors read as natural-image features that do not adapt easily to a terrain domain. — [Archaeoscape, arXiv 2412.05203](https://arxiv.org/pdf/2412.05203) (search snippet)
- **Cross-view geolocalisation.** Directly applying DINOv2 to cross-view geo-localisation (CVGL) is reported as suboptimal, and full fine-tuning is expensive. Papers instead use convolutional adapters on DINOv2. — [KV-routing query aggregation, arXiv 2512.23938](https://arxiv.org/html/2512.23938v1). GenGeo (DINOv2 with a SALAD head) reports state-of-the-art cross-dataset transfer among CVUSA, CVACT and VIGOR. — [GenGeo, BIT](https://pure.bit.edu.cn/en/publications/gengeo-robust-cross-view-geo-localization-via-foundation-model-an/). CV-Cities (DINOv2 backbone) reports that adding more training cities improves accuracy in held-out cities. — [CV-Cities, alphaxiv 2411.12431](https://www.alphaxiv.org/overview/2411.12431)
- **VFM-Loc.** Training-free, zero-shot cross-view localisation using DINOv3 with no fine-tuning. — [VFM-Loc, arXiv 2603.13855](https://arxiv.org/html/2603.13855)
- **PANGAEA (remote sensing).** Geospatial foundation models (GFMs) do not consistently beat supervised baselines. A UNet beats most GFMs in the full-label setting. With 10% of labels, most GFMs pretrained on low-resolution imagery fall behind, except CROMA and DOFA. The benchmark explicitly analyses domain shift, but I did not retrieve those numbers. — [PANGAEA, arXiv 2412.04204](https://arxiv.org/html/2412.04204v2)
- **DINOv3 satellite variant.** Meta released a ViT-7B trained on SAT-493M (Maxar RGB at 0.6 m/px) and a distilled ViT-L.
  - GEO-Bench classification mean: 81.1 (7B) vs 79.6 (ViT-L)
  - Segmentation mean: 75.0 vs 74.5
  - Meta reports canopy-height error in Kenya falling from 4.1 m with DINOv2 to 1.2 m.

  These are Meta's own numbers. — [DINOv3 sat model card](https://huggingface.co/facebook/dinov3-vit7b16-pretrain-sat493m); [Meta DINOv3 blog](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/); [DINOv3 paper, arXiv 2508.10104](https://arxiv.org/pdf/2508.10104)
- **Planetary analogue.** Deep matchers for Mars map-based localisation (for example Geo-LoFTR) are reported to be more robust to large illumination differences than handcrafted features. The MARTIAN authors note that generalisation across terrain types and map sources is still open. — [Mars rotorcraft geo-localisation, arXiv 2502.09795](https://arxiv.org/html/2502.09795v1); [MARTIAN, arXiv 2605.29647](https://arxiv.org/pdf/2605.29647)

### Inferences
- The evidence favours "frozen or lightly adapted (LoRA/adapters), larger backbone" over "full fine-tuning on one map". Full fine-tuning on ~10.8k panoramas from a single map is the textbook setting where Kumar et al. predict better ID and worse OOD.
- The current model is already in the most memorisation-resistant regime for the backbone, since it is frozen. A large train-to-test gap with a frozen backbone and only 0.21M head parameters suggests the gap comes from something map-specific that the heads or preprocessing fit: map-level statistics, PCA fitted on the training map, a sun or shading direction, or crater density. It is unlikely to come from insufficient capacity. More trainable capacity mainly gives the model more ways to fit the training map.
- The PCA whitening fitted only on the training map is a concrete suspect. It is a non-learned layer whose basis is tuned to the training map's feature covariance. On a new map, variance may fall into the discarded components. This is inferred, not cited. It is cheap to test by refitting PCA on the test map (unsupervised, needs no labels) or on both maps.

### Gaps
- I found no paper that directly compares frozen vs LoRA vs full fine-tuning of DINOv2/v3 for ground-to-aerial fine-grained localisation under cross-area shift.
- I did not find PANGAEA's domain-shift table or GEO-Bench results for SatMAE, Prithvi, DOFA or SkySense.
- SAM and CLIP evidence for dense matching under shift was not researched.

## Q2. Does backbone size (ViT-S vs B vs L vs g) improve robustness to domain shift in dense correspondence and matching?

### Takeaway
For frozen DINOv2 features, robustness rises steeply with size. ViT-S is by far the weakest on OOD benchmarks. Leading robust matchers (RoMa, RoMa v2) use a frozen large encoder (DINOv2 or DINOv3 ViT-L) and attribute robustness to it. Of the capacity changes considered here, a larger frozen or lightly-LoRA'd backbone has the best evidence base.

### Cited Findings
- **DINOv2 linear probes on frozen features (Table 6).** Scores by size, from extracted PDF text (check against the original table):

  | Backbone | ImageNet-A | ImageNet-R |
  |---|---|---|
  | ViT-S/14 | 33.5 | 53.7 |
  | ViT-B/14 | 55.1 | 63.3 |
  | ViT-L/14 | 71.3 | 74.4 |
  | ViT-g/14 | 75.9 | 78.8 |

  — [DINOv2, arXiv 2304.07193](https://arxiv.org/pdf/2304.07193)
- **Frozen coarse features for matching (RoMa, MegaDepth).** A linear layer on frozen features gave:
  - VGG19: end-point error (EPE) 87.6, robustness 43.2%
  - ResNet50: EPE 60.2, robustness 57.5%
  - DINOv2: EPE 27.1, robustness 85.6%

  RoMa keeps DINOv2 frozen throughout training, citing reduced overfitting, and adds a ConvNet for fine features. It reports WxBS mAA@10px of 80.1 vs 58.9 for DKM (about 36% better). It does not report a fine-tuned DINOv2 variant. — [RoMa, arXiv 2305.15404](https://arxiv.org/html/2305.15404v2)
- **RoMa v2.** Reports state-of-the-art robustness across many benchmarks. A secondary source says its coarse matcher uses a frozen DINOv3 ViT-L and trains coarse and fine stages separately; I have not verified this in the paper. — [RoMa v2, arXiv 2511.15706](https://arxiv.org/html/2511.15706v2); [secondary summary](https://raw.githubusercontent.com/changh95/visual-slam-roadmap/main/level-05-deep-learning/roma-v2.md)
- **BEV robustness by size.** In the BEV study above, LoRA ViT-L was both more accurate (43.4 vs 42.3 mIoU) and more robust to corruptions than LoRA ViT-B. — [arXiv 2409.10228](https://arxiv.org/html/2409.10228)
- **Probe3D.** Found DINOv2 the strongest at 3D-aware properties among foundation models. The supplement notes that the register variant (ViT-B/14-reg) was slightly worse than classic DINOv2. — [Probe3D supplement, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Banani_Probing_the_3D_CVPR_2024_supplemental.pdf)
- **DINOv3 claims.** Significantly better dense feature maps than DINOv2, attributed to Gram anchoring. — [DINOv3, arXiv 2508.10104](https://arxiv.org/pdf/2508.10104)
- **GIM and data diversity.** GIM argues that learned matchers generalise poorly to in-the-wild images mainly because of limited training-data diversity. Self-training on 50 hours of YouTube video improved zero-shot matching by 8.4 to 18.1% (relative) across three different architectures. This is a data-diversity effect, not a capacity effect. — [GIM, arXiv 2402.11095](https://arxiv.org/abs/2402.11095)

### Inferences
- Moving from ViT-S/14-reg to ViT-B or ViT-L (DINOv2 or DINOv3, still frozen) is the "more capacity" change most likely to help. The added capacity is pretrained capacity that the single map cannot overfit, because it is frozen. The ImageNet-A gap from S to L (33.5 to 71.3) is large. Rendered lunar terrain is far outside the pretraining data, so the absolute benefit there is unknown, but the direction is well supported.
- The DINOv3 satellite ViT-L (top-down Earth imagery) may suit the map branch, and the web-trained ViT-L may suit the panorama branch. This has not been tested for lunar shaded relief, and Earth satellite imagery at 0.6 m/px differs from 5 m/px lunar shading.
- GIM implies that diversity of training data matters more than model architecture for matcher generalisation. With one map, the analogue is synthetic diversity: re-rendered maps, varied sun angles, other DEM tiles if the competition rules allow.

### Gaps
- No per-size (S/B/L/g) ablation of a dense matcher under domain shift was found. RoMa, RoMa v2 and MASt3R appear to use only ViT-L, and I found no size ablation for them.
- Probe3D's per-size correspondence numbers were not retrieved.

## Q3. Learned matchers and correlation heads (cross-attention, HC-Net, CCVPE, FG2) vs plain correlation

### Takeaway
On VIGOR, learned fine-grained matchers improve cross-area error over earlier methods. Every method still shows a same-area to cross-area gap, and the gap explodes when the search region grows. RoMa's evidence is that a transformer decoder helps on top of frozen robust features, with ConvNet decoders blamed for overfitting to locality and resolution. The evidence does not show that a heavier matcher fixes a domain gap originating in the features.

### Cited Findings
- **VIGOR mean / median error (m).** Numbers come from different papers and protocols:
  - FG2, known orientation: same-area 2.18 / 1.18, cross-area 2.74 / 1.52. The authors claim a 28% lower cross-area mean error than the prior state of the art. — [FG2 CVPR 2025 supplement](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Xia_FG2_Fine-Grained_Cross-View_CVPR_2025_supplemental.pdf); [FG2 paper](https://arxiv.org/abs/2503.18725)
  - HC-Net: same-area about 2.65, cross-area about 3.35. It claims 21.3% and 32.4% lower error than prior methods. — [HC-Net repo](https://gitee.com/xdjiangkai/HC-Net); [alphaxiv summary](https://www.alphaxiv.org/zh/overview/2308.16906)
  - CCVPE, cross-area: 4.97 / 1.68, vs HC-Net 3.36 / 1.59 in the same table. — [Slice-Loc, arXiv 2508.05369](https://arxiv.org/pdf/2508.05369)
- **Wide-area setting.** With larger aerial mosaics (VIGOR-Pro), FG2's mean error was reported as 9.76 m same-area vs 38.41 m cross-area. — [Beyond Local Refinement, arXiv 2611.04759](https://arxiv.org/pdf/2611.04759)
- **CROSS (DINOv2-based).** Reports 2.25 / 1.22 m mean / median on VIGOR cross-area with unknown orientation. — [arXiv 2607.12429](https://arxiv.org/pdf/2607.12429)
- **RoMa ablation (100-PCK at 1/3/5 px, lower is better).**
  - Transformer decoder in the full system: 13.1 / 4.0 / 2.7
  - ConvNet decoder: 14.0 / 4.9 / 3.5
  - With regression instead of classification, the transformer changed little (14.4 / 5.4 / 4.1 vs 14.5 / 5.4 / 4.5).

  The authors' rationale that ConvNet decoders overfit to resolution and locality is stated, not quantified. — [RoMa, arXiv 2305.15404](https://arxiv.org/html/2305.15404v2)
- **Cross-area self-distillation.** Adapting fine-grained cross-view localisers to a new area with weak supervision (ground-aerial pairs without precise positions) improves cross-area accuracy. This treats the gap as a domain-adaptation problem. — [arXiv 2406.00474](https://arxiv.org/pdf/2406.00474)

### Inferences
- The 4x same-to-cross-area blow-up for FG2 on wide-area VIGOR-Pro resembles the user's situation: a whole-map search on an unseen map. Learned matchers do not remove this gap.
- A cross-attention matcher trained on one map can learn map-specific priors, such as typical crater layouts or the training sun direction, and so add memorisation risk. It is more defensible once the features are robust (larger frozen backbone) and the matcher is regularised. RoMa's gains came with the backbone kept frozen.
- Test-time self-training or pseudo-labelling on the unlabelled test map, which the repo history says is already explored, has direct support (arXiv 2406.00474, GIM). It may help more than added architecture.

### Gaps
- No head-to-head study of plain correlation vs cross-attention under a fixed backbone with cross-area evaluation was found.
- FG2's unknown-orientation same-area / cross-area numbers were not retrieved.

## Q4. Overfitting with a single training environment: single-domain generalisation, sim-to-real, domain randomisation

### Takeaway
The single-domain generalisation (single-DG) literature identifies data and augmentation diversity, low model sensitivity to domain-specific (for example spectral or appearance) cues, and keeping pretrained representations intact as the main levers. Capacity is not a primary lever. Domain randomisation shows that wide randomisation of rendering parameters lets a model trained only on synthetic data transfer to a new domain.

### Cited Findings
- **Domain randomisation.** Randomising textures, lighting and so on in a simple simulator, with enough variation, allowed a detector trained only on synthetic images to work on real images. No real-image pretraining was needed. — [Tobin et al., arXiv 1703.06907](https://arxiv.org/abs/1703.06907v1)
- **Single-source DG.** Most explicit DG regularisers need several source domains, so augmentation is the main tool when only one is available. Existing augmentations are often model-agnostic or give limited OOD coverage. Lower sensitivity to frequency-domain perturbations correlated with better single-DG performance, which motivated spectral adversarial augmentation. — [When Neural Networks Fail to Generalize, arXiv 2212.00850](https://arxiv.org/pdf/2212.00850)
- **Augmentation itself can be overfit.** Standard augmentations underuse augmented examples by overfitting to them. — [Untapped Potential of Data Augmentation, arXiv 2007.04662](https://arxiv.org/pdf/2007.04662)
- **Survey framing.** DG surveys treat single-source DG as a distinct, harder setting. — [Zhou et al., DG survey, arXiv 2103.02503](https://arxiv.org/pdf/2103.02503)
- **More environments help.** CV-Cities found that more training cities improved held-out-city precision. — [alphaxiv 2411.12431](https://www.alphaxiv.org/overview/2411.12431)
- **LoRA rank as a capacity dial.** Performance stopped improving (BEV) or degraded (Archaeoscape terrain) beyond moderate rank. — [arXiv 2409.10228](https://arxiv.org/html/2409.10228); [arXiv 2412.05203](https://arxiv.org/pdf/2412.05203)

### Inferences
- The lunar setup maps onto domain randomisation. Sun azimuth and elevation, albedo or shading gamma, map contrast and blur, DEM-derived relief exaggeration, and rotating or mirroring the map (with matching panorama transforms) are the "textures" to randomise. Commit history shows N-S mirror augmentation and lighting robustness are already in use. Widening them is likely worth more than adding parameters.
- Treat capacity as a quantity to control. Any added trainable capacity (bigger heads, LoRA rank, transformer matcher) should be judged by the gap between a held-out region of the training map, ideally a second rendered map, and the training region. Training loss is not a valid guide.

### Gaps
- No single-DG paper specifically on cross-view or map-based localisation was found.
- No lunar-specific DG study was found.

## Q5. Practical recommendation: which higher-capacity change is most likely to help, and what risks to control

### Takeaway
The evidence does not support "the architecture is not complex enough" as the main cause. A frozen ViT-S with 0.21M head parameters that fits the training map well but fails on a new map is showing a domain or memorisation gap, not underfitting. Of the possible higher-capacity changes, the best supported is a larger frozen backbone (DINOv2 ViT-B/L, or DINOv3 ViT-L, possibly the SAT-493M variant for the map), optionally with low-rank LoRA (rank 8 to 32) trained LP-FT style and WiSE-interpolated. Full fine-tuning and large learned matchers trained on one map are the riskiest options.

### Cited Findings
- Larger frozen DINOv2 is much more robust to OOD data (ImageNet-A: S 33.5, B 55.1, L 71.3, g 75.9). — [DINOv2](https://arxiv.org/pdf/2304.07193)
- Frozen large foundation features underpin the most robust dense matchers (RoMa, RoMa v2). — [RoMa](https://arxiv.org/html/2305.15404v2); [RoMa v2](https://arxiv.org/html/2511.15706v2)
- LoRA beats full fine-tuning on DINOv2 with about 1% of the parameters, and ViT-L with LoRA beats ViT-B. — [arXiv 2409.10228](https://arxiv.org/html/2409.10228)
- LP-FT and WiSE-FT reduce OOD losses from fine-tuning. — [Kumar et al.](https://arxiv.org/abs/2202.10054); [WiSE-FT](https://arxiv.org/abs/2109.01903v2)
- Diversity of data beats architecture changes for matcher generalisation. — [GIM](https://arxiv.org/abs/2402.11095)

### Inferences (recommendations, not established findings)
1. **Diagnose before adding capacity.** Build a proxy for the unseen map: hold out a spatially disjoint block of the training map, or better, render or obtain a second map with different terrain or illumination. Report train-region vs held-out-region error. If the held-out error is already poor, the problem is generalisation and extra trainable capacity will most likely make it worse.
2. **Cheap fixes for preprocessing coupled to the training map.** Fit the PCA or whitening on the test map's own features (transductive, label-free), or on both maps together, or replace it with per-map standardisation. Compare test results against the training-only PCA. This is the most direct suspect for single-map coupling in the current design.
3. **Backbone swap, kept frozen.** Change ViT-S/14-reg to ViT-B/14 or ViT-L/14 (DINOv2) or DINOv3 ViT-L/16, and test the SAT-493M variant on the map branch. Keep the head size fixed so only pretrained capacity changes. Probe3D suggests trying the non-register variant too. Expect higher compute and memory for whole-map feature tiling; ViT-L costs roughly 4 to 5x ViT-S in compute (estimate, not cited).
4. **Only then add adaptation.** Use LoRA rank 4 to 16 on the last few blocks, with LP-FT (train the head first). Then WiSE-interpolate between frozen and adapted weights, choosing the mixing coefficient on the held-out map or region, never on the training region.
5. **Matcher or head capacity last.** A cross-attention matcher should be tried only with a frozen robust backbone and strong augmentation, and judged only on the held-out proxy.
6. **Risks to control:**
   - Selecting models on training-map validation, which is the same domain and leaks.
   - The PCA basis or normalisation statistics silently fit to the training map.
   - Learned sun or shading priors from the training renders.
   - LoRA rank creep.
   - Full fine-tuning distorting features (Kumar et al.).
   - Compute-induced reductions in feature resolution: larger patch size or lower map sampling can cost the precision a larger model gains.
   - Comparing many variants on one small proxy, which overfits that proxy.
7. **Complements that do not add model capacity but have strong support:** wider rendering and illumination randomisation (domain randomisation), and self-training or pseudo-labels on the unlabelled test map (GIM; arXiv 2406.00474).

### Gaps
- No direct empirical evidence was found for DINOv2/v3 features on rendered lunar shaded-relief maps. All transfer claims to this domain are inferences.
- Compute and latency costs of ViT-L whole-map tiling for this specific pipeline were not researched.
- Whether competition rules allow transductive use of the test map (PCA refit, self-training) was not checked.
