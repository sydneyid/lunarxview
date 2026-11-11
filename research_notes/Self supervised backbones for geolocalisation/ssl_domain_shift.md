# Robustness of self-supervised vision features (DINOv2/v3, DINO, MAE, iBOT, CLIP) vs supervised ImageNet features under domain shift

Scope note: research done 2026-11-11 with about 20 search/fetch calls. Numbers marked "(search snippet)" came from search-engine summaries of the primary source and were not re-read in the full text. Items marked "(prior knowledge, not re-verified)" come from background knowledge and have only a canonical link. The project context is a ResNet-34 that generalises poorly from one synthetic lunar region to another. The test region has a darker map, smoother and larger relief, and stronger side-lighting.

## Q1. OOD and domain-generalisation benchmarks: DINOv2 and other SSL/VLM backbones vs supervised

### Takeaway
Frozen or lightly adapted foundation backbones (DINOv2, EVA02-CLIP) clearly beat supervised-ImageNet CNNs on synthetic-to-real segmentation, GTA5 -> Cityscapes/BDD/Mapillary being the standard example. That is the closest published analogue to "train on rendered region A, test on region B". On classification DG suites the picture is mixed. SSL alone (MAE, DINOv1) is not inherently more robust than supervised training; the benefit comes from scale, data curation and objective. For segmentation-style DG, CLIP-type vision-language encoders are as good as DINOv2 or slightly better.

### Cited Findings
- **Rein (Wei et al., CVPR 2024, "Stronger, Fewer, & Superior: Harnessing Vision Foundation Models for Domain Generalized Semantic Segmentation", arXiv 2312.04265).** With a frozen DINOv2-L plus about 3M trainable "Rein" adapter parameters, trained on GTAV and tested on Cityscapes/BDD/Mapillary, it reaches 66.4 / 60.4 / 66.1 (avg 64.3). Full fine-tuning averages 61.7 and a frozen backbone alone 61.1. Fully fine-tuning the foundation model therefore generalises worse than freezing it plus a light adapter (search snippet). The repo lists 66.7 mIoU for GTAV -> Cityscapes, a small inconsistency with the paper. With GTAV+Synthia as sources, Rein reaches avg 65.2 vs 63.4 for frozen DINOv2. Training on synthetic data only (UrbanSyn+GTAV+Synthia) gave 78.4% mIoU on Cityscapes. — [arXiv](https://arxiv.org/abs/2312.04265); [CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Wei_Stronger_Fewer__Superior_Harnessing_Vision_Foundation_Models_for_Domain_CVPR_2024_paper.pdf); [code](https://github.com/w1oves/rein)
  - For contrast, the classic ResNet-based DG segmentation methods of that era scored mostly in the 40s mIoU on GTAV -> Cityscapes. This is prior knowledge, not re-verified this session; the Rein paper's tables list these baselines.
- **VLTSeg (Hümmer, Schwonberg, Zhou et al., arXiv 2312.02021, 2023/24).** It uses an EVA02-CLIP-L encoder with a Mask2Former head. The authors report that vision-language pretraining beats both supervised and self-supervised vision-only pretraining for DG segmentation. It reaches 65.6 mIoU on GTA5 -> Cityscapes and a 63.5 average across Cityscapes/BDD/Mapillary, and claims +7.6 points absolute over the previous state of the art on GTA5 -> Cityscapes. Cityscapes -> ACDC (adverse weather and night) is 76.5 (v2) or 77.9 (v3). Numbers differ between arXiv versions (search snippet). — [arXiv](https://arxiv.org/abs/2312.02021)
- A UDA study found that swapping MiT-B5 for EVA02-CLIP-L changes method rankings, with DACS gaining about 10 mIoU (search snippet, cited inside VLTSeg-related results). Later methods report synthetic-to-real averages of 67.07 (DPMFormer, EVA02-L) and 68.2 (MFuser). — [DPMFormer arXiv 2512.03508](https://arxiv.org/abs/2512.03508); [arXiv 2504.03193](https://arxiv.org/abs/2504.03193)
- **DINOv2 paper (Oquab et al., TMLR 2024, arXiv 2304.07193), robustness table (linear probe on frozen features, 224px):**

  | Model | Data | IN-A | IN-R | IN-Sketch |
  |---|---|---|---|---|
  | MAE ViT-H/14 | IN-1k | 10.2 | 34.4 | 21.9 |
  | DINO ViT-B/8 | IN-1k | 23.9 | 37.0 | 25.5 |
  | iBOT ViT-L/16 | IN-22k | 41.5 | 51.0 | 38.5 |
  | DINOv2 ViT-S/14 | LVD-142M | 33.5 | 53.7 | 41.2 |
  | DINOv2 ViT-B/14 | LVD-142M | 55.1 | 63.3 | 50.6 |
  | DINOv2 ViT-L/14 | LVD-142M | 71.3 | 74.4 | 59.3 |
  | DINOv2 ViT-g/14 | LVD-142M | 75.9 | 78.8 | 62.5 |
  | OpenCLIP ViT-G/14 | LAION-2B | 63.8 | 87.8 | 66.4 |

  The table has no supervised baseline. DINOv2-g beats OpenCLIP-G on IN-A but trails it on IN-R and Sketch. Robustness grows strongly with model size: ViT-S is far weaker than ViT-L/g. Frozen MAE features are very poor OOD under linear probing. — [arXiv HTML](https://arxiv.org/html/2304.07193)
- **Kim et al., "A Broad Study of Pre-training for Domain Generalization and Adaptation" (ECCV 2022, arXiv 2203.11819).** Pre-training choice (architecture and data scale) dominates DG/DA outcomes. The authors argue DG benchmarks over-rely on supervised ImageNet ResNet-50. — [arXiv](https://arxiv.org/abs/2203.11819)
- **Yu et al., "An Empirical Study on Distribution Shift Robustness From the Perspective of Pre-Training and Data Augmentation" (arXiv 2205.12753, 2022).** For ViTs, SSL gives "not much benefit over supervised" on iWildCam and DomainNet. Supervised R50 pretrained on IN-21k beat its ViT counterpart there. MoCo-R50 beats supervised R50 only when pretraining data is limited (search snippet). — [arXiv](https://arxiv.org/abs/2205.12753)
- A study reports SSL robustness is not uniformly better and that results under downstream corruptions differ from other shift types (search snippet; title asks "Is self-supervised learning more robust?"). — [arXiv 2206.05259](https://arxiv.org/abs/2206.05259)
- CLIP's "effective robustness" on ImageNet-R/Sketch/ObjectNet relative to supervised ImageNet models is large and is attributed mainly to training-data diversity (prior knowledge, not re-verified: Radford et al., ICML 2021; and Fang et al., "Data Determines Distributional Robustness in CLIP", ICML 2022). — [CLIP arXiv 2103.00020](https://arxiv.org/abs/2103.00020); [Fang et al. arXiv 2205.01397](https://arxiv.org/abs/2205.01397)
- **DINOv3 (Siméoni et al., Meta, arXiv 2508.10104, Aug 2025).** It introduces "Gram anchoring" to stop dense-feature degradation during long training. The authors claim dense features "significantly surpass" prior self- and weakly-supervised models, with a released family of ViTs and ConvNeXts plus a satellite-trained backbone (SAT-493M, Maxar 0.6 m RGB). I could not retrieve the paper's OOD tables (IN-R/Sketch/ObjectNet) this session. — [arXiv](https://arxiv.org/abs/2508.10104); [Meta blog](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/); [HF model card sat493m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m)

### Inferences
- The most transferable lesson for the lunar case comes from Rein. Freezing a large foundation backbone and training a small adapter or head gave better cross-domain results than fully fine-tuning it. Full fine-tuning on a narrow synthetic source erodes the generic features. If DINOv2 is tried, freeze it or use PEFT/LoRA with a low learning rate, rather than fine-tuning end-to-end like the ResNet-34.
- Gains depend strongly on model size (ViT-S << ViT-L in robustness). A DINOv2 ViT-S/14 may not be clearly better than a well-augmented ResNet-34. ViT-B or ViT-L is the realistic minimum for a meaningful test.
- All of these benchmarks are colour natural images. None involves grayscale planetary renders, so how far the results carry over is uncertain.

### Gaps
- No head-to-head DINOv2 vs supervised ResNet on DomainNet/WILDS was found in this session. The DINOv2 paper's robustness table omits supervised baselines.
- DINOv3 OOD numbers vs DINOv2 were not retrieved.

## Q2. Grayscale and single-channel input; normalisation pitfalls; texture vs shape bias

### Takeaway
The standard practice is to replicate the grey channel to 3 channels and apply ImageNet mean/std. Medical and scientific studies show this works acceptably for frozen DINOv2. Performance relative to ImageNet-supervised models is mixed on clinical data that looks unlike natural images. SSL and VLM transformers, DINOv2 especially, are measurably more shape- and configuration-sensitive than supervised CNNs. That bias favours generalisation when texture or albedo statistics shift.

### Cited Findings
- **Huang et al., "Evaluating General Purpose Vision Foundation Models for Medical Image Analysis: An Experimental Study of DINOv2 on Radiology Benchmarks" (arXiv 2312.02366, 2023).** Frozen DINOv2 features are useful "out of the box" without fine-tuning the encoder, which matters in low-data regimes (search snippet). — [arXiv](https://arxiv.org/abs/2312.02366)
- **Glioma grading on brain MRI with DINOv2 (arXiv 2402.07595, 2024).** DINOv2 was "not as strong as ImageNet-based pre-trained models" on the clinical dataset. On public datasets it generally outperformed the others, especially when frozen. The authors conclude it suits data "resembling natural images" (search snippet). — [arXiv](https://arxiv.org/abs/2402.07595)
- A chest-radiograph study reported that SSL pretraining on non-medical images outperformed supervised ImageNet pretraining across six datasets and 20 findings (search snippet; this is the RWTH Aachen record, and I could not confirm whether the authors are Arasteh et al.). — [RWTH pdf](https://publications.rwth-aachen.de/record/982684/files/982684.pdf)
- Common pipeline: single- or multi-channel medical slices are "often converted to 3-channel RGB and normalized with ImageNet mean and std" (secondary aggregator). Some CT models instead retrain DINOv2 with in_chans=1, which gives up the pretrained weights. — [EmergentMind summary](https://www.emergentmind.com/topics/dinov2-based-medical-slice-transformer); [HF Finetuned-DINOv2-Chest-CT](https://huggingface.co/Kentucky-Open-Science/Finetuned-DINOv2-Chest-CT)
- **Brondolo & Beaussant, "DINOv2 Rocks Geological Image Analysis" (arXiv 2407.18100, 2024).** A non-fine-tuned DINOv2 shows strong classification performance on CT scans of rock samples, which lie outside its training distribution. LoRA-tuned DINOv2 "excels in out-of-distribution segmentation" and beat the other methods, including ResNet152-based models, on multi-class tasks. The authors argue supervised ResNet152 features are "overspecialized" and harder to adapt to OOD data. — [arXiv](https://arxiv.org/abs/2407.18100)
- **Shape bias.** CLIP models show a smaller texture bias than supervised models on cue-conflict images, with up to 46.4% shape bias for a CLIP ViT. A 22B ViT reached about 87%, which suggests scale matters (Vishniakov et al., "ConvNet vs Transformer, Supervised vs CLIP: Beyond ImageNet Accuracy", arXiv 2311.09215, ICML 2024). — [arXiv](https://arxiv.org/abs/2311.09215)
- **Doshi et al. (NeurIPS 2025, "Visual Anagrams Reveal Hidden Differences in Holistic Shape Processing", arXiv 2507.00493).** Across 86 models, SSL and language-aligned transformers (DINOv2, EVA-CLIP) rank highest on the "Configural Shape Score", above supervised models of similar accuracy. — [arXiv](https://arxiv.org/abs/2507.00493)
- MAE and CLIP outperform supervised baselines on a gestalt/global-shape test (DiSRT). The authors caution that cue-conflict paradigms can confuse texture insensitivity with structural understanding. — [arXiv 2506.00718](https://arxiv.org/abs/2506.00718)
- The DINO ResNet-50 was an outlier, becoming more shape-biased on novel stimuli (arXiv 2202.08340). — [arXiv](https://arxiv.org/abs/2202.08340)

### Inferences
- For lunar grayscale renders, the practical choices are: (a) replicate to 3 channels and use ImageNet mean/std, which is the default and is tested in the medical/CT papers above; or (b) per-image or per-dataset standardisation before replication. Option (b) may help when the test map is globally darker, but that is untested here. The darker test map is partly a global intensity shift. A frozen ViT with fixed ImageNet normalisation will see shifted inputs, so per-image standardisation, histogram matching or brightness/contrast augmentation should be tested alongside any backbone swap.
- A higher shape/configuration bias plausibly helps when albedo, darkness and texture change while terrain geometry and skyline shape are what matter. That is an inference; no lunar result tests it.
- Clinical MRI results show DINOv2 can lose to ImageNet-supervised models on very non-natural modalities. Lunar renders are closer to natural photos than MRI is (shading, perspective, horizon), but are still monochrome and texture-poor.

### Gaps
- No study was found that directly compares channel replication with averaging the patch-embedding weights to accept one channel (in_chans=1) for pretrained DINOv2.
- No shape-bias study on grayscale inputs specifically.

## Q3. Rendered/synthetic imagery and lighting changes (illumination invariance, matching)

### Takeaway
DINOv2 coarse features are markedly more robust than ResNet/VGG features for wide-baseline correspondence. That makes them the backbone of the leading dense matcher (RoMa), which also handles extreme illumination and season change. Controlled probes show DINOv2/v3 embeddings contain a sizeable lighting-dependent subspace. DINOv2 alone also lacks fine localisation, so matchers pair it with a CNN for fine detail. Synthetic-to-real evidence (Q1) favours frozen foundation backbones.

### Cited Findings
- **RoMa (Edstedt et al., CVPR 2024, arXiv 2305.15404).** Frozen-feature test on MegaDepth: DINOv2 "robustness" is 85.6% vs ResNet-50 57.5% vs VGG19 43.2%, and endpoint error is 27.1 vs 60.2 vs 87.6. The authors keep DINOv2 frozen to reduce overfitting. They state DINOv2 "cannot provide fine features", so RoMa adds a ConvNet fine-feature pyramid. They report robustness to extreme illumination and season changes on WxBS (search snippet and supplement). — [arXiv](https://arxiv.org/abs/2305.15404); [CVPR supplement](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Edstedt_RoMa_Robust_Dense_CVPR_2024_supplemental.pdf)
- **El Banani et al., "Probing the 3D Awareness of Visual Foundation Models" (CVPR 2024, arXiv 2404.08636).** It probes depth, surface normals (NYUv2) and multiview correspondence (ScanNet) across foundation models, including DINOv2 B/14, L/14 and B/14 with registers. Secondary sources say DINOv2 does well on these properties. I did not retrieve the exact numbers. — [CVPR](https://openaccess.thecvf.com/content/CVPR2024/html/Banani_Probing_the_3D_Awareness_of_Visual_Foundation_Models_CVPR_2024_paper.html)
- **Lighting-sensitivity probe (NeurIPS 2025 workshop, "Probing the lighting sensitivity of image encoders with repeat drone imagery: A case study of plant height estimation").** The same site was imaged at three times of day. For DINOv2 and DINOv3, canopy-height prediction stayed stable until more than 80% of the lighting-variance subspace was projected out, then degraded sharply. DINOv3-SAT kept about 1 cm lower error than DINOv2 until the lighting subspace was fully removed. Embeddings therefore carry a substantial lighting-dependent component, and its last part still holds useful texture cues. — [NeurIPS listing](https://neurips.cc/virtual/2025/128741)
- **DINOLight (arXiv 2603.12579, 2026)** uses DINOv2 as a prior for ambient-light and shadow normalisation. The authors report DINOv2 extracts semantic and geometric information from degraded, unevenly lit images. A secondary summary, not verified, says deep DINOv2 layers are more lighting-invariant and shallow layers more lighting-dependent. — [arXiv](https://arxiv.org/abs/2603.12579)
- Planetary matching under sun-angle change. Georgakis & Ansar (JPL, 2024) learn illumination-invariant features for lunar south-pole imagery with LoFTR, not DINOv2. An MIT thesis (Mitchell, 2025) targets sun-angle sensitivity in orbital-map terrain-relative navigation (TRN), validated on Mars and JPL field data. Neither uses DINOv2. — [Georgakis pdf](https://seal.ae.gatech.edu/sites/default/files/2024-09/GeorgakisGeorgios.pdf); [MIT DSpace](https://dspace.mit.edu/handle/1721.1/165184)

### Inferences
- The test region's "stronger side-lighting" changes shadow geometry, not just brightness. DINOv2's evidence is for correspondence under natural illumination change: robust at the coarse level, with a measurable lighting subspace. Hard lunar shadows (no atmosphere, binary shadows) are more extreme than WxBS or drone time-of-day changes. Expect improvement but not invariance. Sun-azimuth/elevation randomisation in rendering is probably still necessary.
- Deeper DINOv2 layers may be more lighting-invariant. If confirmed, use the last-layer features (or a mix weighted toward deeper layers) for region-transfer tasks. This rests on an unverified secondary summary.

### Gaps
- No real-to-sim (render) correspondence or segmentation study with DINOv2 on planetary-style renders was found.
- No quantitative DINOv2 result was found under controlled sun-elevation sweeps (e.g. rendered terrain with varying sun angle).

## Q4. Planetary-science uses of DINOv2/MAE features

### Takeaway
Uptake is recent (2025-2026) and mostly Mars-focused: crater retrieval and detection, landslide mapping, orbital foundation models. In crater retrieval, DINOv2 beats MAE and CLIP but trails the satellite-trained DINOv3. In-domain Mars pretraining (MOMO) beats ImageNet pretraining, mainly on segmentation. I found no peer-reviewed DINOv2 work on lunar absolute localisation or lunar skyline matching. KANLoc (2026) uses "DINO" descriptors for coarse map-tile retrieval in planetary localisation.

### Cited Findings
- **CraterBench-R (CVPR 2026, arXiv 2604.06245): instance-level crater retrieval on Mars CTX.** DINOv2 ViT-B/14 scores below DINOv3_sat but well above MAE and CLIP. The authors note the benchmark is Mars CTX only, so lunar generalisation is untested (search snippet; exact numbers not retrieved because the notes page returned 404). — [arXiv](https://arxiv.org/abs/2604.06245)
- **He, Liu & Tong (EGU 2026 abstract EGU26-21347)** use DINOv2 features with positive/negative prototypes to filter crater candidates and report reliable Martian crater detection down to about 50 m. — [EGU abstract](https://meetingorganizer.copernicus.org/EGU26/EGU26-21347.html)
- A 2026 Planetary Science Journal paper uses DINOv2 feature fusion for Martian landslide mapping (search snippet; details not retrieved). — [AstroExplorer](https://www.astroexplorer.org/details/psjae5dc7f8)
- **MOMO: Mars Orbital Model (arXiv 2604.02719, 2026)** reports beating ImageNet pretraining, Earth-observation foundation models and sensor-specific pretraining, with the clearest gains on segmentation and comparable results on classification. It cites a study in which in-domain pretraining on about 1M CTX patches beat ImageNet on some tasks. — [alphaXiv](https://www.alphaxiv.org/abs/2604.02719)
- A contrastive SSL study on Mars imagery reports +3.06% classification accuracy over supervised training using only 10% of labels (arXiv 2210.09234; title and setup unconfirmed). — [arXiv](https://arxiv.org/abs/2210.09234)
- Panambur et al. (CVPR EarthVision workshop 2022) use self-supervised deep clustering on Mastcam images to find geologically meaningful terrain categories. — [arXiv 2204.09854](https://arxiv.org/abs/2204.09854)
- **KANLoc (arXiv 2602.06968, 2026)** uses DINO descriptors to retrieve the top-K map tiles for coarse localisation, then regresses pose with a KAN and fuses absolute fixes into bundle adjustment to limit visual-odometry (VO) drift. The DINO version (v1/v2) was not confirmed. — [arXiv](https://arxiv.org/abs/2602.06968)
- A lunar crater-detection paper with a vision-language model (OWLv2, arXiv 2601.07795, 2026) reports false positives in rugged terrain. — [arXiv](https://arxiv.org/abs/2601.07795)
- Lunar rover cross-view localisation (BUAA, 2024) projects rover features to a bird's-eye view and correlates them with orbital imagery. Backbone details were not retrieved. — [BUAA record](https://research.buaa.edu.cn/en/publications/lunar-rover-cross-view-localization-through-integration-of-rover-/)
- **DINOv3-SAT:** Meta reports that, compared with DINOv2, it cut canopy-height mean error in a Kenyan region from 4.1 m to 1.2 m. GEO-Bench classification mean is 79.6 (ViT-L) and 81.1 (ViT-7B) (model card/blog figures). — [Meta blog](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/); [HF card](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m)
- Remote sensing more broadly: a 2025 study found general-purpose encoders (iBOT, DINOv2) stay competitive with remote-sensing-specific foundation models, with frozen vs fine-tuned rankings depending on the task (search snippet). — [alphaXiv 2510.17014](https://www.alphaxiv.org/overview/2510.17014)

### Inferences
- For overhead/orbital lunar maps, DINOv3-SAT is the most relevant off-the-shelf candidate given its CraterBench-R ranking. For ground-level horizon/panorama views, natural-image DINOv2/v3 (LVD) is likely closer to the domain. This is an inference; no lunar study compares them.
- Existing planetary DINOv2 results are on Mars imagery (CTX/HiRISE), which, like lunar imagery, is grayscale-ish and texture-poor. That is moderately encouraging but not direct evidence for synthetic lunar renders.

### Gaps
- No DINOv2/MAE study of lunar surface-perspective geolocalisation or skyline matching was found.
- Exact CraterBench-R numbers were not retrieved.

## Q5. DINOv2 failure modes relevant to thin structures such as a skyline

### Takeaway
There are three relevant issues. First, high-norm artefact tokens in background regions; registers (or test-time registers) fix them. Second, coarse 14-px patches (16-px in DINOv3) give low-resolution features; RoMa adds a CNN for fine detail, and learned upsamplers (FeatUp, LoftUp) exist. Third, positional-embedding interpolation when changing input resolution. For a one-pixel-scale skyline edge, a pure DINOv2 patch grid is too coarse, and a hybrid ViT-coarse plus CNN-fine design is the evidence-backed pattern.

### Cited Findings
- **Darcet et al., "Vision Transformers Need Registers" (ICLR 2024, arXiv 2309.16588).** DINOv2 (and supervised DeiT-III and OpenCLIP) produce high-norm tokens "in low-informative background areas" that the model repurposes for global computation, causing attention-map artefacts. Adding learnable register tokens "largely removes" them and improves local feature maps without hurting representation quality. — [arXiv](https://arxiv.org/abs/2309.16588)
- One measurement puts the share of DINOv2 tokens with norm >150 at about 2.37% (search snippet; source paper in that results set, likely arXiv 2603.25803). — [arXiv 2603.25803](https://arxiv.org/abs/2603.25803)
- **"Vision Transformers Don't Need Trained Registers" (arXiv 2506.08010, 2025):** registers can be added at test time without retraining. — [arXiv](https://arxiv.org/abs/2506.08010)
- **A 2026 cross-architectural reassessment ("Do All Vision Transformers Need Registers?", arXiv 2603.25803)** revisits which ViTs show these outliers. — [arXiv](https://arxiv.org/abs/2603.25803)
- **Low resolution.** RoMa states DINOv2 "cannot provide fine features" and uses a CNN for fine matching (see Q3). DINOv2 pretraining ends with a short 518x518 high-resolution phase, with patch size 14 chosen in ablations for small gains (kNN 78.7 -> 78.9). — [DINOv2 arXiv](https://arxiv.org/html/2304.07193); [RoMa](https://arxiv.org/abs/2305.15404)
- **LoftUp (Huang et al., ICCV 2025, arXiv 2504.14032)** is a coordinate-based cross-attention feature upsampler for foundation models. It produces sharper maps than bilinear, resize-conv, LIIF, LiFT and FeatUp. On Cityscapes at 224px it scored about 44.7 vs 33.5 for FeatUp (CLIP/RADIO backbones, supplement). The UPLiFT (CVPR 2026) supplement reports FeatUp-JBU is more than 500x slower at inference and that LoftUp's DINOv2-S weights differ from the Hugging Face distribution. — [ICCV](https://openaccess.thecvf.com/content/ICCV2025/html/Huang_LoftUp_Learning_a_Coordinate-Based_Feature_Upsampler_for_Vision_Foundation_Models_ICCV_2025_paper.html); [UPLiFT supp](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Walmer_UPLiFT_Efficient_Pixel-Dense_CVPR_2026_supplemental.pdf)
- DINOv3 adds Gram anchoring specifically to keep dense features from degrading over long training, plus post-hoc resolution flexibility. — [arXiv 2508.10104](https://arxiv.org/abs/2508.10104)

### Inferences
- For skyline extraction or panorama-to-render comparison, the expected-best design keeps a light CNN or the input image for pixel-precise edges. Use DINOv2-with-registers (or DINOv3) features for coarse, domain-robust semantics. Fuse them, as RoMa does, rather than replacing the ResNet-34 wholesale.
- Sky regions are exactly the "low-information background" where high-norm artefact tokens appear. Without registers they could corrupt features right at the skyline boundary, so use `dinov2_vit*14_reg` checkpoints.
- Positional-embedding interpolation: DINOv2 interpolates its 518-px (37x37) position grid to other sizes. Wide panoramic aspect ratios mean heavy anisotropic interpolation. This was not quantified in the sources and is a risk to test, not a documented failure.

### Gaps
- No paper was found that quantifies DINOv2 positional-embedding interpolation degradation for extreme aspect ratios such as panoramas.
- No paper was found that evaluates DINOv2 specifically on horizon/skyline line extraction.
