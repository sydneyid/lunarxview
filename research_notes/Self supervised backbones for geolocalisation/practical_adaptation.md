# Practical adaptation of self-supervised vision backbones (DINOv2/DINOv3, ViT-S/B/L, ConvNeXt) to a small, narrow-domain dual-encoder retrieval task

Context for the writer: about 6,300 labelled grayscale cylindrical 360-degree panoramas (2048x208), one 1594x3942 grayscale shaded map, a single H200 (141 GB), and a ResNet-34 dual encoder that currently overfits to the training region. Research covers sources up to Nov 2026. Some well-known papers (LoRA, VPT, AdaptFormer, FeatUp, DINOv2) are cited from their canonical arXiv pages. I did not re-fetch those pages in this session, so their exact numbers are not quoted. All throughput and memory figures in this file are my own back-of-envelope estimates, not measured numbers.

## 1. Frozen vs full vs partial (last-N) vs parameter-efficient fine-tuning

### Takeaway
In VPR, the most consistent result is that fine-tuning only the last 2 to 4 DINOv2 blocks with a small LR beats both a fully frozen backbone and full fine-tuning. Full fine-tuning was the second-worst option in SALAD's ablation. Adapter and token PEFT (SelaVPR, CricaVPR, Rein, ExPLoRA) matches or beats full fine-tuning with 1 to 20% of the trainable parameters, and is explicitly motivated by avoiding forgetting. For about 6.3k images under domain shift, a frozen or near-frozen backbone is the safer default.

### Cited Findings
- **SALAD** (Izquierdo & Civera, "Optimal Transport Aggregation for Visual Place Recognition", arXiv Nov 2023, CVPR 2024):
  - Setup: DINOv2-B/14 with optimal-transport (Sinkhorn) aggregation and a dustbin.
  - MSLS-val R@1 by configuration: frozen 88.5, last 2 blocks 92.0, last 4 blocks 92.2 (chosen), last 6 blocks 91.6, all blocks 89.2.
  - Training: AdamW, LR 6e-5 decayed linearly to 20%, Multi-Similarity loss, batch of 60 places x 4 images, about 4 epochs.
  - Resolution and cost: trained at 224x224, tested at 322x322. Trains in about 30 min on one RTX 3090.
  - The authors say "excessively big models might be harder to train or prone to overfit" — [arXiv 2311.15937](https://arxiv.org/html/2311.15937v1)
- **BoQ** (Ali-bey, Chaib-draa, Giguère, CVPR 2024):
  - Learnable global queries cross-attend to backbone tokens.
  - With DINOv2, all blocks are frozen except the final two. Trained at 280x280, tested at 322x322.
  - DINOv2+BoQ R@1: MSLS 92.9, Pitts250k 95.8, AmsterTime 60.2, against 87.6 / 93.9 / 44.3 for a ResNet backbone + BoQ (supplementary Table 10) — [CVPR 2024 supplemental](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Ali-bey_BoQ_A_Place_CVPR_2024_supplemental.pdf); [code](https://github.com/amaralibey/bag-of-queries)
- **Register-assisted aggregation** (arXiv 2405.11526, 2024): training SALAD on the last 4 layers together with a global adapter gave a negative change in R@1. The authors attribute this to SALAD's dustbin discarding useful features. This is a caveat that stacking adaptation mechanisms can hurt — [arXiv 2405.11526](https://arxiv.org/pdf/2405.11526)
- **DC-VLAQ** (arXiv 2601.12729, 2026) fine-tunes only the last two DINOv2 blocks, with a 0.2x LR multiplier on backbone blocks "for stability" — [arXiv 2601.12729](https://arxiv.org/pdf/2601.12729)
- **SelaVPR** (Lu et al., ICLR 2024):
  - Keeps DINOv2 frozen and inserts lightweight adapters after MHA and in parallel to the MLP in every block.
  - Produces a global descriptor plus dense local features for re-ranking. Uses a mutual-nearest-neighbour local loss so RANSAC can be skipped; reports about 3% of the runtime of RANSAC two-stage methods.
  - Motivation: full fine-tuning "might forget previously learned knowledge" — [arXiv 2402.14505](https://web3.arxiv.org/pdf/2402.14505v2); [code](https://github.com/Lu-Feng/SelaVPR). The extension SelaVPR++ adds multi-scale conv adapters — [arXiv 2502.16601](https://arxiv.org/html/2502.16601v1)
- **CricaVPR** (Lu et al., CVPR 2024):
  - A multi-scale convolution adapter in parallel to each MLP of DINOv2 ViT-B/14.
  - A cross-image encoder attends across images in a batch.
  - 20.2M tunable parameters, about 1/5 of full fine-tuning — [CVPR 2024 paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Lu_CricaVPR_Cross-image_Correlation-aware_Representation_Learning_for_Visual_Place_Recognition_CVPR_2024_paper.pdf); [supplemental](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Lu_CricaVPR_Cross-image_Correlation-aware_CVPR_2024_supplemental.pdf)
- **EffoVPR** (Tzachor et al., ICLR 2025):
  - Features from intermediate DINOv2 self-attention layers work as a zero-shot re-ranker that is competitive with supervised methods.
  - Pooled internal-layer global descriptors stay strong down to 128-D.
  - Fine-tuning still improves results further — [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/6a1b224b153e55c40a6359f9c9fb9d8c-Abstract-Conference.html); [arXiv 2405.18065](https://arxiv.org/abs/2405.18065v2)
- **AnyLoc** (Keetha et al., arXiv 2308.00688, 2023; I could not confirm the RA-L venue):
  - Training-free VLAD over frozen DINOv2 features. Best setting is ViT-G/14 layer-31 "value" facet with 32 clusters.
  - Reports up to 4x higher R@1 than baselines across 12 diverse datasets, including aerial and underwater ones where standard VPR methods drop sharply — [arXiv 2308.00688](https://arxiv.org/pdf/2308.00688)
- **MegaLoc** (Berton & Masone, arXiv 2502.17237, 2025) is a DINOv2-based retrieval model trained on five fused datasets, with SOTA on many VPR sets. The architecture details were not fully verified here — [arXiv 2502.17237](https://arxiv.org/html/2502.17237v3); [code](https://github.com/gmberton/MegaLoc)
- **Rein** (Wei et al., CVPR 2024; domain-generalised segmentation):
  - Learnable tokens are refined per layer inside a frozen DINOv2. Uses about 1% extra trainable parameters (2.99M vs 304M for full fine-tuning) and "surprisingly" surpasses full fine-tuning.
  - GTAV+Synthia→Cityscapes: 65.2 mIoU, vs 63.4 for frozen DINOv2 — [CVPR 2024 paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Wei_Stronger_Fewer__Superior_Harnessing_Vision_Foundation_Models_for_Domain_CVPR_2024_paper.pdf); [code](https://github.com/w1oves/Rein)
- **ExPLoRA** (Khanna, Irgau, Lobell, Ermon, ICML 2025):
  - Step 1: continue DINOv2-objective self-supervised pretraining on the new domain (satellite imagery), unfreezing only 1–2 blocks plus all norm layers and using LoRA elsewhere.
  - Step 2: supervised fine-tuning with LoRA.
  - Reports up to 8% better linear-probe top-1 while using under 10% of the parameters of fully trained SOTA. Ablations favour it over plain PEFT and over unfreezing more blocks — [arXiv 2406.10973](https://arxiv.org/html/2406.10973v4); [ICML 2025 poster](https://icml.cc/virtual/2025/poster/45411)
- **Canonical PEFT references** (cited from memory; I did not re-fetch these pages this session):
  - LoRA: Hu et al., ICLR 2022 — [arXiv 2106.09685](https://arxiv.org/abs/2106.09685)
  - VPT, visual prompt tuning: Jia et al., ECCV 2022 — [arXiv 2203.12119](https://arxiv.org/abs/2203.12119)
  - AdaptFormer: Chen et al., NeurIPS 2022 — [arXiv 2205.13535](https://arxiv.org/abs/2205.13535)
- **ImLPR** (2025, LiDAR place recognition with DINOv2) also freezes most DINOv2 layers and trains adapters, arguing this "preserves pre-trained knowledge" — [arXiv 2505.18364](https://arxiv.org/pdf/2505.18364v1)
- **Medical imaging (outside VPR):**
  - A chest-radiograph study found frozen DINOv3-7B features underperformed fully adapted backbones of 86–89M parameters — [arXiv 2510.07191](https://arxiv.org/pdf/2510.07191)
  - A DINOv2 radiology study found lower LRs generally better for larger DINOv2 models — [arXiv 2312.02366](https://arxiv.org/pdf/2312.02366)
  - Together these show that "frozen is enough" depends on the domain.

### Inferences
- I found no direct LoRA vs full fine-tuning vs adapter head-to-head for DINOv2 in VPR. The adapter results (SelaVPR, CricaVPR) and the SALAD/BoQ last-N results are the best available proxies.
- **Recommended ladder for this project.** The first two steps are cheap and act as diagnostics for whether the backbone transfers at all to grayscale rendered or real lunar-like panoramas:
  1. Frozen backbone with a trained aggregator (SALAD, BoQ or GeM, plus a projection).
  2. Same, plus the last 2 blocks unfrozen at about 0.1–0.2x the head LR.
  3. Adapters or LoRA (rank 8–16) on all blocks.
  4. Optionally, ExPLoRA-style continued self-supervised pretraining on the unlabelled panoramas and map crops before step 1. This is the most principled answer to a domain gap.
- Full fine-tuning of ViT-B/L on 6.3k images from one region is the configuration most likely to reproduce the ResNet-34 overfitting. In SALAD's own ablation, full fine-tuning lost about 3 R@1 compared with last-4, even on a large dataset (GSV-Cities).
- Validate on a spatially held-out region, not random splits. The ablations above all use geographically disjoint test sets.

### Gaps
- No published study adapts DINOv2/v3 to grayscale lunar or planetary terrain panoramas or skyline retrieval.
- No VPR paper reports a LoRA rank sweep or a VPT vs adapter comparison on DINOv2.
- The size of catastrophic forgetting in VPR has not been quantified, beyond SALAD's full-fine-tuning drop.

## 2. Resolution, patch size, thin structures, positional embeddings, wide aspect ratio, registers, feature upsampling

### Takeaway
DINOv2 (p=14) and DINOv3 (p=16) produce one token per 14–16 px. At 208 rows that is only 13–14 token rows, so a 1-px skyline is sub-token detail. Upsample the input height (and width) before tokenising, and/or add a high-resolution CNN branch or a learned feature upsampler (JAFAR/LoftUp). DINOv3 uses RoPE, 4 registers and a high-resolution adaptation phase, which makes it the better fit for very wide inputs. DINOv2 needs bicubic interpolation of a square absolute positional embedding grid.

### Cited Findings
- **DINOv3** (Siméoni et al., Meta, arXiv 2508.10104, Aug 2025):
  - Introduces Gram anchoring to stop dense feature maps "degrading during long training schedules".
  - Adds post-hoc strategies for resolution flexibility. Trained on natural and aerial images — [arXiv 2508.10104](https://arxiv.org/abs/2508.10104)
- **DINOv3 model card:**
  - All ViTs use patch 16, 4 registers and RoPE positional embeddings. Variants: ViT-S/16 21M (d=384), S+/16 29M, B/16 86M (d=768), L/16 300M (d=1024), H+/16 840M, 7B/16 6.7B.
  - ConvNeXt T/S/B/L (29/50/89/198M) are distilled from the 7B model.
  - Satellite versions (SAT-493M): ViT-L/16 distilled and 7B.
  - Input height and width should be multiples of 16, or the model crops to the nearest lower multiple. At 224x224 the output is 1+4+196 tokens — [HF model card](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m)
- **DINOv3 high-resolution adaptation and code:**
  - A secondary summary says DINOv3 adds a brief high-res adaptation phase (mixed-resolution crops plus Gram anchoring, with the teacher run at 2x resolution and downsampled) — [Emergent Mind summary](https://www.emergentmind.com/topics/dinov3-vision-transformer). This is not verified against the paper body.
  - Meta says one frozen DINOv3 backbone beats specialised dense-prediction solutions — [Meta blog](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/)
  - ConvNeXt distillation code was released 2025-11-20 — [DINOv3 repo mirror](https://gitee.com/assets01/dinov3)
- **DINOv2 positional embeddings:**
  - The original code reshapes the learned absolute positional embeddings to a square grid (sqrt of the patch count) and resamples bicubically with a scale factor. It uses an `interpolate_offset` of 0.1, or 0.0 for the registers variant, and an optional antialias flag. Non-square inputs always take the interpolation path — [code mirror](https://huggingface.co/spaces/Aedelon/rgbd-depth/blob/main/rgbddepth/dinov2.py)
  - The HF `transformers` registers variant interpolates to an explicit (h, w) with `antialias=True`. Implementations differ slightly — [transformers source mirror](https://generationalwealth.duckdns.org/venv/lib/python3.13/site-packages/transformers/models/dinov2_with_registers/modeling_dinov2_with_registers.py). This is an unofficial mirror; verify against the official HF repo.
- **Registers** ("Vision Transformers Need Registers", Darcet, Oquab, Mairal, Bojanowski, ICLR 2024):
  - High-norm tokens (norm above about 150, about 2.4% of tokens) appear in low-information background regions and are repurposed for global computation.
  - In the DINOv2 family only the three largest models show them; they also appear in DeiT-III and OpenCLIP.
  - Adding registers (4 in most experiments, under 2% FLOPs) removes the artefacts and smooths feature and attention maps — [ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/0b408293619f725fd30162af057e531a-Abstract-Conference.html); [arXiv 2309.16588](https://arxiv.org/abs/2309.16588)
- **Patch size and fine detail:**
  - In a training-free co-salient detection comparison, DINO ViT-B/8 beat DINOv2 ViT-B/14 and ViT-B/16 on CoCA (F 0.686 vs 0.607 vs 0.556). The authors attribute this to patch size limiting fine-grained perception — [arXiv 2604.00549](https://arxiv.org/pdf/2604.00549)
  - Thin-structure works (vessels, cracks) pair a DINOv2 B/14 backbone with CNN skip connections to recover sub-patch detail — [arXiv 2506.12980](https://arxiv.org/html/2506.12980v1); [Leiden thesis](https://theses.liacs.nl/pdf/2024-2025-JethoeRRajiv.pdf)
- **Feature upsamplers:**
  - **LoftUp** (Huang et al., ICCV 2025): coordinate-based cross-attention upsampler trained with self-distilled high-resolution pseudo-ground truth. Reports SOTA on six downstream tasks and about 0.09 s per image on an A100 — [arXiv 2504.14032](https://arxiv.org/pdf/2504.14032); [ICCV PDF](https://www.cvlibs.net/publications/Huang2025ICCV.pdf)
  - **JAFAR** (Couairon et al., NeurIPS 2025): task-agnostic attention upsampler to any resolution, using high-resolution image-derived queries and low-resolution semantic keys with SFT modulation — [arXiv 2506.11136](https://arxiv.org/html/2506.11136v3)
  - **NAF** (arXiv 2511.18452, Nov 2025): zero-shot upsampling via neighbourhood attention filtering. Its third-party table reports JAFAR at about 11 FPS and LoftUp at about 4 FPS for x16 upsampling of 384x28x28 features — [arXiv 2511.18452](https://arxiv.org/html/2511.18452v1)
  - **FeatUp** (Fu et al., ICLR 2024; cited from memory) is the earlier baseline. Its implicit variant needs per-image test-time optimisation — [arXiv 2403.10516](https://arxiv.org/abs/2403.10516)
- **Resolution scaling is not always worth it.** In chest radiographs, going to 1024x1024 rarely improved DINOv3 and sharply increased cost — [arXiv 2510.07191](https://arxiv.org/pdf/2510.07191)

### Inferences
- **Token grid at native size** (my arithmetic):
  - 2048x208 at p=16 → 128x13 = 1,664 patch tokens.
  - At p=14, resize to 2044x210 (146x15 = 2,190 tokens) so both sides are exact multiples.
  - The skyline therefore lies within one 16-px token row. Its fine shape (sub-token undulations) must be encoded inside the patch embedding, which ViTs do poorly for edges.
- **Recommended options for thin structures:**
  - (a) Upsample the panorama 2x vertically (and optionally horizontally) before tokenising, e.g. 4096x416 → 256x26 = 6,656 tokens at p=16. This is cheap on an H200.
  - (b) Fuse a shallow CNN stem or skip branch at full resolution, e.g. keep part of the existing ResNet-34, with ViT semantic tokens.
  - (c) Feed a precomputed edge or skyline-profile channel alongside the image. This is the one place where a non-ViT feature may dominate.
  - (d) Use JAFAR/LoftUp only if a dense matching or re-ranking stage needs pixel-level features. For a global retrieval descriptor, upsamplers add cost without obvious benefit (speculative).
- **Wide aspect ratio (about 10:1).** DINOv3's RoPE should extrapolate to a 13x128 grid more gracefully than DINOv2's interpolated absolute positional embeddings, which were trained on square grids. Stretching a 37x37 grid to 15x146 distorts the learned frequencies. For DINOv2, the alternative is tiling: overlapping roughly square crops (e.g. 208x224 or upsampled 416x448 windows with 50% overlap), encoded separately and then aggregated. Tiling keeps positional embeddings in-distribution but loses global context unless the aggregator re-attends across tiles.
- **Cylindrical 360-degree wrap.** No ViT natively wraps attention or positions horizontally. Practical options:
  - Pad the panorama circularly by one tile width on each side.
  - Use random horizontal roll augmentation during training, so the descriptor becomes yaw-invariant, or yaw-equivariant if the head estimates heading.
  - Use a rotation-invariant pooling (e.g. circular-correlation heads).
  These are inferences; no source was found for ViTs on cylindrical panoramas in VPR.
- **Map tiling.** 1594x3942 at p=16 is 99x246 = 24,354 tokens. That is feasible in one pass with SDPA/Flash attention on an H200 (see section 4). Sliding-window tiles that match the ground footprint of a panorama are still likely better, because they keep train and test statistics aligned for a dual encoder.
- Use the register variants of DINOv2 (`dinov2_vitX14_reg`) or DINOv3, which has registers by default. Large uniform regions (sky, flat shaded terrain) are exactly the low-information background where high-norm artefact tokens appear.

### Gaps
- I found no DINOv2 B/14 vs B/8 benchmark on edge or boundary tasks, and nothing on RoPE extrapolation at 10:1 aspect ratios for DINOv3.
- I could not access the DINOv3 paper body, so the high-res adaptation details come from secondary summaries.

## 3. Grayscale input

### Takeaway
Replicating the gray channel three times is mathematically identical to summing the RGB patch-embedding filters. Averaging the filters equals replication scaled by 1/3. So replication, or summing the weights, preserves pretrained activation statistics if the input is normalised consistently. Averaging is common in the literature, but it changes activation scale unless compensated.

### Cited Findings
- Fine-tuning work on grayscale renders initialises the single-channel projection by averaging the RGB linear-layer weights — [arXiv 2404.10710](https://arxiv.org/pdf/2404.10710)
- A domain-pretraining study (2026) averages the patch-embedding weights when going from colour to single-channel input — [arXiv 2605.08819](https://arxiv.org/pdf/2605.08819)
- The timm-style `adapt_input_conv` sums RGB filters over the channel dimension for 1-channel input. For other channel counts it tiles the filters and rescales by 3/in_chans — [code mirror](https://huggingface.co/spaces/Reddypalli/AnySplat/blob/main/src/misc/weight_modify.py)
- IC-ViT argues that direct RGB→other-modality transfer may cause "embedding mismatch" and patchifies channels separately — [arXiv 2503.09826](https://arxiv.org/html/2503.09826v2)

### Inferences
- If gray value g is fed as (g, g, g), the patch embedding computes sum_c(W_c)·g. That is identical to timm's sum. Averaging gives 1/3 of that response, which shifts the first LayerNorm input. LayerNorm after the patch embedding partly absorbs this in ViTs; ConvNeXt is also LayerNorm-based. I derived this from the code, not from a paper.
- **Normalisation:**
  - Simplest: replicate the gray channel and normalise each copy with the ImageNet per-channel mean and std (0.485/0.456/0.406, 0.229/0.224/0.225).
  - Alternative: compute a single dataset mean and std for the gray images and map them onto the luminance-weighted ImageNet statistics.
  - The ImageNet values come from the standard torchvision and DINOv2 transforms. I did not re-fetch a source for them here.
- Rendered shaded-relief maps and real or rendered panoramas have very different histograms. Per-domain normalisation (separate mean and std per encoder in the dual encoder) is a cheap fix to test.

### Gaps
- No ablation was found comparing replicate vs average vs sum for DINOv2/v3 on grayscale downstream retrieval.

## 4. Memory and throughput on an H200

### Takeaway
At these sizes the token counts are modest (about 1.7k–6.7k per panorama, about 24k for the full map at p=16). With bf16 and SDPA/FlashAttention, even ViT-L full training at native resolution should take only minutes per epoch on 6.3k images. Compute is not the binding constraint; data and overfitting are.

### Cited Findings
- FlashAttention-3 reaches 1.5–2.0x over FA2 on H100 and up to 840 TFLOPs/s in BF16 (about 85% utilisation), against about 35% for FA2. These are kernel-level numbers, not end-to-end ViT figures — [FA3, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/7ede97c3e082c6df10a8d6103a2eebd2-Paper-Conference.pdf); [arXiv 2407.08608](https://arxiv.org/pdf/2407.08608.pdf)
- SALAD's DINOv2-B training (224 px, last 4 blocks) takes about 30 min on a single RTX 3090 — [arXiv 2311.15937](https://arxiv.org/html/2311.15937v1)
- DINOv3 ViT dimensions: S d=384, B d=768, L d=1024, with 12/12/24 layers for S/B/L (layer counts are the standard ViT ones and were not stated on the card) — [HF model card](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m)
- I found no published end-to-end ViT throughput benchmark on an H200 at these input sizes. One blog post claims 1,420 img/s for ViT-B/16 on 8xH100, but gives no methodology and should not be used — [DEV post](https://dev.to/johalputt/benchmark-pytorch-25-vs-tensorflow-218-for-training-vision-transformers-on-8x-h100-gpus-23k8)

### Inferences (my estimates, not measured)
**Method.** Forward FLOPs are about L·(24·N·d² + 4·N²·d); training is about 3x forward.

**Estimated cost per configuration:**

| Model / input | Tokens N | Forward compute (approx.) |
|---|---|---|
| ViT-S/16, 2048x208 | 1,664 | about 0.08 TFLOP |
| ViT-B/16, 2048x208 | 1,664 | about 0.38 TFLOP (0.28 linear + 0.10 attention) |
| ViT-L/16, 2048x208 | 1,664 | about 1.3 TFLOP |
| ViT-L/16, 2x upsampled 4096x416 | 6,656 | about 8 TFLOP (attention share grows) |
| ViT-L/16, full map 1594x3942 | 24,354 | about 73 TFLOP (about 15 linear + 58 attention), roughly 0.2–0.4 s on an H200 |
| ViT-B/16, full map 1594x3942 | 24,354 | about 25 TFLOP |
| ViT-g/14 (DINOv2), 2048x208 | — | roughly 4–5x ViT-L |

**H200 throughput.** H200 dense BF16 peak is about 990 TFLOP/s, the same compute as an H100 with more memory and bandwidth. That figure is from NVIDIA spec sheets I did not re-fetch here. At a realistic 30–45% MFU, approximate training throughput at native resolution is:
- ViT-B: about 250–400 img/s.
- ViT-L: about 70–120 img/s, so one epoch of 6.3k panoramas is about 1–1.5 min.

**Memory.**
- With SDPA/Flash attention, attention memory is O(N), not O(N²).
- Activations for ViT-L at N=1.7k and batch 64 in bf16 are on the order of tens of GB. That fits in 141 GB without checkpointing.
- Gradient checkpointing (timm `set_grad_checkpointing()`, HF `gradient_checkpointing_enable()`) is needed only for the 2x-upsampled or full-map training cases, or for large contrastive batches. It costs about 20–35% extra compute (a typical figure, uncited).
- Freezing early blocks under `torch.no_grad()` saves most activation memory, because those blocks then store no activations for backward.

**Settings.**
- Use bf16 autocast rather than fp16: there is no loss scaling to manage, and LayerNorm/attention-heavy ViTs are stable in bf16.
- Use `torch.nn.functional.scaled_dot_product_attention`. DINOv2's xFormers path, timm and HF all support SDPA. Add `torch.compile` for a further speedup.
- Large in-batch negatives help contrastive dual encoders, and the H200's memory allows batches of several hundred panoramas with ViT-B.

### Gaps
- There are no measured H200 numbers for these exact shapes. The user should benchmark with `torch.cuda.max_memory_allocated()` and timed iterations for S/B/L at 1x and 2x resolution.

## 5. Ensembling, test-time augmentation, and distillation

### Takeaway
There is little VPR-specific evidence for test-time augmentation (TTA) or descriptor ensembles with foundation backbones. Multi-scale methods help, but they are mostly built into training. Distilling a large DINOv2-based VPR teacher into a smaller student works, with caveats: a naive smaller backbone drops noticeably, and a feature-recovery module is needed.

### Cited Findings
- **D²-VPR** (arXiv 2511.12528, Nov 2025; AAAI):
  - Teacher: CricaVPR on DINOv2-B. Student: DINOv2-S.
  - Two stages: feature-MSE distillation pretraining, then fine-tuning. A Distillation Recovery Module concatenates multi-stage student features and projects them to the teacher dimension.
  - About 64% fewer parameters than CricaVPR. Swapping in DINOv2-S naively shows "a pronounced drop" — [arXiv 2511.12528](https://arxiv.org/abs/2511.12528); [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/38303)
- **Distillation for low-quality images** (arXiv 2310.06906): teacher→student distillation applied across NetVLAD, MixVPR, AnyLoc, DINOv2-SALAD and CricaVPR to improve robustness to low-resolution queries, using about 194k 400x300 GSV-Cities images — [arXiv 2310.06906](https://arxiv.org/pdf/2310.06906)
- **Depth-aware distillation for forests** (arXiv 2606.13206, 2026): a frozen DINOv2-SALAD teacher, with a student that adds a depth embedding, trained with triplet plus alignment losses — [arXiv 2606.13206](https://arxiv.org/pdf/2606.13206)
- **Multi-scale methods:**
  - MultiRes-NetVLAD (training-time low-resolution pyramid) improves robustness to resolution changes — [arXiv 2202.09146](https://arxiv.org/abs/2202.09146)
  - Patch-NetVLAD fuses multi-scale patch descriptors for re-ranking — [arXiv 2103.01486](https://arxiv.org/pdf/2103.01486)
- **Internal layers.** EffoVPR shows that internal DINOv2 layers carry strong complementary retrieval signal, which is effectively a "free" ensemble over layers — [arXiv 2405.18065](https://arxiv.org/abs/2405.18065v2)

### Inferences
- **Cheap TTA suited to this task:**
  - Horizontal circular shifts (rolls) of the panorama, averaging or max-pooling descriptors. This is valid because yaw is unknown.
  - Small vertical shifts and scale jitter (pitch/elevation uncertainty).
  - A horizontal flip is valid only if the map side is flipped consistently. A mirrored skyline is a different place, so avoid flips unless both encoders see mirrored data.
- **Ensembles.**
  - Concatenating or averaging L2-normalised descriptors from a frozen DINOv3 encoder and the existing ResNet-34 (or the CNN skyline branch) is a low-risk ensemble. The two models' errors are probably weakly correlated.
  - Score-level fusion (summed cosine similarities) avoids dimension mismatch.
- **Distillation path for deployment:** train or fine-tune a strong teacher (DINOv3 ViT-L, or a DINOv2-L/g frozen encoder with an adapter), then distil into ViT-S/ConvNeXt-T by matching descriptors and similarity matrices on both training and unlabelled panoramas and map tiles. Distilling on unlabelled out-of-region data also regularises against region overfitting. This follows D²-VPR's recipe; the out-of-region benefit is my inference.
- The DINOv3 ConvNeXt-T/S variants (29M/50M), already distilled from 7B, are natural small-student candidates. They have convolutional inductive bias that may help thin-edge sensitivity, and no positional-embedding issues for wide inputs. This is an untested inference.

### Gaps
- No VPR paper was found that quantifies TTA (roll, scale) gains with DINOv2/v3, or seed and backbone ensembles.

## 6. Learning-rate schedules and layer-wise LR decay (LLRD) for DINOv2

### Takeaway
Reported DINOv2 retrieval recipes use small backbone LRs: SALAD uses AdamW at 6e-5 with linear decay to 20% over about 4 epochs. When the backbone is partially unfrozen, practitioners set backbone multipliers of about 0.1–0.2x relative to the head. LLRD values of 0.65–0.75 are common in ViT fine-tuning recipes. No source validates a specific value for small-data DINOv2 retrieval.

### Cited Findings
- SALAD: AdamW, LR 6e-5, linear per-step decay to 20%, about 4 epochs. The authors note that fast convergence makes the recipe hyperparameter-sensitive — [arXiv 2311.15937](https://arxiv.org/html/2311.15937v1)
- DC-VLAQ: 0.2x LR multiplier on the fine-tuned DINOv2 blocks — [arXiv 2601.12729](https://arxiv.org/pdf/2601.12729)
- STRADAViT (radio astronomy, 2026) applies LLRD of 0.65 towards earlier blocks, together with a head multiplier and warmup, also with DINOv2 — [arXiv 2603.29660](https://arxiv.org/pdf/2603.29660)
- A ViT recipe uses LLRD 0.75 for ViT-S and 0.65 for ViT-B — [arXiv 2508.07577](https://arxiv.org/pdf/2508.07577)
- The official DINOv2 code exposes a per-block LR decay rate in `param_groups.py`; the value is user-set — [param_groups.py](https://huggingface.co/StanfordAIMI/CheXficient/blob/main/dinov2/utils/param_groups.py)
- A DINOv2 radiology study swept backbone LRs from 5e-4 to 1e-7 and found lower LRs better for larger models — [arXiv 2312.02366](https://arxiv.org/pdf/2312.02366)
- ExPLoRA unfreezes all normalisation layers alongside 1–2 blocks. That is a cheap, effective set of parameters to adapt under domain shift — [arXiv 2406.10973](https://arxiv.org/html/2406.10973v4)
- A 2025 paper studies fine-tuning only the LayerNorm parameters of ViT foundation models — [arXiv 2508.07577](https://arxiv.org/pdf/2508.07577)

### Inferences
- **Starting recipe** (an inference that synthesises the above):
  - Optimiser: AdamW, weight decay about 0.05.
  - Head/aggregator LR 1e-4 to 3e-4. Unfrozen backbone blocks at 0.1x head LR, or LLRD 0.65–0.8 if all blocks are unfrozen. Optionally train all LayerNorms.
  - Schedule: linear warmup over 1–2% of steps, then cosine decay. Short training (5–20 epochs), with early stopping on a geographically held-out validation region.
  - Regularisation: stochastic depth or drop-path of 0.1–0.2 if blocks are unfrozen.
  - EMA of weights is optional.
- **Two-stage alternative:** linear-probe-then-fine-tune (LP-FT). Train the head with a frozen backbone first, then unfreeze the last N blocks at a low LR. This is a standard way to reduce feature distortion; no VPR-specific citation was found in this session.

### Gaps
- No source directly tunes LLRD for DINOv2 on small retrieval datasets.
- No VPR paper compares LP-FT with direct partial fine-tuning.
