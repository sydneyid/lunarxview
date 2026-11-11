# Monocular depth (and sky/geometry) foundation models for 360-degree lunar panoramas

Target imagery: 360-degree cylindrical grayscale lunar panoramas, 6965x706 px, about 35 deg vertical FoV, camera 2.5 m above ground, black sky, uniform regolith texture, terrain from metres out to about 5 km, low sun with long shadows. Goal: improve the "predict the geometry panorama from the photo" head of a render-and-compare localiser.

Verification note: items marked [verified] were checked against a primary page (arXiv, CVF, NeurIPS, GitHub README) during this session. Items marked [prior knowledge] are standard references I did not re-fetch here. Their arXiv IDs and venues are given as I know them, and the report writer should spot-check them before final citation.

## Models: which depth foundation models exist (MiDaS/DPT through 2025-2026 successors), their backbones, outputs, licenses and speed

### Takeaway
By late 2026 the field has consolidated around DINOv2/DINOv3 ViT encoders with DPT-style decoders: Depth Anything v2/v3, MoGe-2, UniDepthV2, Metric3D v2 and Depth Pro, plus diffusion-based models (Marigold, Lotus, GeoWizard, DepthCrafter). Depth Anything 3 (Nov 2025) is the most relevant new release: its monocular checkpoints are Apache-2.0 and ship a built-in sky segmentation output. Licensing is the main practical filter, because several of the large checkpoints are CC BY-NC 4.0.

### Cited Findings
**Depth Anything 3 (DA3)** [verified]
- Lin, Chen, Liew, Chen, Li, Shi, Feng, Kang (ByteDance Seed), "Depth Anything 3: Recovering the Visual Space from Any Views", arXiv 2511.10647, Nov 2025. — [arXiv](https://arxiv.org/abs/2511.10647v1)
- What it is: a single plain transformer with a "depth-ray" prediction target, recovering geometry from any number of views with or without known poses. It is trained only on public academic datasets. — [arXiv](https://arxiv.org/abs/2511.10647v1); [papers.cool summary](https://papers.cool/arxiv/2511.10647)
- Reported gains over VGGT conflict between sources: the paper summary says +44.3% on camera pose accuracy and +25.1% on geometric accuracy, while the ByteDance blog says 35.7% and 23.6%. Both say it beats DA v2 on monocular depth. Check the paper before quoting a number. — [papers.cool](https://papers.cool/arxiv/2511.10647); [Seed blog](https://seed.bytedance.com/en/blog/depth-anything-3-a-single-transformer-architecture-for-space-reconstruction-from-any-views)
- Checkpoints and licenses:

  | Checkpoint | Params | License | Notes |
  |---|---|---|---|
  | DA3-SMALL | 0.08B | Apache-2.0 | |
  | DA3-BASE | 0.12B | Apache-2.0 | |
  | DA3MONO-LARGE | 0.35B | Apache-2.0 | Relative depth plus sky segmentation |
  | DA3METRIC-LARGE | 0.35B | Apache-2.0 | Metric depth plus sky segmentation; `metric_depth = focal * net_output / 300`, focal in pixels |
  | DA3-LARGE / GIANT | 0.35B / 1.15B | CC BY-NC 4.0 | |
  | DA3NESTED-GIANT-LARGE(-1.1) | 1.40B | CC BY-NC 4.0 | Metric, sky segmentation, 3D Gaussians |

  — [DA3 README](https://cdn.jsdelivr.net/gh/bytedance-seed/depth-anything-3@main/README.md)
- Architecture: the example config uses a DINOv2 encoder feeding a "DualDPT" head, with RoPE and QK-norm. The API returns depth plus a confidence map and camera intrinsics/extrinsics. The README does not mention panorama input. — [DA3 README](https://cdn.jsdelivr.net/gh/bytedance-seed/depth-anything-3@main/README.md)

**Depth Anything v1 / v2** [prior knowledge]
- v1: Yang et al., CVPR 2024, arXiv 2401.10891. DINOv2 encoder with a DPT decoder, trained on about 1.5M labelled plus about 62M pseudo-labelled unlabelled images, relative (affine-invariant inverse depth) output. — [arXiv 2401.10891](https://arxiv.org/abs/2401.10891)
- v2: Yang et al., NeurIPS 2024, arXiv 2406.09414. Uses synthetic-only labelled data for the teacher plus large-scale pseudo-labelled real images. Sizes are Small (about 25M), Base, Large (about 335M) and Giant. Metric fine-tunes exist for Hypersim (indoor) and Virtual KITTI (outdoor). Small is Apache-2.0; Base/Large/Giant are CC BY-NC 4.0. — [arXiv 2406.09414](https://arxiv.org/abs/2406.09414)
- The ViT-L metric-outdoor DA v2 has about 335.3M parameters. — [LuMon, arXiv 2604.09352](https://arxiv.org/html/2604.09352) [verified]

**Depth Anything AC (Any Condition)** [prior knowledge for authors and ID; verified as evaluated in LuMon]
- A DA v2 derivative fine-tuned for adverse conditions (low light, weather) with unsupervised perturbation-consistency training, arXiv 2507.01634 (2025). It is relative depth only. — [arXiv 2507.01634](https://arxiv.org/abs/2507.01634); evaluated in [LuMon](https://arxiv.org/html/2604.09352)

**MiDaS / DPT** [prior knowledge]
- Ranftl, Lasinger, Hafner, Schindler, Koltun, "Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-shot Cross-dataset Transfer", TPAMI 2022, arXiv 1907.01341. Introduced the scale-and-shift-invariant loss and relative inverse-depth output. MIT license. — [arXiv 1907.01341](https://arxiv.org/abs/1907.01341)
- DPT: Ranftl, Bochkovskiy, Koltun, "Vision Transformers for Dense Prediction", ICCV 2021, arXiv 2103.13413. This decoder is reused by DA, DA v2, DA3 and others. — [arXiv 2103.13413](https://arxiv.org/abs/2103.13413)
- MiDaS v3.1: Birkl, Wofk, Müller, arXiv 2307.14460 (2023). Model zoo with BEiT, Swin and other backbones. — [arXiv 2307.14460](https://arxiv.org/abs/2307.14460)

**ZoeDepth** [prior knowledge]
- Bhat, Birkl, Wofk, Wonka, Müller, arXiv 2302.12288 (2023). MiDaS-pretrained relative backbone with metric "bins" heads for indoor and outdoor. MIT license. Largely superseded. — [arXiv 2302.12288](https://arxiv.org/abs/2302.12288)

**Marigold** [prior knowledge]
- Ke, Obukhov, Huang, Metzger, Daudt, Schindler, "Repurposing Diffusion-Based Image Generators for Monocular Depth Estimation", CVPR 2024, arXiv 2312.02145. Fine-tunes Stable Diffusion 2 on synthetic data (Hypersim, Virtual KITTI). Affine-invariant output. Multi-step denoising makes it slow, although later LCM/one-step variants are faster. — [arXiv 2312.02145](https://arxiv.org/abs/2312.02145)

**Lotus** [prior knowledge]
- He et al., "Lotus: Diffusion-based Visual Foundation Model for High-quality Dense Prediction", ICLR 2025, arXiv 2409.18124. A single-step diffusion formulation for depth and normals. — [arXiv 2409.18124](https://arxiv.org/abs/2409.18124)

**GeoWizard** [prior knowledge]
- Fu et al., ECCV 2024, arXiv 2403.12013. A diffusion model that jointly predicts depth and normals. — [arXiv 2403.12013](https://arxiv.org/abs/2403.12013)

**DepthCrafter** [prior knowledge]
- Hu et al., CVPR 2025, arXiv 2409.02095. A video-diffusion model (SVD-based) for temporally consistent relative depth on long videos. Heavy compute. — [arXiv 2409.02095](https://arxiv.org/abs/2409.02095)

**Video Depth Anything (VDA)** [prior knowledge for ID; evaluated in LuMon]
- Chen et al. (ByteDance), CVPR 2025, arXiv 2501.12375. A temporally consistent DA v2 extension. — [arXiv 2501.12375](https://arxiv.org/abs/2501.12375)

**Metric3D / Metric3D v2** [prior knowledge]
- Yin et al., ICCV 2023, arXiv 2307.10984. Hu et al., TPAMI 2024, arXiv 2404.15506. Uses a canonical camera-space transform to resolve focal-length ambiguity, giving metric depth plus surface normals. ViT (DINOv2) variants. BSD-2 license. — [arXiv 2404.15506](https://arxiv.org/abs/2404.15506)

**UniDepth / UniDepthV2** [verified for V2 ID; license from a third-party card]
- Piccinelli et al., UniDepth CVPR 2024 (arXiv 2403.18913). UniDepthV2: arXiv 2502.20110 (2025). Predicts metric depth, 3D points, a confidence/uncertainty map and pinhole intrinsics, or accepts given intrinsics. — [arXiv 2502.20110](https://arxiv.org/html/2502.20110v2); [HF card](https://huggingface.co/fastforks/unidepth-v2)
- A third-party HF card reports the code license as CC-BY-NC-4.0. This is unconfirmed, so check the upstream repository. — [HF card](https://huggingface.co/fastforks/unidepth-v2)

**UniK3D** [verified for venue]
- Piccinelli et al., "UniK3D: Universal Camera Monocular 3D Estimation", CVPR 2025. Models arbitrary camera models, including panoramic and fisheye, with a spherical ray representation. — [CVF PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Piccinelli_UniK3D_Universal_Camera_Monocular_3D_Estimation_CVPR_2025_paper.pdf)

**Depth Pro (Apple)** [prior knowledge]
- Bochkovskii et al., "Depth Pro: Sharp Monocular Metric Depth in Less Than a Second", ICLR 2025, arXiv 2410.02073. Multi-scale ViT (DINOv2-initialised) with focal-length estimation. Produces 2.25 MP metric depth in about 0.3 s on a V100 (paper claim). Apple sample-code license. — [arXiv 2410.02073](https://arxiv.org/abs/2410.02073)

**MoGe / MoGe-2 (Microsoft)** [verified for MoGe-2 venue and mask]
- MoGe: Wang et al., CVPR 2025, arXiv 2410.19115. Affine-invariant point maps. [prior knowledge] — [arXiv 2410.19115](https://arxiv.org/abs/2410.19115)
- MoGe-2: "Accurate Monocular Geometry with Metric Scale and Sharp Details", NeurIPS 2025, arXiv 2507.02546. Outputs a metric point map, depth, a validity mask and camera FoV. The mask excludes sky, background and uncertain regions. — [NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/hash/336572db3e99930814d6b328d4220cb6-Abstract-Conference.html); [fal.ai endpoint doc](https://fal.ai/models/microsoft/moge-2/llms.txt)
- License: not confirmed in this session (I believe MIT code, but this is unverified).

**MapAnything / Metric Anything** [verified as evaluated in LuMon]
- Both are newer (2025-2026) metric/multi-view geometry models evaluated zero-shot in LuMon. MapAnything is Meta, arXiv 2509.13414 [prior knowledge]. I found no primary source for "Metric Anything" in this session. — [LuMon](https://arxiv.org/html/2604.09352)

**Backbones** [prior knowledge]
- DINOv2 (Oquab et al., TMLR 2024, arXiv 2304.07193) is the encoder for DA v1/v2/v3, Metric3D v2, UniDepth, Depth Pro (init) and MoGe. — [arXiv 2304.07193](https://arxiv.org/abs/2304.07193)
- DINOv3 (Siméoni et al., arXiv 2508.10104, Aug 2025) is now appearing as an encoder, for example in DAP below. — [arXiv 2508.10104](https://arxiv.org/abs/2508.10104); [DAP summary](https://www.emergentmind.com/papers/2512.16913)

### Inferences
- For a commercially unconstrained pipeline, the Apache-2.0 candidates are DA3MONO-LARGE, DA3METRIC-LARGE, DA3-SMALL/BASE and DA v2-Small. MiDaS/ZoeDepth (MIT) and Metric3D v2 (BSD-2) are also permissive. DA v2-L/G, DA3 Giant/Nested and (reportedly) UniDepthV2 are non-commercial.
- Metric scale is of little value here. Camera height (2.5 m) and pose are known in the render-and-compare loop, so a relative/affine-invariant output aligned to the rendered geometry panorama is sufficient, and arguably safer: metric heads learned from Earth scenes encode Earth-scale priors (cars, buildings).
- On speed, the ViT-S/B DPT models are by far the cheapest. For a 6965x706 strip you would need about 10-20 overlapping perspective crops per panorama (see the panoramic section). Diffusion models (Marigold, GeoWizard, DepthCrafter) would multiply cost 10-50x, which is an estimate rather than a measured figure.

### Gaps
- No verified licenses for MoGe-2, UniK3D or UniDepthV2 from official repositories.
- No apples-to-apples runtime benchmark across these models was found. Speed claims are per-paper.
- "Metric Anything" could not be traced to a primary source in this session.

## Panoramic depth: 360-specific models, and how perspective models are applied to equirectangular/cylindrical images

### Takeaway
There are two families: (a) tile-and-merge, which runs a perspective model on tangent, cubemap or sliding crops and then aligns and blends the tiles; and (b) panorama-native models distilled from perspective foundation models (Depth Anywhere, PanDA, DAC, UniK3D, DAP). All panorama-native models assume full spherical equirectangular (ERP) inputs of Earth scenes. A 35 deg-tall cylindrical strip has nearly no ERP distortion, so sliding perspective crops (after a cylindrical-to-pinhole reprojection), followed by per-crop affine alignment, are the most natural fit.

### Cited Findings
- **360MonoDepth** (Rey-Area, Yuan, Richardt, CVPR 2022, pp. 3762-3772): splits the ERP image into perspective tangent images and runs a perspective depth estimator on each. Per-tile disparities are globally aligned with multi-scale deformable alignment fields, then blended in the gradient domain. It reports high-resolution (beyond 2K) 360 depth, including outdoor scenes. Code is at manurare.github.io/360monodepth. [verified] — [CVF](https://openaccess.thecvf.com/content/CVPR2022/html/Rey-Area_360MonoDepth_High-Resolution_360deg_Monocular_Depth_Estimation_CVPR_2022_paper.html); [arXiv 2111.15669](https://arxiv.org/pdf/2111.15669)
- **Depth Anywhere** (Ning-Hsu Wang, Yu-Lun Liu, NeurIPS 2024): projects 360 images onto six cube faces so that perspective teachers (Depth Anything) can generate pseudo-labels on unlabelled 360 data. It masks invalid regions offline, then trains semi-supervised online, with random rotation before the teacher. It reports gains on Matterport3D and Stanford2D3D, especially zero-shot. [verified] — [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e6c2e85db1f1039177c4495ccd399ac4-Abstract.html); [arXiv 2406.12849](https://arxiv.org/abs/2406.12849); [project](https://albert100121.github.io/Depth-Anywhere)
- **PanDA** (Zidong Cao et al., CVPR 2025, pp. 982-992): fine-tunes a Depth Anything teacher on synthetic indoor and outdoor panoramas, then trains a student on unlabelled panoramas with pseudo-labels. Möbius-transformation spatial augmentation (MTSA) enforces consistency under spherical transforms. It uses about 20k labelled and 100k unlabelled 360 images and is described as a fine-tuned DA v2 for 360. [verified] — [CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Cao_PanDA_Towards_Panoramic_Depth_Anything_with_Unlabeled_Panoramas_and_Mobius_CVPR_2025_paper.html); [project](https://caozidong.github.io/PanDA_Depth); [arXiv 2406.13378](https://arxiv.org/abs/2406.13378v2)
- **Depth Any Camera (DAC)** (Yuliang Guo, Sparsh Garg, S. Mahdi H. Miangoleh, Xinyu Huang, Liu Ren; CVPR 2025, pp. 26996-27006): uses ERP as a unified representation. It is trained only on perspective images yet generalises to fisheye and 360 cameras zero-shot. A secondary summary reports up to +50% δ1 on fisheye/360 datasets over prior metric foundation models (not verified against the paper). [verified for venue and idea] — [CVPR poster](https://cvpr.thecvf.com/virtual/2025/poster/32925); [mlanthology](https://mlanthology.org/cvpr/2025/guo2025cvpr-depth/)
- **UniK3D** (Piccinelli et al., CVPR 2025): universal-camera monocular 3D, including panoramas. — [CVF PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Piccinelli_UniK3D_Universal_Camera_Monocular_3D_Estimation_CVPR_2025_paper.pdf)
- **Depth Any Panoramas (DAP)** (Xin Lin, Meixi Song, Dizhe Zhang, Wenxuan Lu, Haodong Li, Bo Du, Ming-Hsuan Yang, Truong Nguyen, Lu Qi; arXiv 2512.16913, Dec 2025). A CVPR 2026 poster listing exists. DINOv3-Large backbone, a distortion-aware decoder, metric output, and a range-mask head predicting validity at 10/20/50/100 m thresholds to stabilise far-field and sky. Data: about 2M panoramas, including about 90K synthetic outdoor AirSim360 (UE5) panoramas and web panoramas pseudo-labelled at 300K indoor and 300K outdoor. Reported zero-shot results: Stanford2D3D AbsRel 0.0921 / δ1 0.9135, Deep360 AbsRel 0.0659 / δ1 0.9525. It reports lower AbsRel than DAC and UniK3D. License and code were not stated. [verified via summary page plus CVPR listing] — [Emergent Mind](https://www.emergentmind.com/papers/2512.16913); [CVPR 2026 poster](https://cvpr.thecvf.com/virtual/2026/poster/38351)
- **EGformer** (Yun et al., ICCV 2023, equirectangular-geometry-biased transformer, arXiv 2304.07803 to my knowledge), **Elite360D** (Ai et al., CVPR 2024, ERP plus icosahedron bi-projection, arXiv 2403.16376), and **OmniFusion** (Li et al., CVPR 2022, tangent-image fusion with geometry embedding, arXiv 2203.00838) are earlier dataset-specific (mostly indoor) 360 models. [prior knowledge, not re-verified; arXiv IDs should be checked] — [EGformer arXiv](https://arxiv.org/abs/2304.07803); [Elite360D arXiv](https://arxiv.org/abs/2403.16376); [OmniFusion arXiv](https://arxiv.org/abs/2203.00838)
- Tangent images as a general spherical-CNN workaround: Eder, Shvets, Lim, Frahm, "Tangent Images for Mitigating Spherical Distortion", CVPR 2020, arXiv 1912.09390. [prior knowledge] — [arXiv 1912.09390](https://arxiv.org/abs/1912.09390)

### Inferences
- For a cylindrical strip with about 35 deg vertical FoV, each column already corresponds to a pinhole-like vertical slice. Spherical distortion, which is what PanDA/DAC/EGformer were designed for, is mild. The main problems are instead (i) the extreme aspect ratio (about 10:1), (ii) the 360 seam, and (iii) per-crop scale/shift inconsistency of relative-depth models.
- Recommended practical recipe (inference, not tested):
  1. Reproject the cylinder to about 12-16 pinhole crops of about 45-60 deg horizontal FoV with 30-50% overlap. Keep native vertical resolution (706 px) or upsample to the model's patch multiple (518 px for DINOv2-based models, which means downsampling).
  2. Run the model on each crop.
  3. Fit a per-crop affine (scale, shift in inverse depth) against either neighbours (360MonoDepth-style) or, better, against the rendered geometry panorama at the hypothesised pose, which you already have in a render-and-compare loop.
  4. Feather-blend, wrapping around the seam with circular padding.
- Panorama-native models (PanDA, DAP, DAC) expect a full 180 deg vertical ERP. Feeding them a 35 deg strip would require padding it into an ERP canvas with mostly empty rows, which is probably worse than sliding crops. This is an inference with no evidence found either way.
- DAP's range-mask idea (binary "farther than X m" heads) maps well onto the lunar case: a head predicting "near / mid / far / sky" bands may be more robust than continuous depth at 1-5 km.

### Gaps
- No paper found that applies depth foundation models to cylindrical (rather than spherical ERP) panoramas, or to strips with small vertical FoV.
- No evaluation of panoramic depth models on outdoor scenes with km-scale ranges. Benchmarks such as Stanford2D3D, Matterport3D and Deep360 are indoor or short-range synthetic.

## Performance on out-of-distribution imagery: synthetic, barren terrain, planetary (Mars, lunar), far range, featureless texture, cast shadows

### Takeaway
The most directly relevant evidence is LuMon (Sekmen et al., METU, CVPR 2026 AI4Space workshop). It zero-shot benchmarks 14 depth models on synthetic, analog and real Chang'e-3 lunar data. With per-image affine alignment, the best models (DA3, MoGe-2, Metric3D v2, DA v2) reach δ1 of about 0.95 on Chang'e-3. All models collapse under harsh polar lighting (CHERI, δ1 about 0.32-0.54). Craters and rocks hurt more than shading. LoRA fine-tuning on synthetic lunar data gave large in-domain gains but no gain on real lunar imagery.

### Cited Findings
- **LuMon** (Aytac Sekmen, Fatih Gunes, Furkan Horoz, Umut Isik, Alp Ozaydin, Altay Topaloglu, Umutcan Ustundas, Alp Yeni, Ersin Soken, Erol Sahin, Gokberk Cinbis, Sinan Kalkan; arXiv 2604.09352, Apr 2026; accepted at the 4th AI4Space Workshop, CVPR 2026). [verified] — [arXiv HTML](https://arxiv.org/html/2604.09352); [project page](https://metulumon.github.io/)
  - Datasets: synthetic LunarSim (Unity) and LuSNAR (UE4, with five geological class masks); analog Etna-LRNT (stereo GT), Etna-S3LI (LiDAR GT) and a new dark analog, CHERI (stereo GT); real Chang'e-3 with new stereo-derived GT. The Chang'e-3 data is from a panoramic camera, but panoramic stitching is not analysed. — [arXiv HTML](https://arxiv.org/html/2604.09352)
  - Zero-shot results (δ1 / AbsRel, most reported with per-image affine alignment):

    | Model | LuSNAR (synthetic) | Chang'e-3 (real) | CHERI (dark analog) |
    |---|---|---|---|
    | DA3 | 0.53 / 0.29 | 0.96 / 0.05 | 0.34 / 0.51 |
    | DA v2 | 0.31 / 0.45 | 0.95 / 0.06 | 0.32 / 0.54 |
    | MoGe-2 | 0.53 / 0.29 | 0.95 / 0.06 | — |
    | Metric3D v2 | 0.61 / 0.25 | 0.95 / 0.05 | — |
    | UniDepthV2 | 0.63 / 0.26 | 0.94 / 0.07 | — |
    | MapAnything | 0.74 / 0.17 | 0.95 / 0.07 | — |
    | VDA | 0.77 / 0.17 | 0.93 / 0.08 | 0.43 / 0.44 |
    | Depth Pro | 0.33 / 0.45 | 0.89 / 0.10 | — |
    | Marigold | 0.62 / 0.24 | 0.91 / 0.09 | — |
    | DepthCrafter | 0.41 / 0.47 | 0.87 / 0.13 | — |
    | MiDaS v3.1 | 0.81 / 0.13 | 0.81 / 0.15 | 0.40 / 0.46 |
    | Lotus | 0.36 / 0.44 | 0.70 / 0.19 | — |
    | DepthAnything-AC | 0.70 / 0.26 | 0.66 / 0.22 | 0.54 / 0.35 (best on CHERI) |

    — [arXiv HTML](https://arxiv.org/html/2604.09352)
  - Metric models generally beat relative models on real and most analog data. On the dark analog CHERI, the relative DepthAnything-AC is best. On Etna-LRNT, nine methods saturate at δ1 = 1.00, so that dataset does not discriminate between models. — [arXiv HTML](https://arxiv.org/html/2604.09352)
  - Failure modes:
    - Craters cause the most severe degradation (δ1 about 0.17-0.45 on LuSNAR crater regions), and rocks are also a major hazard. Shading degrades results less than surface geometry overall.
    - Harsh high-contrast polar lighting breaks nearly all models.
    - Depth Pro fails catastrophically on the shaded Etna-LRNT split (AbsRel about 559) and is sensitive to black border regions; cropping restores it.

    — [arXiv HTML](https://arxiv.org/html/2604.09352); [alphaxiv summary](https://www.alphaxiv.org/abs/2604.09352)
  - Far range: stereo GT is clipped at KITTI-style thresholds because far-range disparity is unreliable. Scale drift is most pronounced at near and far extremes. Sky and extreme distances are masked out of evaluation. — [arXiv HTML](https://arxiv.org/html/2604.09352)
  - Fine-tuning: DA v2 metric-outdoor ViT-L was trained with the encoder frozen and LoRA (rank 8, α = 16) on encoder projections plus a trainable decoder (about 34.1M of 335.3M parameters). Training used AdamW at 5e-5 for 80 epochs, SiLog plus gradient-matching loss, and a 50 m cap, on LuSNAR. Results:
    - LuSNAR: δ1 0.31 to 0.93
    - LunarSim: δ1 0.56 to 0.84
    - Chang'e-3: δ1 0.95 to 0.92 (slightly worse)
    - CHERI: δ1 0.32 to 0.36

    Downstream pose estimation (MADPose) improved. — [arXiv HTML](https://arxiv.org/html/2604.09352)
- **Mars, orbital**: MCTED (arXiv 2509.08027, 2025) builds a Mars elevation-from-imagery dataset. It reports that a very small architecture trained on it beats zero-shot DA v2, but this is orbital, not rover, imagery. [verified at abstract level] — [arXiv 2509.08027](https://arxiv.org/pdf/2509.08027v1)
- **Mars, rover**: an EPSC-DPS 2025 abstract proposes fusing DA v2 relative depth with Mastcam-Z calibrated stereo by fitting range-transformation functions, because DA v2 lacks absolute scale. Only the abstract snippet was seen. — [EPSC-DPS2025-387](https://meetingorganizer.copernicus.org/EPSC-DPS2025/EPSC-DPS2025-387.html?pdf)

### Inferences
- The LuMon Chang'e-3 numbers (δ1 about 0.95 after affine alignment) are encouraging, but they cover near/mid-range stereo-valid pixels (tens of metres), not the 1-5 km horizon band that dominates the upper rows of the panoramas. Far-range ordering on featureless regolith is unproven.
- Your imagery has black sky (an easy sky mask), grayscale input (the models expect RGB, so replicate channels; minor domain shift) and low sun with long shadows. Shadows are both a hazard, since depth models may read dark shadow interiors as holes or far regions, and a cue, since shadow geometry is what the renderer can reproduce if sun azimuth and elevation are known.
- Synthetic-to-real fine-tuning failed to transfer in LuMon. This suggests that fine-tuning on render-generated labels from the same DEM/renderer as your localiser could overfit to renderer appearance. Mixing real panoramas with self-supervised or render-and-compare consistency losses is probably required (see the fine-tuning section).
- Because the localiser compares against a rendered geometry panorama, the most useful foundation-model outputs may be depth discontinuities and occlusion ordering (ridge lines, crater rims) rather than absolute depth. These are exactly the structures LuMon finds hardest (craters, rocks), so expect per-pixel depth to be noisy and plan to use it as a soft cue.

### Gaps
- No published zero-shot evaluation of depth foundation models on Apollo surface photography (Hasselblad pans) or Chang'e-4/Yutu-2 panoramas beyond LuMon's Chang'e-3 set.
- No Mars Navcam/Mastcam zero-shot benchmark of foundation depth models found.
- No quantitative study of foundation-model depth accuracy at 1-5 km ranges in any barren or desert domain.
- LuMon's results for MoGe-2, Metric3D v2 and others on CHERI were partly visible in the extract (about 0.32-0.36 δ1). Full per-dataset tables (Etna-S3LI, LunarSim) were not fully read.

## Skyline/sky segmentation and horizon-line detection as an alternative geometry cue; planetary horizon localisation

### Takeaway
Skyline-to-DEM matching is a mature planetary localisation technique (Mars MER/HiRISE, lunar "Mercator", 2024-2025 lunar CNN variants). With a black lunar sky, skyline extraction is mostly thresholding plus handling of shadowed terrain that also appears black. Some foundation depth models now emit sky masks directly (DA3 MONO/METRIC, MoGe-2 validity mask, DAP range mask).

### Cited Findings
- **Skyline-DEM matching pipeline**: extract the skyline from a rover panorama, render skylines from the DEM at candidate positions, and score similarity as a position likelihood. Mars precedent used MER Pancam panoramas against HiRISE DEMs for post-landing position initialisation. — [Mars rovers localization by matching local horizon to DEMs (AMiner record)](https://www.aminer.cn/pub/5c75707ef56def97986f7f24/mars-rovers-localization-by-matching-local-horizon-to-surface-digital-elevation-models); [NASA NTRS 20190001760](https://ntrs.nasa.gov/api/citations/20190001760/downloads/20190001760.pdf)
- **Mercator** (Palmer et al.): lunar horizon matching against synthetic panoramas from stereophotoclinometry DEMs; reports localisation to within about 6 m over a wide search area. — [library record](https://katalog.lib.cas.cz/KNAV/EdsRecord/edsair,edsair.doi...........f36c85b2cd31e5619e5249c2275a0910)
- **Lunar rover global localisation by horizon-line matching** (Tian, Zhang, Hu; IEEE Trans. Aerospace and Electronic Systems, 2024; Beijing Institute of Technology): projects the DEM into a pose search network and uses feature-level rather than pixel-level horizon matching. It reports better accuracy than other DEM-based methods in high-fidelity lunar simulation. — [BIT record](https://pure.bit.edu.cn/en/publications/global-localization-technology-of-lunar-rover-by-horizon-line-mat/)
- **CMU, Field and Service Robotics 2019**, "Ray Tracing and Use of Shadows as Features for Determining Location in Lunar Polar Terrain": in shadow, the dark sky is hard to distinguish from the skyline, giving a detected skyline "drastically different from the true skyline". Skyline accuracy is also limited by parallax. The paper proposes ray-traced shadows as features. — [CMU RI PDF](https://www.ri.cmu.edu/app/uploads/2020/05/FSR2019__Ray_Tracing_and_Use_of_Shadows_as_Features_for_Determining_Location_in_Lunar_Polar_Terrain__Camera_Ready.pdf)
- **SpaceOps 2025**: compares brute-force correlation and CNN methods for predicting lunar rover location from the terrain outline against a DEM; reports the CNN consistently outperforming (preliminary results). — [SpaceOps 2025 paper 0176](https://publications.spaceops.org/2025/download_by_id.php?id=0176)
- **Stanford 2026** (Dai, Casadesus Vila, Gao; arXiv 2603.17229): adds DEM-derived constraints to lunar stereo visual SLAM and describes skyline matching as providing coarse global localisation. — [arXiv 2603.17229](https://arxiv.org/html/2603.17229v1)
- **Earth skyline detection**:
  - Ahmad, Čadík, Bebis et al. on mountainous skyline extraction. One method uses shallow learned filters plus dynamic programming, is faster than prior methods with comparable accuracy, explicitly targets planetary rovers, and has public code (arXiv 2107.10997).
  - A segmentation comparison of four semantic-segmentation approaches for horizon/sky-line detection.
  - Porzi et al.'s CNN horizon detector is cited as an early deep precedent.

  — [arXiv 2107.10997](https://arxiv.org/abs/2107.10997); [segmentation comparison](https://api.deepai.org/publication/comparison-of-semantic-segmentation-approaches-for-horizon-sky-line-detection); [arXiv 1805.08105](https://www.arxiv.org/pdf/1805.08105)
- **Sky outputs in foundation models**: DA3MONO-LARGE and DA3METRIC-LARGE include sky segmentation. MoGe-2 returns a validity mask that excludes sky. DAP has 10/20/50/100 m range-mask heads. — [DA3 README](https://cdn.jsdelivr.net/gh/bytedance-seed/depth-anything-3@main/README.md); [MoGe-2 doc](https://fal.ai/models/microsoft/moge-2/llms.txt); [DAP](https://www.emergentmind.com/papers/2512.16913)

### Inferences
- For lunar imagery the hard problem is not the sky but separating black sky from black shadowed terrain near the horizon, as the CMU paper describes. A learned "sky vs terrain" head trained on rendered panoramas, where both are known exactly, is likely more valuable than a generic Earth sky segmenter, since Earth sky models key on blue and bright cues absent here.
- The skyline (a 1-D signal of 6965 samples) is compact, nearly lighting-invariant where the terrain is sunlit, and dominated by far (km-scale) terrain. That complements foundation depth, which is most reliable at near and mid range. A combined head (skyline elevation per column plus near-range relative depth) matches each cue's reliability regime.
- Parallax limitation: with terrain at about 5 km and positional errors of tens of metres, skyline change is sub-pixel at far range. Fine localisation must rely on near and mid ridges, which is where depth cues help.

### Gaps
- No public deep skyline detector trained on lunar or Martian panoramas was found, and no lunar skyline benchmark dataset.
- I did not read the SpaceOps 2025 or Tian et al. 2024 full texts, so their accuracy numbers are not reported here.

## Fine-tuning strategies to a new domain with weak or no depth labels

### Takeaway
The options, from cheapest to most involved, are:
1. Freeze the foundation encoder and train a light decoder or LoRA on rendered (DEM-derived) depth, as LuMon did.
2. Teacher-student pseudo-labelling on unlabelled real panoramas with augmentation consistency, as in Depth Anything, Depth Anywhere and PanDA.
3. Self-supervised photometric or relighting objectives, such as Re-Depth Anything (test-time) and EndoDAC (LoRA plus self-supervised video).
4. Render-and-compare supervision, where the loss is the agreement between the predicted geometry panorama and the panorama rendered at the (known or estimated) pose.

LuMon's evidence warns that synthetic-only fine-tuning transfers poorly to real lunar imagery.

### Cited Findings
- **LoRA on synthetic lunar depth**: large in-domain gains, minimal real transfer (Chang'e-3 δ1 0.95 to 0.92, CHERI 0.32 to 0.36). — [LuMon](https://arxiv.org/html/2604.09352)
- **Teacher-student on unlabelled panoramas**:
  - PanDA: a teacher fine-tuned on synthetic panoramas pseudo-labels about 100k unlabelled ones, with Möbius augmentation consistency.
  - Depth Anywhere: cubemap projection of a perspective teacher onto unlabelled 360 data, with invalid-region masking.

  — [PanDA](https://openaccess.thecvf.com/content/CVPR2025/html/Cao_PanDA_Towards_Panoramic_Depth_Anything_with_Unlabeled_Panoramas_and_Mobius_CVPR_2025_paper.html); [Depth Anywhere](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e6c2e85db1f1039177c4495ccd399ac4-Abstract.html)
- **DAP**: combines synthetic UE5 outdoor panoramas with pseudo-labelled web panoramas at scale (about 2M). — [DAP](https://www.emergentmind.com/papers/2512.16913)
- **Re-Depth Anything** (Bhattarai and Rhodin, arXiv 2512.17908, Dec 2025): label-free test-time refinement of DA v2. It updates intermediate embeddings and decoder weights, supervised by Score Distillation Sampling from a 2D diffusion prior via re-lighting, and reports substantial gains over DA v2. A later version applied to DA3 reports state-of-the-art results. Code: github.com/anantarb/Re-Depth-Anything. — [arXiv 2512.17908](https://arxiv.org/html/2512.17908v1)
- **EndoDAC** (arXiv 2405.08672, 2024): adapts Depth Anything to endoscopy with DV-LoRA and self-supervised training on unlabelled video, including self-supervised intrinsics estimation. — [arXiv 2405.08672](https://arxiv.org/pdf/2405.08672.pdf)
- **Classic self-supervised monocular depth** (Monodepth2, Godard et al., ICCV 2019, arXiv 1806.01260) uses view-synthesis photometric loss from video or stereo. It needs multiple views, which single-frame panoramas lack. [prior knowledge] — [arXiv 1806.01260](https://arxiv.org/abs/1806.01260)
- **Metric-scale fusion with stereo** (Mars, EPSC-DPS 2025): fit range-transformation functions between DA v2 output and Mastcam-Z stereo depth. — [EPSC-DPS2025-387](https://meetingorganizer.copernicus.org/EPSC-DPS2025/EPSC-DPS2025-387.html?pdf)

### Inferences
- In your setting, every training panorama with a known (or ground-truth) location already has a rendered geometry panorama: depth, skyline and normals from the DEM. That is weak but real-image-aligned supervision. It avoids LuMon's synthetic-appearance gap because the input images are real and only the labels are rendered. Caveats are DEM resolution (near-field rocks and small craters are absent from orbital DEMs) and pose error. Use robust or scale-invariant losses (SiLog, gradient matching, ordinal or ranking losses) and down-weight near-field rows.
- Suggested low-risk recipe (inference):
  1. Frozen DA3MONO-LARGE or DA v2-S/B encoder (Apache-2.0), DINOv2 features.
  2. LoRA (rank 8-16) plus a new light head that predicts banded inverse depth or DAP-style range masks (for example under 50 m, 50-500 m, 500 m-2 km, over 2 km, and sky) per column and row of the cylindrical panorama.
  3. Supervise with DEM-rendered labels at known poses.
  4. Add a consistency loss between overlapping crops and horizontal circular shifts (the analogue of PanDA's Möbius consistency for cylinders).
  5. Optionally add a zero-shot teacher distillation term on unlabelled panoramas to prevent forgetting.
- Rather than fine-tuning the depth model at all, a cheaper first experiment is to use frozen foundation-model depth and features as an extra input channel to the existing geometry head, then measure whether localisation improves. LuMon suggests the zero-shot structure is already reasonable on real lunar imagery after affine alignment.
- Grayscale input: replicate to three channels. Optionally fine-tune with a contrast and gamma augmentation that mimics low-sun lunar photometry. The DepthAnything-AC result on dark CHERI suggests models trained for adverse lighting help in the darkest conditions.

### Gaps
- No published work found that uses render-and-compare (DEM-rendered panorama) supervision to fine-tune a depth foundation model for planetary localisation.
- No evidence on whether DINOv2/DINOv3 features remain discriminative on monotonous regolith at km range. This should be tested empirically, for example with feature-similarity heatmaps between real and rendered panoramas.
