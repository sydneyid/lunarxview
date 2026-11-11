# Remote-sensing and planetary foundation models as map encoders for 5 m/px grayscale lunar shaded relief

Scope note: research done 2026-11-11 under a tight tool budget (about 16 searches and fetches). Items marked **[fetched]** were checked against a primary page during this session. Items marked **[memory]** come from the researcher's prior knowledge of the literature (cutoff mid-2026) and were not re-verified in this session. Treat licence and weight details marked [memory] as needing a check before use.

## Q1. Earth remote-sensing SSL / foundation models: pretraining data, bands, GSD, weights, transfer

### Takeaway
Almost all Earth geospatial foundation models (GFMs) were pretrained on multispectral Sentinel-2, Landsat or HLS imagery at 10–30 m, or on RGB VHR at about 0.3–1 m. None was pretrained on single-band shaded relief. Recent independent benchmarks find that general natural-image models (DINOv2, DINOv3-web) match or beat most GFMs once the input is RGB or VHR. Among Earth models, the strongest candidate for dense height-from-image is DINOv3-SAT (SAT-493M), the satellite-pretrained DINOv3 variant. Models whose pretraining includes a DEM modality (TerraMind, Copernicus-FM, Galileo) are the only Earth GFMs that have "seen" topography.

### Cited Findings
**Catalogue (Earth observation)**
- **DINOv3 SAT-493M** (Siméoni et al., Meta, arXiv 2508.10104, 2025). DINOv3 trained on SAT-493M, a large satellite-imagery set, with RGB-only input. Released backbones are `facebook/dinov3-vitl16-pretrain-sat493m` (ViT-L/16, 300M params, distilled) and `facebook/dinov3-vit7b16-pretrain-sat493m` (6.7B). Access needs a request through the DINOv3 downloads page. **[fetched]** — [Meta DINOv3 blog](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/); [DINOv3 paper](https://arxiv.org/pdf/2508.10104); [repo docs mirror](https://docsearch.algolia.com/mcp/docs/repo/facebookresearch/dinov3)
  - The DINOv3 paper reports that the RGB-only SAT model, with a frozen backbone, beats prior methods on 3 unsaturated GEO-Bench classification tasks and on 5 of 6 segmentation tasks, against comparison models that use all optical bands. **[fetched, author-reported]** — [DINOv3](https://arxiv.org/pdf/2508.10104)
  - **Height regression evidence.** Meta and WRI released Canopy Height Maps v2 (CHMv2, 10 March 2026), which moves from a DINOv2 to a DINOv3 SAT-493M backbone with a DPT head (`facebook/dinov3-vitl16-chmv2-dpt-head`, hub entry `dinov3_vitl16_chmv2`). Meta reports that mean canopy-height error in a Kenya region fell from 4.1 m (DINOv2) to 1.2 m (DINOv3 satellite). **[fetched, vendor-reported]** — [Meta CHMv2 blog](https://ai.meta.com/blog/world-resources-institute-dino-canopy-height-maps-v2/)
  - DINOv3 weights use Meta's custom "DINOv3 License", not Apache. **[memory]**
- **SatMAE** (Cong et al., NeurIPS 2022, arXiv 2207.08051). MAE with temporal and spectral group encodings, pretrained on fMoW-RGB and fMoW-Sentinel (13 Sentinel-2 bands). Weights are on GitHub (sustainlab-group/SatMAE). **[memory]** — [arXiv](https://arxiv.org/abs/2207.08051)
- **Scale-MAE** (Reed et al., ICCV 2023, arXiv 2212.14532). Uses a GSD-aware positional encoding and multiscale reconstruction, pretrained on fMoW-RGB at variable GSD. Weights are on GitHub (bair-climate-initiative/scale-mae). **[memory]** — [arXiv](https://arxiv.org/abs/2212.14532)
- **Cross-Scale MAE** (Tang et al., NeurIPS 2023, arXiv 2401.15855). Adds cross-scale consistency to MAE for multiscale RGB remote sensing. **[memory]** — [arXiv](https://arxiv.org/abs/2401.15855)
- **SpectralGPT** (Hong et al., IEEE TPAMI 2024, arXiv 2311.07113). Uses 3D spectral-spatial tokens on Sentinel-2 (12 bands), so it is fundamentally multispectral. **[memory]** — [arXiv](https://arxiv.org/abs/2311.07113)
- **Prithvi-100M** (Jakubik et al., arXiv 2310.18660, 2023; NASA/IBM). A temporal ViT MAE on HLS, using 6 bands at 30 m over the contiguous US. Apache-2.0 on Hugging Face (ibm-nasa-geospatial). **Prithvi-EO-2.0** (Szwarcman et al., arXiv 2412.02732, 2024) has 300M and 600M variants pretrained on about 4.2M global HLS time series, with temporal and location embeddings, also Apache-2.0. **[memory]** — [Prithvi](https://arxiv.org/abs/2310.18660); [Prithvi-EO-2.0](https://arxiv.org/abs/2412.02732)
- **TerraMind** (Jakubik et al., IBM/ESA, arXiv 2504.11171, 2025). An any-to-any generative multimodal model trained with masked discrete tokens on TerraMesh: S1, S2, LULC, NDVI, **Copernicus DEM**, captions and coordinates. Apache-2.0. This is the recipe the NASA-IBM lunar model adapts (see Q2). **[memory; the lunar link is fetched]** — [arXiv](https://arxiv.org/abs/2504.11171)
- **SkySense** (Guo et al., CVPR 2024, arXiv 2312.10115). A multimodal spatiotemporal model of about 2B params, pretrained on about 21.5M sequences of WorldView-3 RGB VHR, Sentinel-2 and Sentinel-1. Weights are restricted or on request. **[memory]** In a Nov 2026 VHR benchmark, SkySense leads when labels are scarce. **[fetched]** — [arXiv](https://arxiv.org/abs/2312.10115); [VHR-Bench](https://arxiv.org/html/2611.08003v1)
- **SatlasPretrain** (Bastani et al., ICCV 2023, arXiv 2211.15660; Allen AI). Supervised multi-task pretraining, not SSL, on NAIP (about 1 m) and Sentinel-2, with Swin and ResNet backbones and open weights. **[memory]** — [arXiv](https://arxiv.org/abs/2211.15660)
- **CROMA** (Fuller, Millard, Green, NeurIPS 2023, arXiv 2311.00566). Contrastive plus MAE learning over Sentinel-1 SAR and Sentinel-2 MSI. **[memory]** — [arXiv](https://arxiv.org/abs/2311.00566)
- **DOFA** (Xiong et al., arXiv 2403.15356, 2024). A wavelength-conditioned hypernetwork generates patch-embedding weights for any band set, including SAR, RGB, MSI and HSI. In principle it can take a 1-channel input given a wavelength. **[memory]** — [arXiv](https://arxiv.org/abs/2403.15356)
- **RemoteCLIP** (Liu et al., IEEE TGRS 2024, arXiv 2306.11029). CLIP fine-tuned on remote-sensing image-text pairs, RGB only. **[memory]** — [arXiv](https://arxiv.org/abs/2306.11029)
- **GFM** (Mendieta et al., ICCV 2023). Continual pretraining from an ImageNet-22k teacher on the GeoPile RGB data. **[fetched link]** — [CVF](https://openaccess.thecvf.com/content/ICCV2023/papers/Mendieta_Towards_Geospatial_Foundation_Models_via_Continual_Pretraining_ICCV_2023_paper.pdf)
- **SSL4EO-S12** (Wang et al., arXiv 2211.07044; IEEE GRSM 2023). A dataset of S1 and S2 time series with MoCo, DINO, MAE and data2vec ResNet/ViT weights. Open. **[memory]** — [arXiv](https://arxiv.org/abs/2211.07044)
- **Clay** (Clay Foundation, v1 and v1.5, 2024–25). A wavelength-aware MAE ViT over Sentinel-2, Landsat, Sentinel-1, NAIP and LINZ aerial imagery. Apache-2.0. **[memory]** — [Clay docs](https://clay-foundation.github.io/model/)
- **Copernicus-FM / Copernicus-Pretrain** (Wang et al., arXiv 2503.11849, ICCV 2025). A dynamic hypernetwork extended to any Sentinel mission plus metadata. Copernicus-Pretrain has about 18.7M aligned images, and I believe it includes Copernicus DEM GLO-30. **[memory, DEM inclusion uncertain]** — [arXiv](https://arxiv.org/abs/2503.11849)
- **Galileo** (Tseng et al., arXiv 2502.09356, 2025). A multimodal pretraining model whose inputs include SRTM elevation and slope alongside optical, SAR and weather data. **[memory]** — [arXiv](https://arxiv.org/abs/2502.09356)

**Benchmark evidence on GFMs vs. generic models**
- VHR-Bench (Sharma, Adorni, Pham, Tiede, Lefèvre, arXiv 2611.08003, 5 Nov 2026) compares 12 encoders on 10 datasets at GSD ≤1.5 m. Its findings:
  - Natural-image and VHR-specific pretraining both transfer well.
  - At full labels, DINOv3 ViT-L (web) edges ahead of SkySense.
  - Encoders pretrained only at Sentinel or Landsat scale transfer worst under RGB input.
  - Continued pretraining of DINOv3 on 1.02M VHR tiles helps, especially with scarce labels.
  - The benchmark has no height or DSM task and no single-channel test. **[fetched]** — [VHR-Bench](https://arxiv.org/html/2611.08003v1)
- PANGAEA (Marsocci et al., arXiv 2412.04204) reports that most GFMs pretrained on lower-resolution imagery fall behind on high-resolution data, except CROMA and DOFA. **[fetched via search snippet]** — [PANGAEA](https://arxiv.org/html/2412.04204v1)
- An independent blog evaluation of high-resolution SAR object detection found that generic DINOv2 and DINOv3-web beat GFMs, with DINOv3-SAT the best GFM. SAR is single-channel, and this is weak, non-peer-reviewed evidence. — [Makkar substack](https://nikhilmakkar.substack.com/p/performance-of-geo-foundation-models)
- CrossEarth (arXiv 2410.22629), which is DINOv2-based, reports that other GFMs collapse under band shifts from RGB to IRRG. — [alphaXiv](https://www.alphaxiv.org/abs/2410.22629)

### Inferences
- Multispectral-native models (SatMAE-MS, SpectralGPT, Prithvi, CROMA, SSL4EO-S2, Copernicus-FM) are poorly matched to a 1-band, 5 m shaded render. Feeding grayscale into them means either replicating the band, which puts it off-distribution, or using DOFA-style wavelength conditioning, which is untested on shaded relief.
- For an Earth model, DINOv3-SAT ViT-L is the most defensible alternative to DINOv2. It has the best reported dense-height transfer (CHMv2). Its pretraining GSD (sub-metre Maxar-like RGB) is finer than 5 m, but it is RGB, so grayscale-to-3-channel replication is a mild shift. This is inference: its value on Hapke-shaded lunar relief has not been tested.
- TerraMind and Galileo are the only Earth GFMs with explicit elevation tokens. TerraMind's image-to-DEM generation is conceptually closest to "infer height from shading", but it was trained on Sentinel-2 at 10 m with Earth land cover and vegetation, not shading-dominated imagery.

### Gaps
- I found no published evaluation of any Earth GFM on single-band panchromatic or hillshade input, and none on DEM regression from shaded relief.
- Exact weight licences for Scale-MAE, SatMAE, SkySense and Copernicus-FM were not re-verified this session.
- I could not confirm whether a "SkySense V2" or a DINOv3 SAT distilled ViT-B/S exists.

## Q2. Planetary-specific models and datasets, and learned shape-from-shading / DEM estimation

### Takeaway
2026 produced several lunar foundation models. Two of them include LROC NAC panchromatic imagery and DEMs in pretraining, and so are the closest domain match to the user's input:
- the NASA-IBM Lunar Foundation Model (Apache-2.0), which has co-registered NAC at 1 m and NAC-stereo DTM, slope and aspect at 3 m;
- LANYUE (gated Hugging Face weights), which spans 0.38–100 m and accepts NAC alone.

On Mars, CTX at about 5–6 m/px grayscale is almost exactly the user's GSD and band count, and MOMO (CVPR 2026) releases a CTX-specific checkpoint. For single-image DEM estimation, the lunar literature is dominated by supervised CNN, GAN or diffusion models plus SfS refinement, not SSL backbones.

### Cited Findings
**Lunar foundation models**
- **NASA-IBM Lunar Foundation Model** (Fraccaro, Roy, Ramachandran, Bernabé-Moreno et al., "Multimodal-Multiresolution Foundation Model for Lunar Remote Sensing", arXiv 2609.13283, Sept 2026; Hugging Face `nasa-ibm-ai4science/NASA-IBM-Lunar-Foundation-Model`; **Apache-2.0**). **[fetched]** — [HF model card](https://huggingface.co/nasa-ibm-ai4science/NASA-IBM-Lunar-Foundation-Model); [arXiv](https://arxiv.org/abs/2609.13283); [NTRS PDF](https://ntrs.nasa.gov/api/citations/20260008697/downloads/Lunar_FM_strives.pdf?attachment=true)
  - Architecture: ViT-B encoder (768 dim, 12 layers) with a 12-layer decoder and a TerraMind-style masked discrete-token objective. Nine modality-specific FSQ VQ-VAE tokenizers. Input is 256×256 with patch 16 at pretraining; FlexiViT embeddings are used, and reported results use patch 8. Illumination angles and footprint are encoded as text-token context.
  - Pretraining data, SomBench: about 2M tile bundles (963,609 WAC-anchored and 1,000,113 NAC-anchored).
    - NAC family (512 m tiles): panchromatic `nac` at 1 m, 1 channel, plus NAC-stereo DTM, slope and aspect (sin/cos) at 3 m.
    - WAC family (51.2 km tiles): 5-band visible at 100 m, UV at 500 m, and SLDEM2015 DTM, slope and aspect at 60 m.
    - NAC coverage is restricted to 1,095 frames with stereo DTMs.
    - Hillshade is not a modality.
  - Reported results (5 seeds):
    - WAC Robbins craters: mAP 0.254 vs. 0.231 for SwinV2-B (50% data).
    - NAC meter-scale craters: 0.154 vs. 0.155, so comparable.
    - Irregular Mare Patches: IoU 0.571 vs. 0.569 for ConvNeXtV2-B.
    - Polar ice prospectivity: RMSE 0.029 vs. 0.038.
  - Stated limitation: the model "maintains no geodetic reference frame". Generated DTMs have correct shape but an elevation offset.
  - Authors note that ablations separating lunar pretraining from tokenization and mixed resolution are not yet run.
- **SomBench** dataset (same group, arXiv 2609.13277, 2026). Designed for both SSL pretraining and standardized downstream evaluation. — [arXiv PDF](https://arxiv.org/pdf/2609.13277); [press](https://www.unite.ai/ibm-and-nasa-open-source-lunar-foundation-model-with-sombench-dataset/)
- **LANYUE** ("A Lunar Foundation Model for Unified Representation Learning"; GitHub LLuKaoo/LANYUE; code MIT; weights `LLukaoo/LANYUE` `lanyue-hivit-base.pth` on Hugging Face, gated behind manual approval; weights licence not stated; authors and venue not listed on the repo). **[fetched]** — [GitHub](https://github.com/LLuKaoo/LANYUE)
  - Architecture: HiViT encoder with modality-specific patch embeddings, geology-aware masking, physical-scale encoding and spherical geolocation encoding.
  - Pretraining data: CE-2 DOM, CE-2 DEM, LROC WAC, SLDEM, Mini-RF and LROC NAC, about 3.29M samples at 0.38–100 m/px. NAC is added through a frozen-teacher distillation stage (182,220 NAC samples).
  - Input: accepts any subset of modalities, including NAC alone, as `[B,1,H,W]` normalized tensors.
  - LANYUE-Bench (12 tasks) covers craters, rilles, boulders, optical-SAR registration, crater instance retrieval, age classification and PSR identification. It has no DEM-regression task, and no numeric scores appear in the README text.
- **Moonstone / MG-MAE** (Prasad and Mazumder, arXiv 2607.03644, July 2026; listed as ECCV 2026). A modality-grouped MAE over a 28-channel global lunar stack at 128 ppd (about 237 m) from 7 instrument families. Reported to beat scratch, ImageNet and vanilla MAE on 6 tasks. Data and code are public; weight release is not explicit. **[fetched]** — [arXiv](https://arxiv.org/abs/2607.03644)

**Mars foundation models**
- **MOMO** (Purohit, Gajera, Mehta, Tokas, Adler, Lu, Dickenshied, Diniega, Bue, Rebbapragada, Kerner; CVPR 2026; arXiv 2604.02719). **[fetched]** — [arXiv](https://arxiv.org/abs/2604.02719); [CVF](https://openaccess.thecvf.com/content/CVPR2026/papers/Purohit_MOMO_Mars_Orbital_MOdel_Foundation_Model_for_Mars_Orbital_Applications_CVPR_2026_paper.pdf); [GitHub](https://github.com/kerner-lab/MOMO)
  - Method: sensor-specific SSL on HiRISE, CTX and THEMIS (0.25–100 m/px, about 12M samples), merged by task arithmetic with an "Equal Validation Loss" checkpoint selection.
  - Weights: sensor checkpoints `ctx.pth`, `hirise.pth` and merged `momo.pth` are on GitHub.
  - Reported to beat ImageNet, Earth-observation FMs, sensor-specific and supervised baselines on 9 Mars-Bench tasks, especially segmentation. No DINOv2 comparison is named in the abstract.
- **CTX Mars vision foundation model** (Fang et al., JGR: Machine Learning and Computation, 2026, doi 10.1029/2025JH000827). A ViT MAE pretrained on about 4M CTX images. The authors caution that HiRISE use needs domain adaptation. Full text was blocked (HTTP 403), so details come from a search summary. — [Wiley](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2025JH000827); [LPSC 2025 abstract 1374](https://www.hou.usra.edu/meetings/lpsc2025/pdf/1374.pdf)
- Earlier work: "Investigating the Benefits of Foundation Models for Mars" (Tenth Mars conf. 2024, abstract 3535). The search summary indicates in-domain CTX pretraining on about 1M patches can beat ImageNet on some tasks. — [USRA abstract](https://www.hou.usra.edu/meetings/tenthmars2024/pdf/3535.pdf)

**Learned single-image DEM / shape-from-shading on the Moon**
- **Schrödinger-Bridge lunar topography** (Repasky, Mazarico, Barker, Bertone, Sabaka, Xie; The Planetary Science Journal, 2026; NASA GSFC PGDA product 106). **[fetched]** — [PGDA](https://pgda.gsfc.nasa.gov/products/106)
  - Method: a ViT-backbone Schrödinger Bridge in the latent space of a topography VAE. It super-resolves a 320 m a-priori DEM to 20 m, conditioned on optical images.
  - Training data: 91,708 LOLA polar patches (96×96 at 20 m) ray-traced under 360 illumination directions to emulate NAC, including swath gaps.
  - Results: held-out RMS elevation error of 5–6 m (about 25–30% of a pixel) and mean slope error below 2°.
  - Availability: code, models and rendered data on Zenodo, doi:10.5281/zenodo.14170309.
  - This is the closest published analogue to "synthetic renders of a DEM, then learn height".
- **Combined DL + SfS pixel-resolution lunar DTM** (Chen, Hu, Gläser, Oberst et al.; ISPRS Archives, about 2022). A CNN predicts an initial NAC-resolution DTM from a single NAC image, which SfS then refines. Follow-up: "CNN-based Large Area Pixel-resolution Topography Retrieval from Single-view LROC NAC Images Constrained with SLDEM" (about 2022–23). Earlier: **LDEMGAN** (GAN that takes a monocular image plus a low-res DEM). Authors and venue years are inferred from search snippets and are uncertain. — [ISPRS PDF](https://pdfs.semanticscholar.org/dcce/2770848330c261945475f683d4097ac53717.pdf); [ResearchGate](https://www.researchgate.net/publication/365125125_CNN-based_Large_Area_Pixel-resolution_Topography_Retrieval_from_Single-view_LROC_NAC_Images_Constrained_with_SLDEM)
- **ELunarDTMNet** (about 2024). An efficient network for high-resolution lunar DTM from single-view orbiter images; venue not verified. — [ResearchGate](https://www.researchgate.net/publication/385926362_ELunarDTMNet_Efficient_reconstruction_of_high-resolution_lunar_DTM_from_single-view_orbiter_images)
- **Classical baseline:** Alexandrov and Beyer, "Multiview Shape-From-Shading for Planetary Images", Earth and Space Science 2018 (ASP). Includes single-image SfS on NAC with the Lunar-Lambert reflectance model. — [Wiley](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2018EA000390)

### Inferences
- For a 5 m/px single-band shaded map, these encoders match the domain much better than ImageNet:
  - **NASA-IBM Lunar FM** (NAC pan + DTM, slope and aspect co-learned, so features should encode shading-to-relief relations; Apache-2.0, ViT-B);
  - **LANYUE** (NAC-only input supported; DEM sources in pretraining);
  - **MOMO `ctx.pth`** (Mars CTX at about 6 m grayscale, so close in GSD and band count, though on a different body).
- Domain mismatch is still a concern. Real NAC is 1 m, has variable sun geometry and albedo variation, and contains artifacts. The user's map is a synthetic Hapke render with one fixed illumination (azimuth 90°, elevation 20°). The NASA-IBM model conditions on illumination metadata, which may be an advantage if that conditioning can be supplied.
- The NASA-IBM card reports that DTM shape is right but the offset is wrong. That fits a relative-height target. Absolute height would need an external anchor.
- Moonstone (237 m) is too coarse for 5 m maps.
- None of these models has been benchmarked against DINOv2 or DINOv3 on lunar data in the material I saw. Their stated baselines are ImageNet, SwinV2 or ConvNeXtV2, or scratch. So the claim that they would beat DINOv2 as a map encoder is unproven. A direct frozen-feature probe on the user's data is the only way to decide.

### Gaps
- No lunar FM reports a DEM-regression downstream task with numbers against DINOv2.
- I did not verify LANYUE's paper venue or authors, its weight licence, or Moonstone's weight release.
- I could not access the Fang et al. JGR-MLC full text.
- I found no SSL model trained on LOLA or SLDEM DEMs alone, and no "DEM foundation model" for the Moon or Earth. The Earth DEM-SSL work is small-scale: masked DEM encoding, arXiv 2309.03367; LiDAR terrain SSL, arXiv 2311.01188. — [2309.03367](https://arxiv.org/abs/2309.03367); [2311.01188](https://arxiv.org/pdf/2311.01188)

## Q3. Evidence on single-band grayscale input and height/DEM regression from shaded images

### Takeaway
Direct evidence is thin. Encoders trained on grayscale planetary imagery do exist (lunar NAC; Mars CTX and HiRISE). The best height-regression evidence for an SSL backbone comes from DINOv3-SAT canopy height on Earth RGB and from supervised lunar single-image DEM networks. No study tests SSL backbones on Hapke-rendered shaded relief.

### Cited Findings
- NAC is single-channel 1 m panchromatic inside the NASA-IBM model. NAC-anchored and WAC-anchored samples are never mixed. — [HF card](https://huggingface.co/nasa-ibm-ai4science/NASA-IBM-Lunar-Foundation-Model)
- LANYUE takes `[B,1,H,W]` inputs per modality and supports NAC-only inference. — [GitHub](https://github.com/LLuKaoo/LANYUE)
- DINOv3-SAT reduced canopy-height error from 4.1 to 1.2 m relative to DINOv2 in Meta's Kenya example. This is dense height regression from overhead RGB, but tree height is not terrain height from shading. — [Meta CHMv2](https://ai.meta.com/blog/world-resources-institute-dino-canopy-height-maps-v2/)
- A 2025 paper adapts a monocular-depth foundation model to produce metric DEMs from optical imagery with an SRTM prior. This suggests depth-pretrained models (for example Depth Anything-style) are a viable alternative family. — [arXiv 2507.09681](https://arxiv.org/html/2507.09681)
- Supervised lunar single-image DEM results:
  - Schrödinger Bridge: RMS 5–6 m at 20 m/px. — [PGDA](https://pgda.gsfc.nasa.gov/products/106)
  - CNN+SfS: the SfS refinement adds detail faithful to NAC beyond the CNN output. — [ISPRS PDF](https://pdfs.semanticscholar.org/dcce/2770848330c261945475f683d4097ac53717.pdf)
- No benchmark among VHR-Bench, PANGAEA and GEO-Bench evaluates single-channel or hillshade inputs. — [VHR-Bench](https://arxiv.org/html/2611.08003v1); [PANGAEA](https://arxiv.org/html/2412.04204v1)

### Inferences
- With one fixed illumination, height inference reduces largely to learning a fixed photometric inverse plus a spatial prior. A CNN or ViT trained or fine-tuned directly on the user's synthetic renders may matter more than which SSL pretraining was used. Pretrained backbones mainly help with few labels or with sim-to-real transfer.
- Depth-estimation foundation models (Depth Anything v2, MiDaS, Marigold) are a plausible encoder family for height regression from shading that this brief did not cover. Worth a separate check.

### Gaps
- No ablation found comparing grayscale replicated to RGB against a learned 1-channel stem for DINOv2 or DINOv3 on remote-sensing height tasks.
- No study found of how Hapke vs. Lambert rendering affects learned feature transfer.

## Q4. Lunar/planetary absolute localisation by matching ground or descent imagery to orbital maps

### Takeaway
There are three families: horizon/skyline-to-DEM matching (classical, increasingly feature-level), crater-landmark matching (CNN detectors plus a catalogue; dominant for descent/TRN and also for rovers), and learned cross-view rover-to-satellite image matching (new in 2026, near-pixel accuracy on Yutu-2). Representations are horizon curves or features rendered from DEMs, crater ellipses, or learned graph and patch features on orbital images.

### Cited Findings
- **WARG, "Globally Localizing Lunar Rover in Pixels via Graph Alignment"** (Chen, Yang, Liu, Zhang, Wang, Bo, Zhang, Liu; arXiv 2606.10602, June 2026, preprint). **[fetched]** — [arXiv](https://arxiv.org/abs/2606.10602)
  - Method: cross-view rover-to-satellite matching with unified graph learning and reprojected graph matching; 1.56M params; 5.49 Hz on an A6000.
  - Orbital input: imagery at 1.40 m/px. No DEM is used.
  - Results: 0.32 m on the synthetic LuSNAR set, 3.63 m zero-shot on a synthetic south-pole region, and 1.68 m on real Yutu-2 data within a 100×100 m search area.
- **Global Localization of Lunar Rover by Horizon Line Matching** (IEEE conference paper, 2024, doc 10609750). An RGB-D rover projects the DEM over a pose-search network to build a horizon-line dataset, then uses feature-level rather than pixel-level horizon matching. Also applied to Yutu-type data. Authors not verified. — [IEEE](https://ieeexplore.ieee.org/document/10609750/)
- **Mars rover horizon-to-DEM localisation** (Chiodini et al., about 2017). Matches the local horizon and peaks to an orbital DEM, followed by Bayesian estimation. — [ResearchGate](https://www.researchgate.net/publication/318891926_Mars_rovers_localization_by_matching_local_horizon_to_surface_digital_elevation_models)
- **Visual SLAM with DEM anchoring for lunar surface navigation** (arXiv 2603.17229, 2026). Learned feature matching plus DEM height and surface-normal factors in a pose graph. ATE is 7.71 m with DEM anchoring. — [arXiv](https://arxiv.org/html/2603.17229)
- **Crater-based rover localisation:**
  - Matthies et al., "Lunar Rover Localization Using Craters as Landmarks", arXiv 2203.10073. — [arXiv](https://arxiv.org/pdf/2203.10073)
  - LunarNav (JPL), which notes that horizon methods depend on terrain relief and horizon distance. — [ResearchGate](https://www.researchgate.net/publication/370796230_LunarNav_Crater-based_Localization_for_Long-range_Autonomous_Lunar_Rover_Navigation)
  - ShadowNav, crater-based localisation in darkness and PSRs (arXiv 2301.04630; 2405.01673). — [2301.04630](https://arxiv.org/pdf/2301.04630); [2405.01673](https://arxiv.org/pdf/2405.01673)
  - Map-guided coarse-to-fine multiview crater matching (2025). — [ResearchGate](https://www.researchgate.net/publication/394130034_Map-Guided_Coarse-to-Fine_Lunar_Rover_Localization_via_Multiview_Crater_Matching)
- **Descent and landing TRN:**
  - LunaNet (Downes, Steiner, How; MIT, AIAA SciTech 2020 and arXiv 2007.07702). A CNN crater detector is matched to a catalogue in an EKF and converges faster and more accurately than a classical detector. — [arXiv](https://arxiv.org/abs/2007.07702); [AIAA](https://arc.aiaa.org/doi/abs/10.2514/6.2020-1838)
  - "Deep Learning-Based Lunar Crater Terrain Relative Navigation" (Candan, arXiv 2606.14776, 2026). Hungarian matching plus consensus outlier removal; recovers from 5 km initial offsets to a few hundred metres in simulation. — [arXiv](https://arxiv.org/html/2606.14776v1)
  - VISINAV (Mourikis et al.) uses 2D-3D descent-image-to-map landmark correspondences.
- An Energy-Aware Meta-Learning framework for lunar rover localisation was presented as an ERAU poster in 2026; minor, not peer-reviewed. — [ERAU](https://commons.erau.edu/discovery-day/db-discovery-day-2026/poster-session/88/)

### Inferences
- Of all the methods found, the user's pipeline (panorama skyline vs. shaded-map and DEM, see `skyline_check.py` and `horizon.py`) is closest to the horizon-line DEM matching family. The 2024 IEEE paper's feature-level horizon matching against DEM-rendered horizons is the nearest published precedent.
- WARG shows that learned ground-to-orbital-image matching works on real lunar data at about 1.4 m/px. It uses orbital imagery (shaded appearance), which supports using a learned map encoder on the shaded map rather than only the DEM. Its backbone was not stated in the abstract.
- No localisation paper found uses a remote-sensing or lunar foundation model as the map encoder. This is an open niche.

### Gaps
- Backbone details for WARG were not available in the abstract.
- Authors of the IEEE horizon-matching paper were not verified.
- I found no learned skyline-to-DEM method for the Moon that uses foundation-model features. Earth analogues (for example Saurer et al. or Baatz et al. horizon matching; GeoLocate-style skyline nets) are out of scope here and were not re-searched.
