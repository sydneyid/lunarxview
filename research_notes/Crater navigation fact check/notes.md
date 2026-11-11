# Crater / landmark navigation: fact check (Nov 2026)

Project context: 360-degree ground panorama (camera 2.5 m above ground, north-aligned) matched to a 5 m/px shaded ortho map. Craters are detected in both views (CenterNet-style U-Net trained on synthetic renders) and matched with pair-wise geometric hashing: 2 bearings + 2 map craters give a camera position, which is kept if both size-implied ranges agree.

Legend: [V] = checked against a primary page or PDF in this session. [A] = only abstracts, indexes or secondary snippets seen. [U] = not verified. "Inference" marks my own reasoning.

---

## 1. Mars 2020 Lander Vision System (LVS): SUPPORTED, but it did NOT match craters

- [V] LVS did terrain-relative navigation during EDL, matching descent images to an onboard orbital map and fusing the matches with IMU data. Required error was under 40 m. Perseverance touched down about 5 m from the target LVS selected (2021).
  - JPL Robotics TRN page: https://robotics.jpl.nasa.gov/what-we-do/flight-projects/mars-2020-rover/terrain-relative-navigation
- [V] **Features: image-patch template correlation, not craters.** Each descent image is warped to the map frame using altitude and attitude, then matched in two stages:
  - Coarse: about 15 landmarks over 3 images, 128x128 templates searched in 1024x1024 windows with a frequency-domain correlator.
  - Fine: up to 150 landmarks per image, 15x15 templates in 100x100 windows with a spatial correlator.
  - Map scale: 12 m/px for coarse, 6 m/px for fine.
- [A] Map paper: Cheng, Ansar, Johnson et al., "Making an Onboard Reference Map From MRO/CTX Imagery for Mars 2020 LVS," *Earth and Space Science* 8 (2021), doi:10.1029/2020EA001560.
  - The title says the map came from CTX. The JPL web page says "HiRISE". Trust the paper for the map source.
- Earlier JPL crater-landmark work did exist [A]: Cheng & Ansar, "Landmark Based Position Estimation for Pinpoint Landing on Mars," ICRA 2005, pp. 1573-1578.
  - They detected elliptical craters and matched them to a crater database.
  - PDF: https://www-robotics.jpl.nasa.gov/media/documents/ppl_icra2005.final.pdf
  - The flown LVS used patch correlation instead.

## 2. JAXA SLIM (Jan 2024): SUPPORTED, but the accuracy figure needs care

- [V] SLIM's vision-based navigation (VBN) extracts craters from navigation-camera images and matches them to an onboard crater map, giving a 3-DoF position.
  - Source: Ishida, Fukuda, Kariya, Sawai, Sakai, "Ground-In-The-Loop Backup System for SLIM's Vision-based Navigation," SpaceOps 2025, https://publications.spaceops.org/2025/download_by_id.php?id=0078
  - Its references for the method: crater detection by PCA (Okada et al., *Aerosp. Technol. Jpn.* 17, 2018); crater-based linear features (Kariya et al., *Aerosp. Technol. Jpn.* 17, 2018); Takadama et al. (CRC Press, 2023).
  - [U] I did not read the matching algorithm itself.
- [V] Accuracy, from the JAXA 25 Jan 2024 briefing (https://global.jaxa.jp/press/2024/01/file/jaxa_doc01_20240125_e.pdf):
  - At about 50 m altitude, before obstacle avoidance, the horizontal error was 3.4 m and 10.2 m for the two obstacle-detection frames.
  - JAXA's conclusion: accuracy "less than 10m, and probably about 3~4m".
  - The final touchdown point was about 55 m east, after a main-engine anomaly and retargeting. So "~10 m pinpoint landing" means navigation and guidance accuracy before 50 m altitude, not the touchdown offset.
- [A] Flight-results paper: Ishida et al., "Vision-based navigation and obstacle detection flight results in SLIM lunar landing," *Acta Astronautica* 226 (2025) 772-781, doi:10.1016/j.actaastro.2024.11.002.
  - It frames the result against the mission's 100 m pinpoint requirement.

## 3. LunaNet and DeepMoon: SUPPORTED, with one caveat

- [V] LunaNet: Downes, Steiner, How, "Lunar Terrain Relative Navigation Using a Convolutional Neural Network for Visual Crater Detection."
  - Versions: ACC 2020 (arXiv:2007.07702); related AIAA SciTech 2020 paper; journal version in *J. Aerospace Information Systems* 2021, doi:10.2514/1.I010884.
  - Method: a U-Net-style CNN plus image processing, initialised from DeepMoon weights. Detected craters are matched to a known crater database near the predicted pose, then tracked in an EKF.
  - **Caveat:** matching is local, using a pose prior. It is not lost-in-space constellation matching.
  - Result: about 60% lower final position error than an EKF using an image-processing crater detector.
- [V] DeepMoon: Silburt et al., "Lunar Crater Identification via Deep Learning," *Icarus* 317 (2019) 27-38, doi:10.1016/j.icarus.2018.06.022, arXiv:1803.02192.
  - A U-Net-style CNN on LRO/Kaguya DEM images outputs rim masks, then template matching extracts crater circles.
  - It transferred to Mercury. Code: github.com/silburt/DeepMoon.

## 4. Crater pattern-matching algorithms: PARTLY SUPPORTED

Standard approaches (all [A] unless noted):

- **Pose-prior (tracking) matching.** Project catalogue craters into the image using the predicted pose, then do nearest-neighbour or Hungarian assignment, often in a filter. Used by LunaNet, the DLR CNav tracking mode, and SLIM after the initial fix.
- **Triangle / pattern hashing for lost-in-space.** Borrowed from star-tracker identification.
  - Park et al., "Robust crater triangle matching algorithm for planetary landing navigation," *JGCD* 42(2):402 (2019), doi:10.2514/1.G003400. Uses crater-triangle descriptors.
  - Thrasher, Christian et al., "Lunar Crater Identification using Triangle Reprojection," AAS 23-462 (2023), motivated by the Intuitive Machines Nova-C lander. https://repository.gatech.edu/entities/publication/2c7e4bb6-ad97-4fe1-a103-6faf1a5affa3
- **Projective-invariant descriptors of conic pairs or triples.**
  - Christian, Derksen, Watkins, "Lunar Crater Identification in Digital Images," *J. Astronautical Sciences* (2021), arXiv:2009.01228.
  - They show invariants exist for craters on a plane or quadric, index them, and do lost-in-space lookup. They also note that small craters are poorly modelled as circles.
  - Follow-ups: Kim (*Acta Astronautica* 2024); *Remote Sensing* 14:6027 (2022).
- **DLR CNav (ATON).** Maass, Woicke, Oliveira, Razgus, Krüger, *JGCD* 2020. It has three matching modes, including lost-in-space initialisation, and was flight-tested on helicopters.
- **JPL heritage.** Cheng & Ansar 2005 (crater database matching). The flown LVS used patch correlation, not craters.

Is pair/triangle hashing the norm?
- Triangles (3 craters) or invariant tuples are the norm for lost-in-space from orbit or descent, because the camera's scale and attitude are unknown.
- Pair-wise hashing is unusual in that literature. Inference: it only works here because the panorama gives absolute north-referenced bearings and a known camera height, which removes rotation and most scale freedom.
  - Two absolute bearings to two known points fix position by ray intersection, with no range needed. The size-range check is a verifier, not a requirement.
  - Pair voting over a position grid is essentially a Hough transform or geometric hashing.
- Robust verification after hypothesis generation is universal: RANSAC, voting, or a consistency score over all craters.

## 5. Rover ground-to-orbit absolute localisation: PARTLY SUPPORTED

- [A] Di, Liu, Yue, "Mars rover localization based on feature matching between ground and orbital imagery," *PE&RS* 77(8):781-791 (2011), doi:10.14358/PERS.77.8.781.
  - Features are matched between ground and orbital images. A related ACRS 2009 paper describes rock-distribution pattern matching and a ground-orthophoto-to-HiRISE SIFT match.
  - **Ranges come from stereo.** The ground orthophoto and rock positions are built from Navcam/Pancam stereo, not monocular cues.
- [A] Chang'e-3 / Yutu: Liu Z.Q., Di K.C., Peng M. et al., "High precision landing site mapping and rover localization for Chang'e-3 mission," *Sci. China Phys. Mech. Astron.* 58 (2015), doi:10.1007/s11433-014-5612-0.
  - Methods: cross-site visual localization (stereo bundle adjustment) and DOM matching of stereo-derived ground orthos against a descent-image or orbital DOM. The rover track was verified with an LROC NAC image.
  - [U] I could not read the full text to confirm explicit crater or rock tie points. LROC's own Chang'e-3 identification did use craters as tie points between the lander panorama and NAC.
- [A] Chang'e-4 / Yutu-2: Liu, Di, Li et al., *Sci. China Inf. Sci.* 63 (2020). Same group, same approach (stereo plus DOM matching). [U] details.
- [V] Perseverance, the state of the art: Nash et al. (JPL), "Censible: A Robust and Practical Global Localization Framework for Planetary Surface Missions," ICRA 2024.
  - Pipeline: stereo panorama, orthographic projection, census/SSD template matching against a HiRISE ortho plus DEM.
  - Sub-metre accuracy on 264 panoramas; also run onboard Perseverance.
  - https://www-robotics.jpl.nasa.gov/media/documents/2024_Global_Localization_ICRA.pdf
  - **Directly relevant baseline.** It is dense matching, not a crater method, and it depends on stereo.
- Before Censible, operational MER/MSL/M2020 localisation was largely done by hand, with operators matching panoramas to orbital maps.
- Bottom line: crater or rock matching from ground views exists in research. Ranges in fielded systems come from **stereo (or lidar)**, not monocular size cues.

## 6. Skyline / horizon matching against DEMs: SUPPORTED

- [A] Stein & Medioni, "Map-based localization using the panoramic horizon," *IEEE Trans. Robotics & Automation* 11(6):892-896 (1995), doi:10.1109/70.478436 (ICRA 1992 version).
  - Precomputes DEM horizons at grid points, encodes them as polygonal "super segments" in a hash table, indexes with the observed panorama, then verifies geometrically. It is itself an early geometric-hashing localiser.
  - [U] I did not confirm whether it was framed for planetary use; the test terrain was terrestrial.
- [A] Cozman & Krotkov:
  - "Position estimation from outdoor visual landmarks for teleoperation of lunar rovers," WACV 1996.
  - "Automatic mountain detection and pose estimation for teleoperation of lunar rovers," ICRA 1997.
  - Journal version: Cozman, Krotkov, Guestrin, "Outdoor visual position estimation for planetary rovers," *Autonomous Robots* 9(2):135-150 (2000). Tested on Apollo 17 imagery.
  - Method: mountain-peak and skyline matching to a DEM.
- [A] Mars: "Mars rovers localization by matching local horizon to surface digital elevation models," IEEE MetroAeroSpace 2017.
  - VIPER skyline algorithm, using MER Pancam images and HiRISE DEMs. Authors include E. Ferrentino (Univ. Salerno); [U] full author list.
- [A] ESA ASTRA 2023 (Germa et al., "ALPER") reviews these approaches. Its view: skyline matching alone has not reached sufficient accuracy.
- [V] Terrestrial analogue: Grelsson et al., "HorizonNet for visual terrain navigation," IEEE IPAS 2018.
  - CNN horizon segmentation, then Fourier-domain correlation against DEM-rendered horizons. Error was 2.5 m vs GPS.

## 7. OrienterNet, CCVPE, Shi & Li: SUPPORTED

- [V] Sarlin et al., "OrienterNet: Visual Localization in 2D Public Maps with Neural Matching," CVPR 2023, arXiv:2304.02009.
  - Builds a neural BEV map from the image and matches it exhaustively over position and rotation against a rasterised OpenStreetMap neural map.
  - Supervised only with poses.
- [V] Xia, Booij, Kooij, "Convolutional Cross-View Pose Estimation," *IEEE TPAMI* 46(5):3813-3831 (2024; online Dec 2023), arXiv:2303.05915.
  - Outputs a dense multi-modal location heatmap plus orientation.
  - Note: the TPAMI volume year is 2024, not 2023.
- [V] Shi & Li, "Beyond Cross-view Image Retrieval: Highly Accurate Vehicle Localization Using Satellite Image," CVPR 2022, arXiv:2204.04752.
  - Projects satellite features to the ground view and refines pose with differentiable Levenberg-Marquardt.

## 8. Ground-level crater detection and monocular range-from-size: PARTLY SUPPORTED (thin literature)

- [V] **Closest prior work:** Matthies, Daftry, Tepsuporn, Cheng, Atha, Swan, Ravichandar, Ono, "Lunar Rover Localization Using Craters as Landmarks," IEEE Aerospace Conf. 2022, arXiv:2203.10073.
  - Detects craters of 5-20 m from rover viewpoints in three ways:
    - stereo: disparity residual, with near-rim range jump plus far-wall slope cues;
    - lidar;
    - monocular: YOLOv4 trained on about 1000 hand-labelled Apollo images.
  - The authors state that CNN crater detection "has not yet been applied to rover images" before their work.
  - The monocular path gives image-space detections only; 3D position and diameter come from stereo or lidar.
  - Matching detections to the orbital crater catalogue is left largely as future work.
  - Stereo 3-sigma position error: 1-4.5 m. Projected localisation: about 5-10 m.
- [V] Cauligi et al., "ShadowNav: Crater-Based Localization for Nighttime and Permanently Shadowed Region Lunar Navigation," IEEE Aerospace 2023, arXiv:2301.04630.
  - Stereo plus illuminator. Detects crater leading edges (HED CNN) and scores matches against orbital craters. Targets under 10 m error.
- [V] Atha et al., "ShadowNav: Autonomous Global Localization for Lunar Navigation in Darkness," *IEEE Trans. Field Robotics* 1:213-230 (2024), arXiv:2405.01673.
  - A particle filter associates crater leading edges with an offboard crater map. Field-tested at Cinder Lakes, AZ.
  - **This is the most direct existing ground-to-orbit crater matching system.** Its association uses a particle filter with an odometry prior, not lost-in-space hashing.
- [V] Vander Hook et al. (JPL), "Topographical Landmarks for Ground-Level TRN on Mars," IEEE Aerospace 2022.
  - Bearing-only measurements to DEM-extracted landmarks (hills, boulders, ridges). Worst-case accuracy about 10 m from one measurement set in favourable Jezero areas.
  - Includes informativeness and geometry (DOP) analysis. Relevant to absolute bearings.
- [A] Mask R-CNN detection of craters and rocks in Yutu-1 PCAM ground images (Univ. Luxembourg, orbilu 10993/64118). Detection only, no localisation.
- [A] Yutu-2 small-crater (<3 m) 3D reconstruction from Navcam sequences (*Remote Sensing* 15:4251, 2023). Photogrammetric, not localisation.
- **Monocular range from known size:** I found no planetary navigation paper that uses crater angular width as the primary range measurement.
  - Fielded systems use stereo or lidar. The Matthies and Vander Hook work is bearing-only or stereo.
  - [U] I could not find a dedicated paper. Inference: this part of the project is novel but weakly grounded.

## 9. CenterNet: SUPPORTED

- [V] Zhou, Wang, Krähenbühl, "Objects as Points," arXiv:1904.07850 (2019).
  - Heatmap of object centres, plus regressed size and offset, with no NMS.
- [A] Applied to craters: Zhang et al., "Automatic detection for small-scale lunar impact crater using deep learning," *Advances in Space Research* (2023/24).
  - CenterNet with an hourglass backbone on LRO WAC 100 m/px; code on GitHub.
- [A] Later heatmap crater detectors:
  - Candan & Servadio, arXiv:2606.14776 (2026): centre heatmap plus rim mask, for the NASA Crater Detection Challenge.
  - Bauer et al., arXiv:2601.07795 (2026): cites CenterNet as prior art and uses OWLv2+LoRA.
- So CenterNet-style crater detection is established on **orbital** imagery. I found no use on ground-level views [U].

---

## Missing methods and practical suggestions (inference unless cited)

1. **ShadowNav (Atha et al. 2024) and Matthies et al. 2022** are the closest prior art and should be cited.
   - Their key observation: from a rover, a crater appears mainly as its **far (leading) wall and near-rim range discontinuity**, not as a full ellipse.
   - At 2.5 m camera height, a 10 m crater at 50 m range subtends a very thin ellipse with aspect ratio about h/r ≈ 0.05.
   - So angular *width* is a usable range cue, but the vertical extent is not. Expect heavy occlusion by near-rim and intervening terrain.
2. **Censible (JPL, ICRA 2024)**: dense ortho-projection plus census matching. It is a strong non-crater baseline and could be a fallback or verifier (BEV render vs shaded map).
3. **Exploit absolute bearings.**
   - With north-aligned bearings, position follows from a least-squares intersection of bearing rays to two or more matched craters. Range-from-size is then only a weak prior or verifier.
   - Weight range residuals by relative error (range ∝ D/θ, so σ_r/r ≈ σ_D/D + σ_θ/θ), not absolute error.
   - Consider adding Vander Hook-style DOP analysis to flag poor bearing geometry, e.g. near-collinear craters.
4. **Use triples or Hough voting with full-consensus verification.**
   - Pair hypotheses are cheap but ambiguous on dense, self-similar crater fields.
   - Standard practice: vote on a position grid (geometric hashing), then score each peak by how many *other* catalogue craters reproject consistently (bearing and size), RANSAC-style.
   - Triangle hashing (Park 2019; Thrasher/Christian 2023) is the established lost-in-space option.
5. **Catalogue limits.**
   - At 5 m/px, craters under about 15-20 m (3-4 px) are unreliable in the map catalogue.
   - Christian et al. note that small craters are poorly modelled as circles. Match only diameter bins that both views can resolve.
6. **Particle filter / multi-hypothesis output** (ShadowNav, CCVPE-style heatmaps) instead of a single best pose. This gives calibrated ambiguity and lets the pipeline reject uncertain results.
7. **Illumination.** Ground-view crater appearance depends strongly on sun azimuth relative to view direction; Matthies et al. found monocular detection weakest with the sun directly behind the camera and at high sun zenith. Render synthetic training data across sun angles that match the map.

---

## Verdict on the claims

- **Wrong or overstated:**
  - Claim 1: if the claim implies LVS matched craters or landmark features. It matched image-patch templates by correlation.
  - Claim 4: "pair hashing is the norm". Triangles and projective invariants are the norm for lost-in-space crater ID; pair-wise matching is a project-specific simplification enabled by absolute bearings.
  - Claim 5: if it implies rover-to-orbit registration uses monocular crater ranges. Fielded work uses stereo-derived orthos and DOM or dense matching, not crater constellations.
- **Needs nuance:**
  - Claim 2: SLIM's "~10 m" (probably 3-4 m) is navigation accuracy at about 50 m altitude. Touchdown was about 55 m from target after the engine anomaly.
  - Claim 3: LunaNet matches locally with a pose prior, not lost-in-space.
  - Claim 7: CCVPE is TPAMI 2024 (vol. 46), online Dec 2023.
  - Claim 8: ground-level crater detection exists (Matthies 2022, ShadowNav 2023/2024), but only with stereo or lidar ranging. Monocular range-from-crater-size appears unexplored [U].
- **Supported:** claims 3 (DeepMoon), 6, 7, 9 (CenterNet has been used for orbital craters).
