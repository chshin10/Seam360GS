# Seam360GS

**Seamless 360° Gaussian Splatting from Real-World Omnidirectional Images**<br>
Changha Shin, Woong Oh Cho, Seon Joo Kim · Yonsei University · ICCV 2025

[Paper and supplement](https://arxiv.org/pdf/2508.20080) · [Results](#rendered-results) · [Method](#how-it-works) · [Installation](#build) · [Datasets](#dataset-downloads) · [Evaluation](#evaluate-a-checkpoint)

Official implementation of **Seam360GS** (ICCV 2025).

> **2.6× training speedup** across four scenes on an RTX 3090 Ti. Total training time fell from 277.3 to 106.4 minutes, with PSNR differences within 0.08 dB on every scene. [See the benchmark](#training-speed).

Seam360GS learns a 3D scene from posed 360° photographs and renders panoramas from new viewpoints. A dual-lens camera stitches two fisheye images into a single panorama. Where the lenses disagree, letters can split and straight edges can bend. Seam360GS models the two lenses during training so these stitching errors are less likely to appear in new views.

[![A stitched camera panorama above a Seam360GS novel view, with close-ups of a sign and a desk edge](assets/teaser.png)](assets/teaser.png)

*Figure 1 from [our paper](https://arxiv.org/pdf/2508.20080#page=1). Compare the lettering in red and the desk edge in green. The top row shows a camera capture and the bottom row shows a novel view rendered by Seam360GS.*

## Which version should I use?

Both versions of Seam360GS use the same reconstruction method, training objectives, and evaluation protocol.

- **`main` / `fast`** — Use `main` for everyday training and rendering. The `fast` branch preserves the accelerated release.
- **`iccv2025`** — Use the original implementation to reproduce the ICCV 2025 experiments.

| Feature | Original (`iccv2025`) | Accelerated (`main`, `fast`) |
| --- | --- | --- |
| Camera rotation | Builds a rotation matrix per point | Applies rotations directly to each point |
| GPU memory management | Default PyTorch allocator settings | Reuses similarly sized buffers and releases unused cache |
| Default training steps | 32,000 | 32,000 |
| Training objectives | Original losses and masks | Same losses and masks |
| Rendering quality | Reference | Comparable |
| Training speed | 1× | **~2.6×** |
| Compatible with checkpoints from either version | ✓ | ✓ |

We measured the speedup across four scenes on a single RTX 3090 Ti. Small differences in floating-point arithmetic can affect the final model. See [Training speed](#training-speed) for per-scene results.

## Rendered results

These examples come from the original release. Each shows the highest-PSNR held-out view for its scene at 32,000 steps. Scores are computed on floating-point renders before PNG export. Click any panorama for the full-resolution render.

| Ricoh360 · Outdoor | 360Roam · Indoor |
| --- | --- |
| [![Brick sculpture beside a tree](assets/bricks.png)](assets/bricks.png) | [![Cafe seating and ceiling lights](assets/cafe.png)](assets/cafe.png) |
| **bricks** · view `74` · 28.37 dB | **cafe** · view `1_0021` · 30.12 dB |
| [![Footbridge and city skyline](assets/bridge.png)](assets/bridge.png) | [![Bar counter, shelves and stools](assets/bar.png)](assets/bar.png) |
| **bridge** · view `119` · 25.81 dB | **bar** · view `1_0017` · 27.32 dB |

[See validation results](#local-validation) or [render a checkpoint](#train-and-render).

## How it works

[![Two lens centers and angular correction grids feed separate front and back renders, which merge into a panorama](assets/pipeline.png)](assets/pipeline.png)

*Figure 2 from [our paper](https://arxiv.org/pdf/2508.20080#page=5). The two lenses observe the same 3D scene from slightly different positions.*

1. **Locate the lenses.** Learn the offset between the front and back lens centers together with the 3D Gaussians.
2. **Correct viewing directions.** A separate grid for each lens learns how much to rotate the viewing direction at each location in the panorama.
3. **Render both hemispheres.** Project the Gaussians for each lens, then combine the two renders into one equirectangular panorama.

This release supports training and evaluation on Ricoh360 and 360Roam.

## Build

Tested with Linux under WSL 2, Python 3.10, PyTorch 2.6.0+cu124, CUDA Toolkit 12.4 and an RTX 3090 Ti. Install a compatible NVIDIA driver and [CUDA Toolkit](https://developer.nvidia.com/cuda-12-4-1-download-archive). Set `CUDA_HOME` to the toolkit directory if `nvcc` is outside PATH. Run the commands from the repository root with a C++ compiler available. The extraction examples require `unzip`. If you already have the source, skip the clone step and open the repository root.

```bash
git clone https://github.com/chshin10/Seam360GS.git
cd Seam360GS
# Optional: git switch iccv2025
conda env create -f environment.yml
conda activate seam360gs
bash scripts/install.sh
```

Alternatively, create a clean Python 3.10 virtual environment with `python3.10 -m venv .venv`, run `source .venv/bin/activate`, then run `bash scripts/install.sh`.

The installer builds the bundled CUDA sources, including the Python package `seam360_rasterization`. Rerun `bash scripts/install.sh` after upgrading from an earlier checkout. Existing Seam360GS inference checkpoints use the same tensor layout. Set `MAX_JOBS=1` before running the installer to limit build memory.

## Dataset downloads

| Dataset | Access | Source |
| --- | --- | --- |
| Ricoh360 | [Google Drive](https://drive.google.com/drive/folders/1kqLAATjSSDwfLHI5O7RTfM9NOUi7PvcK) · Choose Ricoh360 in the shared collection. | [EgoNeRF](https://github.com/changwoonchoi/EgoNeRF) |
| 360Roam | [HKUST dataset share](https://hkust-vgd.nas.ust.hk:5001/sharing/LSeTZWca6) · If access is restricted, contact the authors through the project page. | [360Roam](https://huajianup.github.io/research/360Roam/) |

The links point to the authors' resources. Check the dataset terms before use. Archive contents and access permissions may change.

## 360Roam from HKUST

The HKUST download can contain one ZIP per scene. Each archive already includes its scene folder. For example, run the following from the repository root after downloading `bar.zip` and `cafe.zip`.

```bash
mkdir -p data/360Roam_dataset
unzip /path/to/bar.zip -d data/360Roam_dataset
unzip /path/to/cafe.zip -d data/360Roam_dataset
```

Pass the extracted scene directory to training.

```text
360Roam_dataset/
  bar/
    images/
    pose_c2w.json
    scene.ply
```

The loader reads the train and test lists and camera-to-world matrices from the JSON file. It resizes panoramas to 1520 x 760 using OpenCV area interpolation. No COLMAP conversion or separate split files are required. A scene-named point cloud such as `library.ply` is also supported. Use `center` for the paper evaluation. Some downloads also include `center1`, which is outside the paper split.

```bash
python train.py --dataset 360roam -s data/360Roam_dataset/bar -m output/bar
```

## Ricoh360 from [EgoNeRF](https://github.com/changwoonchoi/EgoNeRF)

Extract `Ricoh360.zip` into `data/`. The archive already includes COLMAP text files and the split lists. The loader uses only poses whose images are present and initializes the point cloud from the text file when no PLY exists. No conversion is required.

```bash
unzip Ricoh360.zip -d data
python train.py --dataset ricoh360 -s data/Ricoh360/bricks -m output/bricks --iterations 1000
python metrics.py -s data/Ricoh360/bricks --checkpoint output/bricks/model_1000.pt -m output/bricks/eval1000
```

The archive contains 12 scenes with 50 training views and 50 test views each. The paper covers 11 of them, excluding `gallery_park`. To train and evaluate those scenes sequentially, run the following from the repository root. The optional third argument sets the iteration count and defaults to 32000.

```bash
bash scripts/run_ricoh360.sh data/Ricoh360 output/ricoh360
```

### Prepared scene layout

```text
bridge/
  imgs/                     # Numeric filenames matching COLMAP, e.g. 0001.png
  train.txt                 # One image stem per line, e.g. 0001
  test.txt
  output_dir/colmap/
    cameras.txt
    images.txt
    points3D.txt
```

The loader prefers `images/` over `imgs/`, paired binary COLMAP camera files over text files, and `points3D.ply` over binary or text points. Preserve leading zeros in both split files. Every available camera with a matching image must appear in exactly one split. Missing, overlapping or duplicate view IDs stop training. Check the original split files and image names before retrying.

Keep the original Ricoh360 scene names so the loader applies the correct scene scale.

## Regression tests

Run `python -m unittest discover -s tests -v` from the repository root. These checks use CPU tensors and require no dataset or compiled CUDA extensions.

## Train and render

```bash
python train.py --dataset ricoh360 -s data/Ricoh360/bridge -m output/bridge
python train.py --dataset 360roam -s data/360Roam_dataset/canteen -m output/canteen
python render.py -s data/Ricoh360/bridge --checkpoint output/bridge/model_32000.pt -m renders/bridge
```

Use `--ideal` to render a single-center panorama without lens corrections. The default render matches the camera model used for evaluation.

```bash
python render.py -s data/Ricoh360/bridge --checkpoint output/bridge/model_32000.pt -m renders/bridge_ideal --ideal
```

The default run uses 32,000 iterations. Add `--save-at 7000 15000` to write intermediate inference checkpoints during the same run. For a short installation check, pass `--iterations 305` and use `model_305.pt`. The checkpoint stores inference parameters and the view split. It omits Adam state. Use a new output directory for each run.

For all ten 360Roam paper scenes, use the following command. Both batch scripts check existing checkpoints and scores before reuse. Use a new output directory when changing data or settings. View IDs alone cannot detect changes to image contents. If evaluation was interrupted, move the incomplete `eval32000` directory aside before retrying. Keep the checkpoint to skip retraining. Save checkpoints and scores on a filesystem that supports hard links. The writer links a completed temporary file to its final name in the same directory, then removes the temporary name. This prevents accidental overwrites.

```bash
bash scripts/run_360roam.sh data/360Roam_dataset output/360roam
```

## Evaluate a checkpoint

```bash
python metrics.py -s data/360Roam_dataset/bar --checkpoint output/bar/model_32000.pt -m output/bar/evaluation
```

The first evaluation downloads pretrained AlexNet weights through torchvision. Use a fresh evaluation folder. The script writes per-view scores to `per_view.json` and the scene mean to `results.json`. It evaluates floating-point renders before PNG conversion.

The evaluator uses the full panorama for Ricoh360 and the top 712 rows for 360Roam. It clamps RGB to [0, 1] and averages channel PSNRs within each view. It uses [fused SSIM](https://github.com/rahul-goel/fused-ssim) and [LPIPS](https://github.com/richzhang/PerceptualSimilarity) with the AlexNet backbone. LPIPS receives the clamped inputs with its default normalization settings. Each test view has equal weight.

Render FPS uses CUDA events after one warm-up and excludes target loading and scoring. Training time covers the optimization loop. Peak memory measures PyTorch CUDA allocations during that loop. Older checkpoints report null for missing training statistics.

Batch runs write `summary_32000.json` in the chosen output directory at the default iteration count. To recompute these summaries or combine individual evaluations, use the command matching your directory layout. Results are grouped by dataset and iteration. Check the listed scenes before comparing with a paper average.

```bash
# Batch outputs
python scripts/summarize_results.py output/ricoh360/*/eval32000/results.json
python scripts/summarize_results.py output/360roam/*/eval32000/results.json

# Individual evaluations saved under output/<scene>/evaluation
python scripts/summarize_results.py output/*/evaluation/results.json
```

## Training speed

We trained each scene once per version for 32,000 steps on the same NVIDIA RTX 3090 Ti, using identical input data and splits. Times cover the training loop and exclude evaluation. Speedup is the original time divided by the accelerated time. The last column shows accelerated minus original PSNR.

| Dataset | Scene | `iccv2025` (min) | `fast` (min) | Speedup | Δ PSNR (dB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Ricoh360 | center | 55.8 | 28.7 | 1.95× | +0.015 |
| Ricoh360 | bricks | 101.7 | 32.5 | 3.13× | −0.080 |
| 360Roam | canteen | 43.9 | 18.3 | 2.40× | +0.052 |
| 360Roam | bar | 75.8 | 26.9 | 2.82× | −0.025 |
| **Total** | **4 scenes** | **277.3** | **106.4** | **2.61×** | — |

Totals use unrounded times. These paired runs are separate from the 21-scene validation below.

## Local validation

We trained one model per scene for 32,000 steps on an RTX 3090 Ti using direct point rotations. The table reports the unweighted mean of the scene scores. Training time is the mean per scene. These are local runs, and the paper reports its own measurements in [Tables 6 and 7](https://arxiv.org/pdf/2508.20080#page=12).

| Dataset | Scenes | Test views | PSNR (dB) ↑ | SSIM ↑ | LPIPS (AlexNet) ↓ | Training time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ricoh360 | 11 | 550 | 26.885 | 0.8521 | 0.1070 | 30.2 min |
| 360Roam | 10 | 353 | 26.186 | 0.8302 | 0.1432 | 21.7 min |

The CUDA memory settings were introduced during validation. They were active for Ricoh360 `bricks` and all ten 360Roam scenes. The Ricoh360 `center` timing includes a pause for memory diagnostics.

Training respects an existing PyTorch allocator configuration. By default, it groups similar allocation sizes and checks reserved memory every 100 steps. Above 8 GiB it releases unused cached blocks. Active tensors can still exceed this threshold.

## Citation

```bibtex
@inproceedings{shin2025seam360gs,
  title = {{Seam360GS}: Seamless 360° Gaussian Splatting from Real-World Omnidirectional Images},
  author = {Shin, Changha and Cho, Woong Oh and Kim, Seon Joo},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision},
  year = {2025}
}
```

## Acknowledgements

We are especially grateful to the authors of [OmniGS](https://github.com/liquorleaf/OmniGS) for sharing their code. We relied extensively on their implementation when developing the panoramic Gaussian rasterizer for Seam360GS.

We thank the authors of [Original 3DGS](https://github.com/graphdeco-inria/gaussian-splatting) and [OP43DGS](https://github.com/LetianHuang/op43dgs) for sharing the implementations that Seam360GS builds on. We also thank the [EgoNeRF](https://github.com/changwoonchoi/EgoNeRF) team for sharing Ricoh360 and the [360Roam](https://huajianup.github.io/research/360Roam/) team for releasing their dataset.

We also use [simple-knn](https://gitlab.inria.fr/bkerbl/simple-knn) for Gaussian initialization, [GLM](https://github.com/g-truc/glm) for vector and matrix operations, [fused SSIM](https://github.com/rahul-goel/fused-ssim) for training and evaluation, and [LPIPS](https://github.com/richzhang/PerceptualSimilarity) for perceptual evaluation.

## License

This code is provided for research. Review the [Gaussian Splatting license](LICENSE.md) and the [OmniGS notices and license texts](submodules/seam360-rasterization/NOTICE_OMNIGS.md) before use or redistribution.

The bundled [simple-knn sources](submodules/simple-knn/simple_knn.cu) retain the Inria copyright notice and refer to LICENSE.md. The original source folder did not include a separate license file.

The repository retains the [rasterizer license](submodules/seam360-rasterization/LICENSE.md), [GLM notices](submodules/seam360-rasterization/third_party/glm/copying.txt) and [fused SSIM license](submodules/fused-ssim/LICENSE).

