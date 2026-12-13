# MessyKitchens: Contact-rich Object-level 3D Scene Reconstruction

[![CI](https://github.com/MessyKitchens/MessyKitchens/actions/workflows/ci.yml/badge.svg)](https://github.com/MessyKitchens/MessyKitchens/actions/workflows/ci.yml)
[![Code license: Apache-2.0](https://img.shields.io/badge/code%20license-Apache--2.0-blue.svg)](LICENSE)
[![Dataset license: CC BY-NC 4.0](https://img.shields.io/badge/dataset-CC%20BY--NC%204.0-lightgrey.svg)](https://huggingface.co/datasets/MessyKitchens/MessyKitchens)
[![arXiv](https://img.shields.io/badge/arXiv-2603.16868-b31b1b.svg)](https://arxiv.org/abs/2603.16868)

**Junaid Ahmed Ansari\*, Ran Ding\*, Fabio Pizzati, Ivan Laptev**<br>
Mohamed bin Zayed University of Artificial Intelligence (MBZUAI) · \* Equal contribution<br>
European Conference on Computer Vision (ECCV) 2026

[Paper](https://arxiv.org/abs/2603.16868) · [Project page and videos](https://messykitchens.github.io/) · [MessyKitchens-Real dataset](https://huggingface.co/datasets/MessyKitchens/MessyKitchens)

This repository contains the official **Multi-Object Decoder (MOD)**: SAM 3D
Objects feature preparation, optional training-target registration, training,
inference, mesh export, and aligned-geometry metrics. Run every command from the
repository root unless a command explicitly changes directory.

## Contents

- [Overview](#overview)
- [Release status](#release-status)
- [Repository layout](#repository-layout)
- [Quick start on CPU](#quick-start-on-cpu)
- [1. Install the GPU environment](#1-install-the-gpu-environment)
- [2. Prepare features from RGB and masks](#2-prepare-features-from-rgb-and-masks)
- [3. Train and resume MOD](#3-train-and-resume-mod)
- [4. Infer poses and export meshes](#4-infer-poses-and-export-meshes)
- [5. Compute geometry metrics](#5-compute-geometry-metrics)
- [6. Use the public benchmark or your own dataset](#6-use-the-public-benchmark-or-your-own-dataset)
- [7. Development and release checks](#7-development-and-release-checks)
- [Documentation](#documentation)
- [Verification and reproducibility limits](#verification-and-reproducibility-limits)
- [License and attribution](#license-and-attribution)
- [Citation](#citation)

## Overview

MOD refines the placement of every object in a scene jointly, on top of
[SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) (SAM3D):

1. **Per-object SAM3D pass.** An RGB image and an integer instance mask are
   processed object by object by SAM3D, which yields canonical geometry, a base
   pose, pose tokens, and shape tokens for each object.
2. **Joint scene reasoning.** MOD processes all objects of one scene together.
   Its attention blocks combine within-object pose reasoning, cross-object pose
   reasoning, pose-to-shape conditioning, and an MLP.
3. **Residual pose decoding.** The decoder predicts residual object transforms.
   Canonical geometry stays fixed while object placement is refined for scene
   consistency.
4. **Export.** Inference writes object-keyed poses, one posed mesh per object,
   and a composed scene mesh.

Two backends share the same MOD network. The `sam3d` backend decodes residuals
through the external SAM3D pose decoder; it is the paper setting and needs a
GPU and the SAM3D environment. The `direct` backend refines cached tokens with
a portable pose head; it runs on CPU and drives the tests and the CPU demo.

## Release status

_Last updated: December 13, 2026._ We plan to open-source all of MessyKitchens,
including the synthetic dataset. An item is ticked only when its code or data,
configuration, license, and public download location are all available.
[docs/OPEN_SOURCE_PROGRESS.md](docs/OPEN_SOURCE_PROGRESS.md) details every item.

**Released**

- [x] MessyKitchens-Real benchmark: RGB views, object models, scene meshes,
  and object poses ([Hugging Face](https://huggingface.co/datasets/MessyKitchens/MessyKitchens)).
- [x] MOD network, SAM3D preparation, training-GT registration, training,
  inference, mesh export, and aligned-geometry metrics.
- [x] Preparation, training, and inference demos with two small workflow
  checkpoints, which are **not** the paper model ([details](#bundled-checkpoints)).
- [x] Step-by-step instructions for [preparation with training GT](#prepare-with-training-gt).

**To do: data**

- [ ] Release the full MessyKitchens-Synthetic dataset (GSO easy, medium, and
  hard scenes): RGB views, instance masks, GT scene meshes with one node per
  object, object maps, and MOD training targets.
- [ ] Release instance masks and MOD-ready manifests for MessyKitchens-Real.
- [ ] Document the MessyKitchens-Real world frame (origin and up axis), length
  unit, and per-image camera intrinsics and extrinsics
  ([#2](https://github.com/MessyKitchens/MessyKitchens/issues/2)).
- [ ] Release the paper's training and evaluation split manifests.

**To do: models and training**

- [ ] Release the paper MOD checkpoint on Hugging Face with a model card,
  license, and SHA256 ([#1](https://github.com/MessyKitchens/MessyKitchens/issues/1)).
- [ ] Verify that the released training path (split, configuration, objective,
  and schedule) reproduces the paper checkpoint.

**To do: evaluation**

- [ ] Make the paper evaluator (Sim(3) alignment, IoU, Chamfer distance,
  F-score) runnable from a clean clone.
- [ ] Release the physical metrics: contact, penetration, and stability.

**To do: data pipelines**

- [ ] Release the Blender pipeline that generates MessyKitchens-Synthetic.
- [ ] Release the real-data capture protocol and the object-to-scene
  registration code.

## Repository layout

```text
assets/demo/               Bundled demo inputs, small demo weights, licenses, and MANIFEST.json
configs/                   Demo, portable, and paper training/inference configurations
docs/                      Data, workflow, SAM3D, metrics, reproducibility, and release notes
scripts/                   prepare/train/infer/demo entry points; maintainer tools in scripts/dev/
src/multi_object_decoder/  The MOD package: models, data loading, objectives, backends, CLI
tests/                     CPU test suite (no GPU, SAM3D weights, or downloads required)
```

The default demo input is the four-object synthetic GSO render
`train_0000_az_055_el_073_fr_0000`. `real/` holds an original pipeline sample,
not a photograph from the MessyKitchens-Real benchmark; `portable/` holds small
generated tensors for the CPU check.

```text
assets/demo/
├── real/
│   ├── raw/
│   │   ├── image.png                # Original 512 × 512 RGB bytes
│   │   ├── instance_mask.png        # Original integer labels, lossless NPY → PNG
│   │   └── input.json               # Relative RGB/mask paths for fresh preparation
│   ├── prepared/
│   │   ├── prepared_data.json       # Historical cache and its matching targets
│   │   ├── scene_obj_*.npz          # Four numeric, pickle-free object shards
│   │   ├── local_meshes/            # Original canonical meshes
│   │   ├── base_poses.json
│   │   └── target_poses.json
│   ├── model.pt                    # Compact SAM3D-backed MOD; two training steps
│   └── PROVENANCE.json
├── portable/                       # Generated CPU fixture and direct-backend weights
└── MANIFEST.json                    # File sizes, SHA256 checksums, and licenses
outputs/demo/                       # Generated locally; not source data
```

Preparation consumes **raw RGB and masks** and writes a fresh cache under
`outputs/`. The bundled historical cache makes training and inference runnable
independently. Its targets match its own canonical meshes: do not attach those
targets to a newly extracted cache. To train from fresh preparation, supply the
matching GT scene and regenerate targets as described in
[Prepare with training GT](#prepare-with-training-gt). The raw bundle does not
include that GT scene or its object map.

## Quick start on CPU

The CPU fixture checks the whole interface with generated tensors and the
`direct` pose head. It needs no GPU, no SAM3D weights, and no downloads beyond
PyPI. Its preparation stage validates and copies a precomputed fixture; it does
not run RGB-to-SAM3D processing.

```bash
git clone https://github.com/MessyKitchens/MessyKitchens.git
cd MessyKitchens
MOD_TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu bash scripts/install.sh
export MOD_PYTHON="$(pwd)/.venv/bin/python"

# Each stage has independent bundled inputs and can run in any order.
bash scripts/demo.sh infer --cpu-smoke --output-dir outputs/demo/cpu-inference
bash scripts/demo.sh train --cpu-smoke --output-dir outputs/demo/cpu-training
bash scripts/demo.sh prepare --cpu-smoke --output-dir outputs/demo/cpu-prepared
# Choose fresh output directories when repeating training.
```

`scripts/install.sh` creates `.venv/` with the `train` and `iou` extras. Append
`--dry-run` to any demo command to print the resolved command without loading
models; every script supports `--help`. The installed `mod-prepare`,
`mod-train`, `mod-infer`, and `mod-metrics` console commands expose the same
interfaces as the shell wrappers.

## 1. Install the GPU environment

Real image preparation and the SAM3D-backed model require Linux, an NVIDIA
GPU, the SAM3D environment, and separately downloaded SAM3D base weights.
Upstream recommends at least 32 GB VRAM. The recorded demo runtime used an
A100 40 GB, Python 3.11, PyTorch 2.5.1, and CUDA 12.1. For the generated CPU
fixture only, use the [quick start](#quick-start-on-cpu) instead.

```bash
git clone https://github.com/MessyKitchens/MessyKitchens.git
cd MessyKitchens

git clone https://github.com/facebookresearch/sam-3d-objects.git external/sam-3d-objects
git -C external/sam-3d-objects checkout afdf6a31522d038c44c68a0bb57aa68827380797
mamba env create -f external/sam-3d-objects/environments/default.yml
mamba activate sam3d-objects
# Replace mamba with conda if that is your environment manager.

export PIP_EXTRA_INDEX_URL="https://pypi.ngc.nvidia.com https://download.pytorch.org/whl/cu121"
python -m pip install -e 'external/sam-3d-objects[dev]'
python -m pip install -e 'external/sam-3d-objects[p3d]'
export PIP_FIND_LINKS="https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html"
python -m pip install -e 'external/sam-3d-objects[inference]'
python external/sam-3d-objects/patching/hydra
python -m pip install -e '.[train,iou]'
```

Obtain access to the `facebook/sam-3d-objects` gated model repository on
Hugging Face and accept its SAM License before downloading. The small bundled
MOD checkpoint does not replace these base weights.

```bash
python -m pip install 'huggingface-hub[cli]<1.0'
hf auth login
hf download facebook/sam-3d-objects \
  --repo-type model \
  --local-dir external/sam-3d-objects/checkpoints/hf-download \
  --max-workers 1

export SAM3D_ROOT="$(pwd)/external/sam-3d-objects"
export SAM3D_PIPELINE_CONFIG="${SAM3D_ROOT}/checkpoints/hf-download/checkpoints/pipeline.yaml"
export MOD_PYTHON="$(command -v python)"
export SAM3D_PYTHON="${MOD_PYTHON}"
# For an existing installation, replace these values with its checkout,
# pipeline.yaml, and environment interpreter. Keep model files beside that config.
python scripts/setup_sam3d.py --sam3d-root "${SAM3D_ROOT}"
```

The last command verifies the pinned upstream commit and six integration
files. It does not download weights or run the GPU. MOD captures the original
SAM3D solver tensors and applies a runtime compatibility fix that preserves
pose-decoder gradients; it does not edit the external SAM3D source files. See
[docs/SAM3D.md](docs/SAM3D.md) for the details of that integration.

## 2. Prepare features from RGB and masks

`scripts/prepare.sh` runs SAM3D once per object and writes the MOD cache. Pass
the SAM3D checkout and its `pipeline.yaml` explicitly:

```bash
# Optional: pick the GPU first, if allocated to you, e.g. export CUDA_VISIBLE_DEVICES=1.
# For other data, replace --data-json with your raw manifest.
bash scripts/prepare.sh \
  --data-json assets/demo/real/raw/input.json \
  --output-dir outputs/demo/prepared \
  --seed 42 \
  --sam3d-root "${SAM3D_ROOT}" \
  --sam3d-config "${SAM3D_PIPELINE_CONFIG}"
```

If you have `assets/demo/real/raw_hard_8/input.json`, substitute it for the
bundled input above. This directory and `assets/demo/real/concave_hard_train_6/`
are examples of local data and are not included in this repository.

Without the two `--sam3d-*` flags, the script uses `SAM3D_ROOT` and
`SAM3D_PIPELINE_CONFIG`. With no root at all it only looks at
`external/sam-3d-objects` and `../sam-3d-objects`; with no config it only looks
for `pipeline.yaml` under the root's `checkpoints/hf-download/checkpoints/`,
`checkpoints/hf/checkpoints/`, or `checkpoints/hf/`. Any other layout needs the
flags, for example
`--sam3d-root ../sam3d-objects --sam3d-config ../sam3d-objects/checkpoints/hf/pipeline.yaml`.
SAM3D runs with `SAM3D_PYTHON`, or with the active conda environment's Python.

This runs SAM3D separately for each foreground object. Successful scenes write
`tokens/obj_*.npz`, image conditioning, `local_meshes/`, decoded baseline poses,
and an object-label map. `outputs/demo/prepared/prepared_data.json` is the
next-stage manifest; `prepare_manifest.json` records each scene's status.
This default command generates inference inputs, without supervised targets.

Use `--continue-on-error` to collect failures across a batch. To replace an
incomplete generated scene, use the same explicit output directory with
`--overwrite`. To reuse a previously generated cache, add
`--allow-legacy-pickle` without `--overwrite`. That flag is required only for
trusted historical/local SAM3D object-array caches; the bundled numeric shards
do not need it.

The equivalent convenience entrypoint is:

```bash
bash scripts/demo.sh prepare \
  --data-json assets/demo/real/raw/input.json \
  --output-dir outputs/demo/prepared-convenience \
  --seed 42
# Append --dry-run to inspect the selected command without loading models.
```

For another dataset, keep its files under `data/` (ignored by Git) rather than
`assets/demo/`, and create a JSON list like this. File paths are relative to
**the manifest's directory**, and each `id` must identify a unique view:

```json
[
  {
    "id": "scene_001_view_00",
    "scene_id": "scene_001",
    "image_path": "images/view_00.png",
    "instance_mask_path": "masks/view_00.png"
  }
]
```

Mask value `0` is background; foreground label `k` maps to object ID `k-1`.
For example, labels `1` and `4` map to `obj_000` and `obj_003`; missing labels
do not renumber the remaining objects. Use integer-label PNG/NPY masks, not
colored previews. `target_poses_path` is optional for inference but required
for supervised training unless targets are embedded in the numeric fixture.
Targets use object-keyed translation `[x,y,z]`, quaternion `[w,x,y,z]`, and
scale `[sx,sy,sz]` in the matching decoded SAM3D frame. The public benchmark's
world-matrix `poses.json` is not accepted as a direct substitute. The complete
manifest schema is documented in [docs/DATA.md](docs/DATA.md).

### Prepare with training GT

Supervised training needs targets registered to the meshes that **your** SAM3D
run produced. `--generate-training-gt` computes them during preparation with
GAPs `mshalign`. For every view you need the matching GT scene as a GLB with one
mesh-bearing node per object, plus an explicit map from mask objects to those
nodes; a merged mesh or the RGB and masks alone cannot supply it. The demo's
GT scene is not bundled, so the steps below use your own data.

**Step 1. Get GAPs `mshalign`.** Build it on Ubuntu if it is not already
available:

```bash
sudo apt-get install build-essential git mesa-common-dev libglu1-mesa-dev \
  libosmesa6-dev libxi-dev libgl1-mesa-dev libglew-dev libjpeg-dev libpng-dev
git clone https://github.com/tomfunkhouser/gaps.git external/gaps
git -C external/gaps checkout f78eb23e4b44378af1472c17a65d74b2c4e63c66
make -C external/gaps/pkgs -j8
make -C external/gaps/apps/mshalign -j8
export GAPS_MSHALIGN="$(pwd)/external/gaps/bin/x86_64/mshalign"
test -x "${GAPS_MSHALIGN}"
# With an existing build, set GAPS_MSHALIGN to that executable instead.
```

The commands follow the [pinned GAPs build files](https://github.com/tomfunkhouser/gaps/tree/f78eb23e4b44378af1472c17a65d74b2c4e63c66).
This identifies inspected source, not the paper's historical binary.

**Step 2. Inspect the GT scene before writing the map.** List its
mesh-bearing nodes:

```bash
# Replace the path with your GT scene.
python - data/my_scenes/gt/scene_001.glb <<'PY'
import sys
import trimesh
scene = trimesh.load(sys.argv[1], force="scene", process=False)
for node in scene.graph.nodes_geometry:
    transform, geometry = scene.graph[node]
    mesh = scene.geometry[geometry].copy()
    mesh.apply_transform(transform)
    print(f"{node!r}: faces={len(mesh.faces)} "
          f"center={mesh.bounds.mean(0).round(3)} size={mesh.extents.round(3)}")
PY
```

Then open the GLB in a mesh viewer, for example Blender, and decide which node
each mask label shows. Mask label `k` is object ID `k-1`. Never assume that node
order follows label order: preparation does not guess the correspondence.

**Step 3. Add the GT fields to each record of the raw manifest.**

```json
[
  {
    "id": "scene_001_view_00",
    "scene_id": "scene_001",
    "image_path": "images/view_00.png",
    "instance_mask_path": "masks/view_00.png",
    "mesh_path": "gt/scene_001.glb",
    "gt_object_map": {"0": "cup_node", "1": "plate_node", "2": "pan_node"}
  }
]
```

- `mesh_path` is the GT scene GLB, relative to the manifest like the other paths.
- `gt_object_map` maps every object ID present in the mask, written as a
  string, to one node name from step 2. Every object needs an entry, and no
  node may appear twice. The names above are placeholders.
- `prepare.sh` reads the map only from inside each record. You can keep a
  separate `gt_map.json` while you check the mapping, but paste its content
  into the record.
- Each view is its own record. Views of one scene share `mesh_path`; give each
  record the map that matches its own mask labels.

**Step 4. Run preparation with GT.**

```bash
# Use GAPS_MSHALIGN from step 1 or pass --gaps-binary.
bash scripts/prepare.sh \
  --data-json data/my_scenes/input.json \
  --output-dir outputs/prepared-with-gt \
  --seed 42 \
  --sam3d-root "${SAM3D_ROOT}" \
  --sam3d-config "${SAM3D_PIPELINE_CONFIG}" \
  --generate-training-gt
```

This runs SAM3D as above, then registers the GT scene and each GT object to the
prepared meshes; `--gt-timeout` sets the limit per alignment call (default
120 s). Each prepared view gets a `target_poses.json` in the SAM3D prediction
frame, and `outputs/prepared-with-gt/prepared_data.json` points
`target_poses_path` at it, ready for [training](#3-train-and-resume-mod).
Missing nodes, failed or nonconverged alignments, and invalid transforms fail
the scene. Check `prepare_manifest.json`, read the registration diagnostics in
each target file, and look at the registered meshes before training on them
([section 5](#5-compute-geometry-metrics) shows how to export target poses as
meshes).

To add GT to a cache you prepared earlier, rerun the same command with the same
`--output-dir` plus `--allow-legacy-pickle`, without `--overwrite`; SAM3D
features are reused rather than extracted again.

For a local six-object example, substitute
`--data-json assets/demo/real/concave_hard_train_6/input.json` and
`--output-dir outputs/demo/prepared_concave_hard_train_6` in step 4.
Include all six object IDs if all six labels are visible.

#### Alternative for one record with a separate map

If your raw manifest has **exactly one record**, you can skip editing it in
step 3. After inspecting the GLB, save the mapping alone in
`data/my_scenes/gt_map.json`. Replace these example node names and IDs with
the ones you verified for your scene.

```json
{"0": "cup_node", "1": "plate_node", "2": "pan_node"}
```

Run this **instead of step 4**. The demo wrapper writes a derived manifest in
the output directory and leaves the input unchanged. Pass `--seed 42` explicitly
because the wrapper defaults to 17.

```bash
bash scripts/demo.sh prepare \
  --data-json data/my_scenes/input.json \
  --gt-mesh data/my_scenes/gt/scene_001.glb \
  --gt-object-map data/my_scenes/gt_map.json \
  --output-dir outputs/prepared-with-gt \
  --seed 42 \
  --sam3d-root "${SAM3D_ROOT}" \
  --sam3d-config "${SAM3D_PIPELINE_CONFIG}" \
  --gaps-binary "${GAPS_MSHALIGN}" \
  --generate-training-gt
```

See [the GT data contract](docs/DATA.md#generate-training-gt) for validation rules.

## 3. Train and resume MOD

The default training example uses the bundled cache and its matching historical
targets. The compact profile keeps the SAM3D backend and the recovered
pose/Chamfer objective, with a smaller network and a short training duration.
It requires PyTorch3D, installed with the GPU environment above.

```bash
# For other prepared data, replace --data-json with its prepared manifest.
bash scripts/train.sh \
  --config configs/demo_sam3d.yaml \
  --data-json assets/demo/real/prepared/prepared_data.json \
  --output-dir outputs/demo/training \
  --device cuda \
  --max-train-steps 2

# Continue the saved model/optimizer to a total of four steps.
bash scripts/train.sh \
  --config configs/demo_sam3d.yaml \
  --data-json assets/demo/real/prepared/prepared_data.json \
  --resume outputs/demo/training/checkpoints/last.pt \
  --output-dir outputs/demo/training-resumed \
  --device cuda \
  --max-train-steps 4
```

Outputs include `checkpoints/last.pt`, `metrics.jsonl`, `resolved_config.json`,
and a training summary. Use a new output directory for a new experiment.
`--max-train-steps` counts total optimizer steps, including resumed steps.
`--precision fp32|fp16|bf16` and `--seed` override their configuration values.

After [preparation with training GT](#prepare-with-training-gt) succeeds,
train directly from its new cache:

```bash
bash scripts/train.sh \
  --config configs/demo_sam3d.yaml \
  --data-json outputs/prepared-with-gt/prepared_data.json \
  --output-dir outputs/training-from-raw \
  --device cuda \
  --allow-legacy-pickle \
  --max-train-steps 2
# For other data, use its prepared manifest, including matching targets.
```

To exercise the full-size recovered paper architecture on the demo, select
`--config configs/pose_refiner_paper.yaml` and keep the same demo `--data-json`.
For a longer run, omit `--max-train-steps`; optional configuration overrides
follow the flags, for example `train.epochs=20`. This profile uses AdamW at
`1e-5`, accumulation `2`, translation/quaternion/raw-scale weights `100/0.1/100`,
and symmetric PyTorch3D Chamfer weight `100` with 1,024 points. Its fixed
909,000-step schedule remains unchanged by a bounded diagnostic run. The
unreleased full training split and paper checkpoint are still needed to
reproduce paper scores.

| Configuration | Backend | Purpose |
|---|---|---|
| `configs/demo_sam3d.yaml` | `sam3d` | Compact SAM3D-backed model for the bundled scene |
| `configs/pose_refiner_paper.yaml` | `sam3d` | Sanitized paper architecture, objective, and schedule |
| `configs/pose_refiner.yaml` | `sam3d` | Pose-only SAM3D template |
| `configs/pose_refiner_direct.yaml` | `direct` | Direct pose head on cached features, without the SAM3D decoder |
| `configs/demo_direct.yaml` | `direct` | Tiny model for the generated 8-dimensional CPU fixture |

Select the configuration appropriate to your feature dimensions and backend.
Paths set inside YAML or with `train.data_json=...`/`val.data_json=...`
overrides are resolved relative to the YAML directory; the explicit
`--data-json` flag uses the current directory.

## 4. Infer poses and export meshes

Inference can run immediately with the bundled model, independently of training.
That model only checks the workflow; its poses are not meaningful results (see
[Bundled checkpoints](#bundled-checkpoints)).

```bash
# For other data, replace --data-json; for your trained model, replace --checkpoint.
bash scripts/infer.sh \
  --checkpoint assets/demo/real/model.pt \
  --data-json assets/demo/real/prepared/prepared_data.json \
  --output-dir outputs/demo/inference \
  --device cuda \
  --export-meshes
```

The scene directory is
`outputs/demo/inference/gso__train_0000_az_055_el_073_fr_0000/`.
It contains `mod_pose.json`, `posed_meshes/obj_*.ply`, and
`posed_meshes/scene.glb`. Check the root `inference_manifest.json` for scene
statuses. Omit `--export-meshes` for pose-only output. Use `--overwrite` to
replace existing predictions and `--continue-on-error` for batch diagnostics.

Run your newly trained checkpoint on the fresh raw-data cache with:

```bash
bash scripts/infer.sh \
  --checkpoint outputs/training-from-raw/checkpoints/last.pt \
  --data-json outputs/prepared-with-gt/prepared_data.json \
  --output-dir outputs/inference-from-raw \
  --device cuda \
  --allow-legacy-pickle \
  --export-meshes
# You can also infer on outputs/demo/prepared/prepared_data.json without targets.
```

Versioned `.pt` checkpoints store their model configuration and backend.
For an old `model.pth`/`model_state_dict` checkpoint, additionally supply
`--backend sam3d --model-config configs/pose_refiner_paper.yaml`, adjusting the
configuration to match that checkpoint exactly.

### Bundled checkpoints

| File | Backend | What it is |
|---|---|---|
| `assets/demo/real/model.pt` | `sam3d` | Compact MOD trained for two steps on the demo scene (85 MB) |
| `assets/demo/portable/model.pt` | `direct` | Tiny fixture for the CPU interface test (21 kB) |

**Neither file is the ECCV paper checkpoint.** Use them only to check the
workflow. The [release manifest](docs/release/manifest.json) identifies the
paper MOD snapshot at optimizer step 2,000 by its size (336,133,558 bytes)
and SHA-256. Check a candidate with `sha256sum model.pth` on Linux or
`shasum -a 256 model.pth` on macOS. The full digest must match:

```text
aaf6e3fb5256ca7be8dd9f5472a85309b9194d868ea997e05556194f507ddf22
```

The paper checkpoint is still a [release item](#release-status).

## 5. Compute geometry metrics

`python scripts/metrics.py` and the installed `mod-metrics` command compute
filled-voxel IoU, symmetric non-squared surface Chamfer distance, and F-score
for meshes **already in the same frame**. They do not align or rescale meshes.

For a runnable diagnostic using the bundled scene, export its registered
training-target poses on the same canonical meshes, then compare with section
4's prediction:

```bash
python - <<'PY'
from multi_object_decoder.data import SceneDataset
from multi_object_decoder.export import export_posed_meshes
sample = next(iter(SceneDataset(
    "assets/demo/real/prepared/prepared_data.json", require_target=True)))
export_posed_meshes(sample.record, sample.object_names, sample.target_poses,
                   "outputs/demo/target-meshes")
PY

python scripts/metrics.py \
  --gt-mesh outputs/demo/target-meshes/scene.glb \
  --pred-mesh outputs/demo/inference/gso__train_0000_az_055_el_073_fr_0000/posed_meshes/scene.glb \
  --output-json outputs/demo/aligned_metrics.json \
  --num-grids 64 --scale 2.0 --num-samples 10000 \
  --f-score-threshold 0.1 --seed 0
# For other data, replace both meshes with your already-aligned GT/prediction.
# Add --iou-only to skip Chamfer distance and F-score.
```

This checks consistency with the demo's registered training targets; its GT
mesh is reconstructed from SAM3D canonical meshes, not original scene geometry.
It is not a held-out benchmark or a paper-score reproduction. Voxel pitch is
`scale / num_grids` (default `2 / 64`); `scale` controls pitch, not input size.
The F-score threshold uses the meshes' own length unit.

### Legacy paper evaluator and result reports

`scripts/evaluate.py` wraps the paper's external validator
(`SAM3D_ROOT/scripts/validate_predicted_poses_quick.py`), and
`scripts/compute_stats.py` aggregates its nested per-scene metrics into JSON
and Excel reports. That validator and its project-specific PartCrafter/SAM3
helpers are absent from clean upstream checkouts, so the full evaluator is
**not currently a clean-clone workflow**; it also needs GAPs and matching raw
GT geometry. The interface, the evaluation-manifest schema, and the alignment
caveats are documented in [docs/IOU_METRICS.md](docs/IOU_METRICS.md).
Physical/contact metrics remain unreleased.

## 6. Use the public benchmark or your own dataset

The public MessyKitchens-Real snapshot includes 100 scenes with RGB, object
models, scene geometry, and world-space object poses. The inspected revision
does not include instance masks or MOD-ready evaluation/split manifests.
Downloading it alone is insufficient for `prepare.sh`; supply corresponding
integer masks and construct the raw manifest described in section 2.

```bash
hf download MessyKitchens/MessyKitchens \
  --repo-type dataset \
  --revision edc548246682daa6f4b23460e6317847a4541271 \
  --local-dir data/MessyKitchens
# Create your raw manifest, then replace the demo --data-json argument.
# Supply GT scene-node correspondences to generate matched training targets.
```

Additional raw scene bundles, for example sets of GSO hard scenes with several
views per scene, are not distributed with this repository. If you have one,
keep it under `data/` (ignored by Git), write a raw manifest as in section 2
with paths relative to that manifest, and pass it to
`scripts/prepare.sh --data-json`.

Keep raw files immutable and write prepared caches/checkpoints/predictions to
separate output directories. Moving a prepared manifest requires keeping all
of its referenced raw inputs, canonical meshes, and target files reachable.
No synthetic scene-generation or real-data annotation command is supplied
because those pipelines have not yet been released. See
[docs/WORKFLOWS.md](docs/WORKFLOWS.md) for the production commands on your own
data.

## 7. Development and release checks

After the [CPU quick start](#quick-start-on-cpu), install the test extras and
run the suite and the linter:

```bash
.venv/bin/python -m pip install -e '.[train,iou,test]'
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider
.venv/bin/python -m ruff check --no-cache .
# To include the native registration test, also export GAPS_MSHALIGN.
```

After CPU checks, restore `MOD_PYTHON` to the SAM3D environment's interpreter
before returning to GPU commands. The same checks run in
[GitHub Actions](.github/workflows/ci.yml) on every push and pull request.
Please read [CONTRIBUTING.md](.github/CONTRIBUTING.md) before opening a pull
request and [SECURITY.md](.github/SECURITY.md) before reporting a
vulnerability.

The release checker expects a clean source payload, so do not run its default
check against a development tree containing `.venv/` or `outputs/`. After
reviewing and committing the intended changes, check a separate clean export:

```bash
# Maintainer check: exports committed files only, without local data or environments.
MOD_RELEASE_DIR=$(mktemp -d)
git archive HEAD | tar -x -C "${MOD_RELEASE_DIR}"
.venv/bin/python scripts/dev/check_release.py "${MOD_RELEASE_DIR}"
```

The checker verifies demo hashes and the allowed source payload.
`--require-git` is for a separate clean committed clone rather than an archive;
`--paper-exact` is expected to fail until the unreleased paper artifacts are
published. Maintainer-only fixture generation/conversion tools live in
`scripts/dev/`; normal preparation uses section 2 and never needs to rebundle
cached features. The full procedure is in
[docs/release/README.md](docs/release/README.md).

## Documentation

| Document | Contents |
|---|---|
| [docs/DATA.md](docs/DATA.md) | Public dataset snapshot, raw and prepared manifest schemas, training-GT registration, paper split status |
| [docs/WORKFLOWS.md](docs/WORKFLOWS.md) | Preparation, training, inference, and metrics on your own data |
| [docs/SAM3D.md](docs/SAM3D.md) | Pinned SAM3D environment and the runtime integration MOD uses |
| [docs/IOU_METRICS.md](docs/IOU_METRICS.md) | Local IoU, Chamfer distance, and F-score conventions, and the legacy paper evaluator |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | What is verifiable from a clean checkout versus the paper-exact artifacts |
| [docs/OPEN_SOURCE_PROGRESS.md](docs/OPEN_SOURCE_PROGRESS.md) | Staged release roadmap for data, models, and pipelines |
| [docs/release/](docs/release/README.md) | Release procedure, verification receipts, and the machine-readable manifest |
| [assets/demo/README.md](assets/demo/README.md) | Provenance, licenses, and numeric contract of the bundled demo data |
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | Incorporated and external third-party code and their licenses |
| [CHANGELOG.md](CHANGELOG.md) | Notable changes per release |

## Verification and reproducibility limits

The bundled demos were last verified on September 21, 2026. The full CPU test
suite passed, with only the optional PyTorch3D parity test skipped, including
native GAPs registration and training with CLI- and config-relative data paths.
Independent CPU preparation, training, resume, inference, and mesh-metric checks
passed, all bundled assets matched their recorded sizes and SHA256 hashes, and
the clean source export passed the release checker. On an A100-SXM4-40GB with
the clean pinned SAM3D source, fresh preparation of the bundled RGB and masks,
compact training on the historical cache, inference with the bundled checkpoint,
and inference of the newly trained checkpoint on the fresh cache all completed
with zero failed scenes. Runtimes, environment details, and historical runs are
recorded in [docs/release/VERIFICATION.md](docs/release/VERIFICATION.md) and
[docs/release/verification.json](docs/release/verification.json).

These runs validate the workflow, not paper scores. The matching original GT
scene remains required to verify fresh RGB/masks, cache extraction, GT
registration, and training end to end; native registration tests use synthetic
geometry and do not establish real-data registration quality; and no full paper
benchmark scores are claimed. [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)
describes the boundary between the release candidate and the paper artifacts.

## License and attribution

MOD builds on SAM 3D Objects. The geometry metrics include PartCrafter-derived
code. The demo render uses Google Scanned Objects (Google Research, CC BY 4.0).
Its image, labels, cached numerical features, canonical meshes, and registered
targets retain their original numeric content; source hashes and transformations
are recorded in the demo provenance. The full raw GSO archive is not bundled.

Source code and generated CPU fixtures are Apache-2.0. The synthetic GSO demo
data are CC BY 4.0 (`assets/demo/LICENSE-DATA`); the bundled SAM3D-backed MOD
checkpoint includes SAM-derived components and uses the SAM License
(`assets/demo/LICENSE-SAM`). External SAM3D source/base weights have their own
SAM License. MessyKitchens-Real is separately distributed under CC BY-NC 4.0.
The code license does not relicense any of these datasets or external weights.
`LICENSE`, `NOTICE`, and `THIRD_PARTY_NOTICES.md` retain the full attribution and
incorporated-code notices.

## Citation

```bibtex
@inproceedings{ansari2026messykitchens,
  title     = {MessyKitchens: Contact-rich Object-level 3D Scene Reconstruction},
  author    = {Ansari, Junaid Ahmed and Ding, Ran and Pizzati, Fabio and Laptev, Ivan},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2603.16868}
}
```
