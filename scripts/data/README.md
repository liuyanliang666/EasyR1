# Data Conversion Scripts

This folder stores dataset conversion utilities for EasyR1.

## ALFRED -> EasyR1 JSONL

Script:

`/Users/mac/python/EasyR1/scripts/data/convert_alfred_to_dataset.py`

### Purpose

Convert ALFRED trajectory folders (each containing `augmented_traj_data.json`) into EasyR1-compatible JSONL records with fields such as:

- `prompt`
- `images`
- `answer`
- `trial_id`
- `low_idx`

Optional fields:

- `gt_bbox`
- `gt_mask`
- `gt_point`
- `depth_images` (when enabled)
- `instance_masks` (when enabled)

### Expected input layout

Default `--alfred-root` is `alfred_data`, and each trial directory should look like:

```text
alfred_data/
  trial_xxx/
    augmented_traj_data.json
    high_res_images/
    depth_images/              # optional
    instance_masks/            # optional
    topdown_images/            # generated when top-down output root is not set
```

### Usage

Run from repository root:

```bash
cd /Users/mac/python/EasyR1
python /Users/mac/python/EasyR1/scripts/data/convert_alfred_to_dataset.py \
  --alfred-root /path/to/alfred_data \
  --output /path/to/alfred_dataset.jsonl
```

Use the last frame for each low-level action instead of the default first frame:

```bash
python /Users/mac/python/EasyR1/scripts/data/convert_alfred_to_dataset.py \
  --alfred-root /path/to/alfred_data \
  --output /path/to/alfred_dataset.jsonl \
  --frame-pick last
```

Include depth and instance-mask paths:

```bash
python /Users/mac/python/EasyR1/scripts/data/convert_alfred_to_dataset.py \
  --alfred-root /path/to/alfred_data \
  --output /path/to/alfred_dataset.jsonl \
  --include-depth-images \
  --include-instance-masks
```

Generate cumulative top-down maps and append them as the second image in each sample:

```bash
python /Users/mac/python/EasyR1/scripts/data/convert_alfred_to_dataset.py \
  --alfred-root /path/to/alfred_data \
  --output /path/to/alfred_topdown_dataset.jsonl \
  --include-topdown-images
```

Write the generated top-down maps to a separate directory tree instead of each trial folder:

```bash
python /Users/mac/python/EasyR1/scripts/data/convert_alfred_to_dataset.py \
  --alfred-root /path/to/alfred_data \
  --output /path/to/alfred_topdown_dataset.jsonl \
  --include-topdown-images \
  --topdown-output-root /path/to/alfred_topdown_maps
```

Balance interaction actions against `Move:forward` by oversampling existing interaction records:

```bash
python /Users/mac/python/EasyR1/scripts/data/augment_alfred_interactions.py \
  /path/to/alfred_topdown_dataset.jsonl \
  /path/to/alfred_topdown_interaction_augmented.jsonl
```

By default, the script uses the `Move:forward` count as the target interaction total. It only duplicates existing interaction samples, appends the duplicates after the original records, keeps the original record schema unchanged, and prioritizes currently rare interaction actions such as `SliceObject`, `ToggleObjectOff`, `OpenObject`, and `CloseObject`. Use `--seed` for deterministic duplicate selection, `--target-interaction-total` to set an explicit target, and `--annotate-duplicates` only when you want augmentation metadata fields for auditing rather than direct training.

### Arguments

- `--alfred-root` (Path, default: `alfred_data`)
- `--output` (Path, default: `alfred_dataset.jsonl`)
- `--image-subdir` (str, default: `high_res_images`)
- `--frame-pick` (`first` or `last`, default: `first`)
- `--include-depth-images` (flag)
- `--include-instance-masks` (flag)
- `--include-topdown-images` (flag)
- `--topdown-subdir` (str, default: `topdown_images`)
- `--topdown-output-root` (Path, optional; when set, top-down maps are written under this separate root)
- `--topdown-rgb-subdir` (str, default: `high_res_images`)
- `--topdown-frame-policy` (`first`, `last`, or `all`, default: `first`)
- `--topdown-depth-subdir` (str, default: `depth_images`)
- `--topdown-depth-format` (`auto`, `uint8`, `uint16_mm`, `uint16_scaled`, or `rgb_packed`)
- `--topdown-depth-scale` (float, optional)
- `--topdown-max-depth` (float, default: `10.0`)
- `--topdown-min-depth` (float, default: `0.5`)
- `--topdown-fov` (float, default: `60.0`)
- `--topdown-sample-stride` (int, default: `1`)
- `--topdown-min-height` (float, default: `-0.5`)
- `--topdown-max-height` (float, default: `15.0`)
- `--topdown-resolution` (float, default: `0.015`)
- `--topdown-padding` (float, default: `0.25`)
- `--topdown-display-scale` (int, default: `3`)
- `--topdown-occupancy-dilation` (int, default: `1`)
- `--topdown-occupancy-threshold` (float, default: `1.0`)
- `--topdown-camera-y-offset` (float, default: `0.0`) — meters added to `scene.init_action.y` to set the camera world height. `0.0` keeps legacy behavior (camera at agent base); pass `0.675` for ALFRED's physically correct camera height (combine with `--topdown-min-height 0.1 --topdown-max-height 2.0` so floor/ceiling are filtered correctly).
- `--topdown-square-bounds` / `--no-topdown-square-bounds` (default: `false`)
- `--topdown-include-interaction-actions` / `--no-topdown-include-interaction-actions`
- `--topdown-save-step-grids` / `--no-topdown-save-step-grids` (default: `false`)

### Interaction augmentation arguments

Script:

`/Users/mac/python/EasyR1/scripts/data/augment_alfred_interactions.py`

- `input_jsonl` / `output_jsonl`
- `--answer-key` (str, default: `answer`)
- `--target-action` (str, default: `Move:forward`)
- `--target-interaction-total` (int, optional; overrides the target-action count)
- `--seed` (int, default: `42`)
- `--annotate-duplicates`

### Use in EasyR1 config

Point `data.train_files` / `data.val_files` to your generated local JSONL:

```yaml
data:
  train_files: /path/to/alfred_train.jsonl
  val_files: /path/to/alfred_val.jsonl
```

When using `--include-topdown-images`, switch the prompt template to:

```yaml
data:
  format_prompt: /Users/mac/python/EasyR1/examples/format_prompt/alfred_topdown.jinja
```
