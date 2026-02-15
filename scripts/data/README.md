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
```

### Usage

Run from repository root:

```bash
cd /Users/mac/python/EasyR1
python /Users/mac/python/EasyR1/scripts/data/convert_alfred_to_dataset.py \
  --alfred-root /path/to/alfred_data \
  --output /path/to/alfred_dataset.jsonl
```

Use the first frame for each low-level action:

```bash
python /Users/mac/python/EasyR1/scripts/data/convert_alfred_to_dataset.py \
  --alfred-root /path/to/alfred_data \
  --output /path/to/alfred_dataset.jsonl \
  --frame-pick first
```

Include depth and instance-mask paths:

```bash
python /Users/mac/python/EasyR1/scripts/data/convert_alfred_to_dataset.py \
  --alfred-root /path/to/alfred_data \
  --output /path/to/alfred_dataset.jsonl \
  --include-depth-images \
  --include-instance-masks
```

### Arguments

- `--alfred-root` (Path, default: `alfred_data`)
- `--output` (Path, default: `alfred_dataset.jsonl`)
- `--image-subdir` (str, default: `high_res_images`)
- `--frame-pick` (`first` or `last`, default: `last`)
- `--include-depth-images` (flag)
- `--include-instance-masks` (flag)

### Use in EasyR1 config

Point `data.train_files` / `data.val_files` to your generated local JSONL:

```yaml
data:
  train_files: /path/to/alfred_train.jsonl
  val_files: /path/to/alfred_val.jsonl
```
