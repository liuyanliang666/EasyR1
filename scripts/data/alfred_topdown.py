from __future__ import annotations

import argparse
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

try:
    from scipy.ndimage import binary_dilation
except ImportError:
    binary_dilation = None

INTERACTION_ACTIONS = {
    "PickupObject",
    "PutObject",
    "CloseObject",
    "OpenObject",
    "ToggleObjectOn",
    "ToggleObjectOff",
    "SliceObject",
}


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float
    pitch: float
    camera_height: float


@dataclass(frozen=True)
class FramePose:
    low_idx: int
    image_name: str
    pose: Pose
    action: str


@dataclass(frozen=True)
class RenderBounds:
    min_x: float
    max_x: float
    min_y: float
    max_y: float


@dataclass(frozen=True)
class TopdownConfig:
    output_subdir: str = "topdown_images"
    output_root: Path | None = None
    rgb_subdir: str = "high_res_images"
    depth_subdir: str = "depth_images"
    frame_policy: str = "first"
    depth_format: str = "uint8"
    depth_scale: float | None = None
    max_depth: float = 10.0
    min_depth: float = 0.6
    fov: float = 60.0
    sample_stride: int = 1
    min_height: float = -0.50
    max_height: float = 15.00
    resolution: float = 0.015
    padding: float = 0.25
    display_scale: int = 3
    occupancy_dilation: int = 1
    occupancy_threshold: float = 1.0
    output_size: tuple[int, int] | None = (600, 600)
    square_bounds: bool = False
    include_interaction_actions: bool = False
    save_step_grids: bool = False
    camera_y_offset: float = 0.0


def add_topdown_cli_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--include-topdown-images",
        action="store_true",
        help="Reconstruct and append a cumulative top-down occupancy map to each ALFRED sample.",
    )
    parser.add_argument(
        "--topdown-subdir",
        default="topdown_images",
        help="Leaf directory name used to store generated top-down maps.",
    )
    parser.add_argument(
        "--topdown-output-root",
        type=Path,
        default=None,
        help="Optional separate root directory for top-down outputs. When set, maps are written there instead of under each trial directory.",
    )
    parser.add_argument(
        "--topdown-rgb-subdir",
        default="high_res_images",
        help="RGB image subdirectory used when saving per-step debug grids.",
    )
    parser.add_argument(
        "--topdown-frame-policy",
        choices=("first", "last", "all"),
        default="first",
        help="Which frame(s) to accumulate per low-level action.",
    )
    parser.add_argument(
        "--topdown-depth-subdir",
        default="depth_images",
        help="Depth image subdirectory used for top-down reconstruction.",
    )
    parser.add_argument(
        "--topdown-depth-format",
        choices=("auto", "uint8", "uint16_mm", "uint16_scaled", "rgb_packed"),
        default="uint8",
        help="How to decode depth images into meters when building the top-down map.",
    )
    parser.add_argument(
        "--topdown-depth-scale",
        type=float,
        default=None,
        help="Optional divisor for integer depth images, such as 1000 for millimeters.",
    )
    parser.add_argument("--topdown-max-depth", type=float, default=10.0, help="Maximum usable depth in meters.")
    parser.add_argument("--topdown-min-depth", type=float, default=0.6, help="Minimum usable depth in meters.")
    parser.add_argument("--topdown-fov", type=float, default=60.0, help="Horizontal camera field of view in degrees.")
    parser.add_argument(
        "--topdown-sample-stride",
        type=int,
        default=1,
        help="Pixel stride used while sampling depth for top-down reconstruction.",
    )
    parser.add_argument(
        "--topdown-min-height",
        type=float,
        default=-0.50,
        help="Keep reconstructed points above this world Z height.",
    )
    parser.add_argument(
        "--topdown-max-height",
        type=float,
        default=15.00,
        help="Keep reconstructed points below this world Z height.",
    )
    parser.add_argument(
        "--topdown-resolution",
        type=float,
        default=0.015,
        help="Occupancy-map resolution in meters per pixel.",
    )
    parser.add_argument(
        "--topdown-padding",
        type=float,
        default=0.25,
        help="Extra margin added around the rendered top-down map.",
    )
    parser.add_argument(
        "--topdown-display-scale",
        type=int,
        default=3,
        help="Upscale factor applied when saving top-down PNGs.",
    )
    parser.add_argument(
        "--topdown-occupancy-dilation",
        type=int,
        default=1,
        help="Binary dilation passes on occupied cells. Requires scipy when > 0.",
    )
    parser.add_argument(
        "--topdown-occupancy-threshold",
        type=float,
        default=1.0,
        help="Minimum accumulated count required to mark a cell occupied.",
    )
    parser.add_argument(
        "--topdown-square-bounds",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Render a square top-down map extent.",
    )
    parser.add_argument(
        "--topdown-include-interaction-actions",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include interaction-action frames in map accumulation.",
    )
    parser.add_argument(
        "--topdown-save-step-grids",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save per-step 2x3 debug grids alongside the generated top-down maps.",
    )
    parser.add_argument(
        "--topdown-camera-y-offset",
        type=float,
        default=0.0,
        help=(
            "Meters added to scene.init_action.y when computing the camera world height. "
            "Default 0.0 keeps legacy behavior (camera_height = agent_base_y). "
            "Pass 0.675 for ALFRED's physically correct camera height."
        ),
    )


def config_from_args(args: argparse.Namespace) -> TopdownConfig:
    return TopdownConfig(
        output_subdir=args.topdown_subdir,
        output_root=args.topdown_output_root.resolve() if args.topdown_output_root is not None else None,
        rgb_subdir=args.topdown_rgb_subdir,
        depth_subdir=args.topdown_depth_subdir,
        frame_policy=args.topdown_frame_policy,
        depth_format=args.topdown_depth_format,
        depth_scale=args.topdown_depth_scale,
        max_depth=args.topdown_max_depth,
        min_depth=args.topdown_min_depth,
        fov=args.topdown_fov,
        sample_stride=args.topdown_sample_stride,
        min_height=args.topdown_min_height,
        max_height=args.topdown_max_height,
        resolution=args.topdown_resolution,
        padding=args.topdown_padding,
        display_scale=args.topdown_display_scale,
        occupancy_dilation=args.topdown_occupancy_dilation,
        occupancy_threshold=args.topdown_occupancy_threshold,
        square_bounds=args.topdown_square_bounds,
        include_interaction_actions=args.topdown_include_interaction_actions,
        save_step_grids=args.topdown_save_step_grids,
        camera_y_offset=args.topdown_camera_y_offset,
    )


def deg2rad(value: float) -> float:
    return value * math.pi / 180.0


def squeeze_depth_channels(raw: np.ndarray) -> np.ndarray:
    if raw.ndim == 2:
        return raw
    if raw.ndim == 3 and raw.shape[2] >= 1:
        if raw.shape[2] >= 3 and np.array_equal(raw[..., 0], raw[..., 1]) and np.array_equal(raw[..., 1], raw[..., 2]):
            return raw[..., 0]
        return raw[..., 0]
    raise ValueError(f"Unsupported depth image shape: {raw.shape}")


def decode_rgb_packed_depth(raw: np.ndarray, max_depth: float, depth_scale: float | None) -> np.ndarray:
    if raw.ndim != 3 or raw.shape[2] < 3:
        raise ValueError("Packed RGB depth decoding requires a 3-channel image.")
    packed = (
        raw[..., 0].astype(np.float32)
        + raw[..., 1].astype(np.float32) * 256.0
        + raw[..., 2].astype(np.float32) * 65536.0
    )
    if depth_scale is not None:
        return packed / depth_scale
    packed_max = float(np.max(packed))
    if packed_max <= 0:
        return packed
    return packed / packed_max * max_depth


def decode_depth_auto(raw: np.ndarray, max_depth: float, depth_scale: float | None) -> np.ndarray:
    if raw.ndim == 3 and raw.shape[2] >= 3:
        if np.array_equal(raw[..., 0], raw[..., 1]) and np.array_equal(raw[..., 1], raw[..., 2]):
            raw = raw[..., 0]
        else:
            return decode_rgb_packed_depth(raw, max_depth=max_depth, depth_scale=depth_scale)

    if raw.dtype == np.uint8:
        return raw.astype(np.float32) / 255.0 * max_depth
    if raw.dtype == np.uint16:
        scale = depth_scale if depth_scale is not None else 1000.0
        return raw.astype(np.float32) / scale
    if np.issubdtype(raw.dtype, np.integer):
        scale = depth_scale if depth_scale is not None else max(float(raw.max()), 1.0)
        return raw.astype(np.float32) / scale * max_depth
    return raw.astype(np.float32)


def load_depth_image(path: Path, config: TopdownConfig) -> np.ndarray:
    with Image.open(path) as image:
        raw = np.array(image)

    if config.depth_format == "auto":
        return decode_depth_auto(raw, config.max_depth, config.depth_scale)
    if config.depth_format == "uint8":
        return squeeze_depth_channels(raw).astype(np.float32) / 255.0 * config.max_depth
    if config.depth_format == "uint16_mm":
        return squeeze_depth_channels(raw).astype(np.float32) / 1000.0
    if config.depth_format == "uint16_scaled":
        if config.depth_scale is None:
            raise ValueError("--topdown-depth-scale is required when --topdown-depth-format=uint16_scaled")
        return squeeze_depth_channels(raw).astype(np.float32) / config.depth_scale
    if config.depth_format == "rgb_packed":
        return decode_rgb_packed_depth(raw, config.max_depth, config.depth_scale)
    raise ValueError(f"Unsupported depth format: {config.depth_format}")


def parse_init_pose(scene: dict, camera_y_offset: float = 0.0) -> Pose:
    init_action = scene.get("init_action")
    if not isinstance(init_action, dict):
        raise ValueError("scene.init_action is missing")
    return Pose(
        x=float(init_action["z"]),
        y=-float(init_action["x"]),
        yaw=-deg2rad(float(init_action["rotation"])),
        pitch=-deg2rad(float(init_action["horizon"])),
        camera_height=float(init_action["y"]) + camera_y_offset,
    )


def action_name(low_action: dict) -> str | None:
    discrete_action = low_action.get("discrete_action")
    if not isinstance(discrete_action, dict):
        return None
    action = discrete_action.get("action")
    return action if isinstance(action, str) else None


def is_interaction_action(action: str | None) -> bool:
    return action in INTERACTION_ACTIONS


def apply_action(pose: Pose, action: str) -> Pose:
    x, y, yaw, pitch = pose.x, pose.y, pose.yaw, pose.pitch
    if action == "MoveAhead_25":
        x += 0.25 * math.cos(yaw)
        y += 0.25 * math.sin(yaw)
    elif action == "MoveBack_25":
        x -= 0.25 * math.cos(yaw)
        y -= 0.25 * math.sin(yaw)
    elif action == "RotateLeft_90":
        yaw += math.pi / 2.0
    elif action == "RotateRight_90":
        yaw -= math.pi / 2.0
    elif action == "LookDown_15":
        pitch -= deg2rad(15.0)
    elif action == "LookUp_15":
        pitch += deg2rad(15.0)
    return Pose(x=x, y=y, yaw=yaw, pitch=pitch, camera_height=pose.camera_height)


def interpolate_angle(start: float, end: float, t: float) -> float:
    delta = math.atan2(math.sin(end - start), math.cos(end - start))
    return start + t * delta


def interpolate_pose(start: Pose, end: Pose, t: float) -> Pose:
    return Pose(
        x=(1.0 - t) * start.x + t * end.x,
        y=(1.0 - t) * start.y + t * end.y,
        yaw=interpolate_angle(start.yaw, end.yaw, t),
        pitch=interpolate_angle(start.pitch, end.pitch, t),
        camera_height=(1.0 - t) * start.camera_height + t * end.camera_height,
    )


def select_image_names(images: list[dict], frame_policy: str) -> dict[int, list[str]]:
    by_low_idx: dict[int, list[str]] = defaultdict(list)
    for item in images:
        low_idx = item.get("low_idx")
        image_name = item.get("image_name")
        if isinstance(low_idx, int) and isinstance(image_name, str):
            by_low_idx[low_idx].append(image_name)

    selected: dict[int, list[str]] = {}
    for low_idx, names in by_low_idx.items():
        if frame_policy == "first":
            selected[low_idx] = [names[0]]
        elif frame_policy == "last":
            selected[low_idx] = [names[-1]]
        else:
            selected[low_idx] = names
    return selected


def collect_frame_poses(traj: dict, config: TopdownConfig) -> list[FramePose]:
    scene = traj.get("scene")
    images = traj.get("images")
    plan = traj.get("plan")
    if not isinstance(scene, dict):
        raise ValueError("scene is missing")
    if not isinstance(images, list):
        raise ValueError("images is missing")
    if not isinstance(plan, dict) or not isinstance(plan.get("low_actions"), list):
        raise ValueError("plan.low_actions is missing")

    low_actions: list[dict] = plan["low_actions"]
    grouped_images = select_image_names(images, frame_policy="all")
    pose = parse_init_pose(scene, config.camera_y_offset)
    frame_poses: list[FramePose] = []

    for low_idx, low_action in enumerate(low_actions):
        start_pose = pose
        name = action_name(low_action)
        if name:
            pose = apply_action(pose, name)
        end_pose = pose
        if is_interaction_action(name) and not config.include_interaction_actions:
            continue

        names = grouped_images.get(low_idx, [])
        effective_policy = config.frame_policy
        if is_interaction_action(name) and effective_policy == "all":
            effective_policy = "last"

        if effective_policy == "all":
            frame_count = len(names)
            for frame_index, image_name in enumerate(names):
                if frame_count <= 1:
                    interp = 1.0
                else:
                    interp = frame_index / (frame_count - 1)
                frame_poses.append(
                    FramePose(
                        low_idx=low_idx,
                        image_name=image_name,
                        pose=interpolate_pose(start_pose, end_pose, interp),
                        action=name or "UNKNOWN",
                    )
                )
        elif effective_policy == "first":
            if names:
                frame_poses.append(
                    FramePose(low_idx=low_idx, image_name=names[0], pose=start_pose, action=name or "UNKNOWN")
                )
        else:
            if names:
                frame_poses.append(
                    FramePose(low_idx=low_idx, image_name=names[-1], pose=end_pose, action=name or "UNKNOWN")
                )
    return frame_poses


def collect_low_action_poses(traj: dict, camera_y_offset: float = 0.0) -> list[Pose]:
    scene = traj.get("scene")
    plan = traj.get("plan")
    if not isinstance(scene, dict):
        raise ValueError("scene is missing")
    if not isinstance(plan, dict) or not isinstance(plan.get("low_actions"), list):
        raise ValueError("plan.low_actions is missing")

    low_actions: list[dict] = plan["low_actions"]
    pose = parse_init_pose(scene, camera_y_offset)
    poses: list[Pose] = []
    for low_action in low_actions:
        name = action_name(low_action)
        if name:
            pose = apply_action(pose, name)
        poses.append(pose)
    return poses


def collect_low_action_start_poses(traj: dict, camera_y_offset: float = 0.0) -> list[Pose]:
    scene = traj.get("scene")
    plan = traj.get("plan")
    if not isinstance(scene, dict):
        raise ValueError("scene is missing")
    if not isinstance(plan, dict) or not isinstance(plan.get("low_actions"), list):
        raise ValueError("plan.low_actions is missing")

    low_actions: list[dict] = plan["low_actions"]
    pose = parse_init_pose(scene, camera_y_offset)
    poses: list[Pose] = []
    for low_action in low_actions:
        poses.append(pose)
        name = action_name(low_action)
        if name:
            pose = apply_action(pose, name)
    return poses


def depth_to_world_points(depth_m: np.ndarray, pose: Pose, config: TopdownConfig) -> np.ndarray:
    height, width = depth_m.shape
    step = max(1, config.sample_stride)
    depth = depth_m[::step, ::step].astype(np.float32)

    rows = np.arange(0, height, step, dtype=np.float32)
    cols = np.arange(0, width, step, dtype=np.float32)
    vv, uu = np.meshgrid(rows, cols, indexing="ij")
    z_cam = depth

    valid = np.isfinite(z_cam) & (z_cam > config.min_depth) & (z_cam <= config.max_depth)
    if not np.any(valid):
        return np.empty((0, 2), dtype=np.float32)

    uu = uu[valid]
    vv = vv[valid]
    z_cam = z_cam[valid]

    fx = width / (2.0 * math.tan(deg2rad(config.fov) / 2.0))
    fy = fx
    cx = width / 2.0
    cy = height / 2.0
    x_cam = (uu - cx) * z_cam / fx
    y_cam = (cy - vv) * z_cam / fy
    xyz_cam = np.stack([x_cam, y_cam, z_cam], axis=1)

    cos_pitch = math.cos(pose.pitch)
    sin_pitch = math.sin(pose.pitch)
    x_rotation = np.array(
        [[1.0, 0.0, 0.0], [0.0, cos_pitch, -sin_pitch], [0.0, sin_pitch, cos_pitch]],
        dtype=np.float32,
    )
    cos_yaw = math.cos(pose.yaw)
    sin_yaw = math.sin(pose.yaw)
    y_rotation = np.array(
        [[cos_yaw, 0.0, sin_yaw], [0.0, 1.0, 0.0], [-sin_yaw, 0.0, cos_yaw]],
        dtype=np.float32,
    )
    world_to_camera = x_rotation @ y_rotation
    camera_to_world = np.linalg.inv(world_to_camera).astype(np.float32)
    xyz_world = xyz_cam @ camera_to_world.T

    thor_x = -pose.y
    thor_z = pose.x
    xzy_world = xyz_world[:, [0, 2, 1]]
    xzy_world[:, 0] += thor_x
    xzy_world[:, 1] += thor_z
    xzy_world[:, 2] += pose.camera_height

    points_world = np.empty_like(xzy_world)
    points_world[:, 0] = xzy_world[:, 1]
    points_world[:, 1] = -xzy_world[:, 0]
    points_world[:, 2] = xzy_world[:, 2]

    valid_height = (points_world[:, 2] >= config.min_height) & (points_world[:, 2] <= config.max_height)
    if not np.any(valid_height):
        return np.empty((0, 2), dtype=np.float32)

    return points_world[valid_height, :2].astype(np.float32)


def accumulate_world_points(
    trial_dir: Path,
    frame_poses: list[FramePose],
    config: TopdownConfig,
) -> tuple[np.ndarray, list[np.ndarray]]:
    point_chunks: list[np.ndarray] = []
    for frame_pose in frame_poses:
        depth_path = trial_dir / config.depth_subdir / frame_pose.image_name
        depth_m = load_depth_image(depth_path, config)
        point_chunks.append(depth_to_world_points(depth_m, frame_pose.pose, config))

    non_empty = [chunk for chunk in point_chunks if len(chunk) > 0]
    stacked = np.concatenate(non_empty, axis=0) if non_empty else np.empty((0, 2), dtype=np.float32)
    return stacked, point_chunks


def compute_bounds(points: np.ndarray, poses: list[Pose], padding: float, square: bool) -> RenderBounds:
    if not poses:
        raise ValueError("At least one pose is required to compute map bounds.")
    pose_x = np.array([pose.x for pose in poses], dtype=np.float32)
    pose_y = np.array([pose.y for pose in poses], dtype=np.float32)
    xs = np.concatenate([points[:, 0], pose_x]) if len(points) else pose_x
    ys = np.concatenate([points[:, 1], pose_y]) if len(points) else pose_y
    min_x = float(xs.min() - padding)
    max_x = float(xs.max() + padding)
    min_y = float(ys.min() - padding)
    max_y = float(ys.max() + padding)
    if not square:
        return RenderBounds(min_x=min_x, max_x=max_x, min_y=min_y, max_y=max_y)

    range_x = max_x - min_x
    range_y = max_y - min_y
    half_extent = max(range_x, range_y) / 2.0
    center_x = (min_x + max_x) / 2.0
    center_y = (min_y + max_y) / 2.0
    return RenderBounds(
        min_x=center_x - half_extent,
        max_x=center_x + half_extent,
        min_y=center_y - half_extent,
        max_y=center_y + half_extent,
    )


def build_count_map(bounds: RenderBounds, resolution: float) -> np.ndarray:
    width = int(math.ceil((bounds.max_x - bounds.min_x) / resolution)) + 1
    height = int(math.ceil((bounds.max_y - bounds.min_y) / resolution)) + 1
    return np.zeros((height, width), dtype=np.float32)


def add_points_to_count_map(counts: np.ndarray, points: np.ndarray, bounds: RenderBounds, resolution: float) -> None:
    if not len(points):
        return

    height, width = counts.shape
    px = np.rint((points[:, 0] - bounds.min_x) / resolution).astype(np.int32)
    py = np.rint((bounds.max_y - points[:, 1]) / resolution).astype(np.int32)
    valid = (px >= 0) & (px < width) & (py >= 0) & (py < height)
    np.add.at(counts, (py[valid], px[valid]), 1.0)


def render_occupancy_map(counts: np.ndarray, config: TopdownConfig) -> np.ndarray:
    occupied = counts >= config.occupancy_threshold
    if config.occupancy_dilation > 0 and binary_dilation is not None:
        occupied = binary_dilation(occupied, iterations=config.occupancy_dilation)
    return occupied


def render_clean_map(occupancy: np.ndarray, config: TopdownConfig) -> Image.Image:
    grayscale = np.where(occupancy, 255, 0).astype(np.uint8)
    image = Image.fromarray(grayscale, mode="L").convert("RGB")
    if config.display_scale > 1:
        image = image.resize(
            (image.width * config.display_scale, image.height * config.display_scale),
            resample=Image.Resampling.BILINEAR,
        )
    return image


def resize_to_output(image: Image.Image, config: TopdownConfig) -> Image.Image:
    if config.output_size is None:
        return image
    fitted = ImageOps.contain(image, config.output_size, method=Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", config.output_size, (0, 0, 0))
    offset = ((config.output_size[0] - fitted.width) // 2, (config.output_size[1] - fitted.height) // 2)
    canvas.paste(fitted, offset)
    return canvas


def render_debug_map(
    occupancy: np.ndarray,
    pose: Pose,
    bounds: RenderBounds,
    config: TopdownConfig,
) -> Image.Image:
    image = render_clean_map(occupancy, config)
    draw = ImageDraw.Draw(image)
    draw_pose_overlay(
        draw,
        pose,
        bounds=bounds,
        panel_size=image.size,
        resolution=config.resolution,
        color=(38, 136, 255),
        line_width=max(4, config.display_scale),
    )
    return resize_to_output(image, config)


def load_rgb_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def depth_to_color_image(depth_m: np.ndarray, max_depth: float) -> Image.Image:
    anchors = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    colors = np.array(
        [
            [13, 8, 135],
            [84, 3, 160],
            [139, 10, 165],
            [212, 72, 66],
            [240, 249, 33],
        ],
        dtype=np.float32,
    )
    norm = np.clip(depth_m / max(max_depth, 1e-6), 0.0, 1.0)
    channels = [np.interp(norm, anchors, colors[:, idx]) for idx in range(3)]
    rgb = np.stack(channels, axis=2).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def draw_pose_overlay(
    draw: ImageDraw.ImageDraw,
    pose: Pose,
    bounds: RenderBounds,
    panel_size: tuple[int, int],
    resolution: float,
    color: tuple[int, int, int],
    line_width: int = 2,
) -> None:
    panel_w, panel_h = panel_size
    grid_w = int(math.ceil((bounds.max_x - bounds.min_x) / resolution)) + 1
    grid_h = int(math.ceil((bounds.max_y - bounds.min_y) / resolution)) + 1
    if grid_w <= 1 or grid_h <= 1:
        return

    map_x = int(round((pose.x - bounds.min_x) / resolution))
    map_y = int(round((bounds.max_y - pose.y) / resolution))
    x = map_x / max(grid_w - 1, 1) * (panel_w - 1)
    y = map_y / max(grid_h - 1, 1) * (panel_h - 1)
    arrow_len = max(32.0, line_width * 10.0, max(panel_w, panel_h) * 0.055)
    forward_x = math.cos(pose.yaw)
    forward_y = -math.sin(pose.yaw)
    side_x = -forward_y
    side_y = forward_x
    tip_distance = arrow_len * 0.60

    tip_x = x + forward_x * tip_distance
    tip_y = y + forward_y * tip_distance
    half_width = arrow_len * 0.38
    wings_back = arrow_len * 0.30
    notch_forward = arrow_len * 0.20

    left_wing_x = x - forward_x * wings_back - side_x * half_width
    left_wing_y = y - forward_y * wings_back - side_y * half_width
    notch_x = x - forward_x * (wings_back - notch_forward)
    notch_y = y - forward_y * (wings_back - notch_forward)
    right_wing_x = x - forward_x * wings_back + side_x * half_width
    right_wing_y = y - forward_y * wings_back + side_y * half_width
    draw.polygon(
        [
            (tip_x, tip_y),
            (left_wing_x, left_wing_y),
            (notch_x, notch_y),
            (right_wing_x, right_wing_y),
        ],
        fill=color,
    )


def render_points_panel(
    points: np.ndarray,
    pose: Pose,
    bounds: RenderBounds,
    resolution: float,
    panel_size: tuple[int, int],
    point_color: tuple[int, int, int],
    background: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    panel = Image.new("RGB", panel_size, background)
    draw = ImageDraw.Draw(panel)
    panel_w, panel_h = panel_size
    grid_w = int(math.ceil((bounds.max_x - bounds.min_x) / resolution)) + 1
    grid_h = int(math.ceil((bounds.max_y - bounds.min_y) / resolution)) + 1

    for frac in (0.25, 0.5, 0.75):
        x = int(panel_w * frac)
        y = int(panel_h * frac)
        draw.line((x, 0, x, panel_h), fill=(230, 230, 230), width=1)
        draw.line((0, y, panel_w, y), fill=(230, 230, 230), width=1)

    if len(points):
        px = np.rint((points[:, 0] - bounds.min_x) / resolution).astype(np.int32)
        py = np.rint((bounds.max_y - points[:, 1]) / resolution).astype(np.int32)
        valid = (px >= 0) & (px < grid_w) & (py >= 0) & (py < grid_h)
        for gx, gy in zip(px[valid], py[valid]):
            x = gx / max(grid_w - 1, 1) * (panel_w - 1)
            y = gy / max(grid_h - 1, 1) * (panel_h - 1)
            draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=point_color)

    draw_pose_overlay(draw, pose, bounds=bounds, panel_size=panel_size, resolution=resolution, color=(38, 136, 255), line_width=3)
    return panel


def render_map_panel(
    occupancy: np.ndarray,
    bounds: RenderBounds,
    resolution: float,
    panel_size: tuple[int, int],
    pose: Pose,
    overlay_points: np.ndarray | None = None,
) -> Image.Image:
    base = np.where(occupancy, 255, 0).astype(np.uint8)
    image = Image.fromarray(base, mode="L").convert("RGB")
    image = image.resize(panel_size, resample=Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(image)
    panel_w, panel_h = panel_size
    grid_h, grid_w = occupancy.shape

    if overlay_points is not None and len(overlay_points):
        px = np.rint((overlay_points[:, 0] - bounds.min_x) / resolution).astype(np.int32)
        py = np.rint((bounds.max_y - overlay_points[:, 1]) / resolution).astype(np.int32)
        valid = (px >= 0) & (px < grid_w) & (py >= 0) & (py < grid_h)
        for gx, gy in zip(px[valid], py[valid]):
            x = gx / max(grid_w - 1, 1) * (panel_w - 1)
            y = gy / max(grid_h - 1, 1) * (panel_h - 1)
            draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=(220, 32, 32))

    draw_pose_overlay(
        draw,
        pose,
        bounds=bounds,
        panel_size=panel_size,
        resolution=resolution,
        color=(64, 160, 255),
        line_width=3,
    )
    return image


def fit_panel_image(image: Image.Image, panel_size: tuple[int, int], background: tuple[int, int, int]) -> Image.Image:
    fitted = ImageOps.contain(image, panel_size, method=Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", panel_size, background)
    offset = ((panel_size[0] - fitted.width) // 2, (panel_size[1] - fitted.height) // 2)
    canvas.paste(fitted, offset)
    return canvas


def paste_panel(
    canvas: Image.Image,
    image: Image.Image,
    title: str,
    origin: tuple[int, int],
    panel_size: tuple[int, int],
    title_height: int = 28,
) -> None:
    x0, y0 = origin
    draw = ImageDraw.Draw(canvas)
    draw.text((x0, y0), title, fill=(20, 20, 20))
    canvas.paste(image, (x0, y0 + title_height))
    border = (x0, y0 + title_height, x0 + panel_size[0] - 1, y0 + title_height + panel_size[1] - 1)
    draw.rectangle(border, outline=(180, 180, 180), width=1)


def render_info_panel(
    frame_index: int,
    frame_pose: FramePose,
    occupancy: np.ndarray,
    depth_m: np.ndarray,
    current_points: np.ndarray,
    config: TopdownConfig,
    panel_size: tuple[int, int],
) -> Image.Image:
    panel = Image.new("RGB", panel_size, (248, 241, 224))
    draw = ImageDraw.Draw(panel)
    pose = frame_pose.pose
    info_text = (
        f"Step: {frame_index}\n"
        f"low_idx: {frame_pose.low_idx}\n"
        f"action: {frame_pose.action}\n"
        f"image: {frame_pose.image_name}\n\n"
        f"Pose:\n"
        f"  x={pose.x:.2f} m\n"
        f"  y={pose.y:.2f} m\n"
        f"  yaw={math.degrees(pose.yaw):.1f} deg\n"
        f"  pitch={math.degrees(pose.pitch):.1f} deg\n\n"
        f"Map:\n"
        f"  occupied={int(np.sum(occupancy))}\n"
        f"  resolution={config.resolution:.3f} m/px\n"
        f"  threshold={config.occupancy_threshold:.2f}\n\n"
        f"Current Frame:\n"
        f"  points={len(current_points)}\n"
        f"  depth=[{float(np.min(depth_m)):.2f}, {float(np.max(depth_m)):.2f}] m\n\n"
        f"Config:\n"
        f"  sample_stride={config.sample_stride}\n"
        f"  height=[{config.min_height:.2f}, {config.max_height:.2f}] m\n"
        f"  min_depth={config.min_depth:.1f} m\n"
        f"  max_depth={config.max_depth:.1f} m\n"
        f"  frame_policy={config.frame_policy}"
    )
    draw.multiline_text((14, 14), info_text, fill=(32, 32, 32), spacing=4)
    return panel


def save_step_grid_visualizations(
    trial_dir: Path,
    frame_poses: list[FramePose],
    frame_point_chunks: list[np.ndarray],
    bounds: RenderBounds,
    config: TopdownConfig,
    output_dir: Path,
) -> Path:
    step_dir = output_dir / f"{trial_dir.name}_steps"
    step_dir.mkdir(parents=True, exist_ok=True)

    panel_size = (560, 360)
    title_height = 28
    gap_x = 24
    gap_y = 28
    margin = 24
    canvas_size = (
        margin * 2 + panel_size[0] * 3 + gap_x * 2,
        margin * 2 + (panel_size[1] + title_height) * 2 + gap_y,
    )

    counts = build_count_map(bounds=bounds, resolution=config.resolution)
    for step_index, (frame_pose, current_points) in enumerate(zip(frame_poses, frame_point_chunks)):
        add_points_to_count_map(counts, current_points, bounds=bounds, resolution=config.resolution)
        occupancy = render_occupancy_map(counts, config)

        rgb = load_rgb_image(trial_dir / config.rgb_subdir / frame_pose.image_name)
        depth_m = load_depth_image(trial_dir / config.depth_subdir / frame_pose.image_name, config)

        rgb_panel = fit_panel_image(rgb, panel_size=panel_size, background=(255, 255, 255))
        depth_panel = fit_panel_image(
            depth_to_color_image(depth_m, config.max_depth),
            panel_size=panel_size,
            background=(255, 255, 255),
        )
        point_panel = render_points_panel(
            current_points,
            pose=frame_pose.pose,
            bounds=bounds,
            resolution=config.resolution,
            panel_size=panel_size,
            point_color=(27, 122, 156),
        )
        cumulative_panel = render_map_panel(
            occupancy,
            bounds=bounds,
            resolution=config.resolution,
            panel_size=panel_size,
            pose=frame_pose.pose,
        )
        overlay_panel = render_map_panel(
            occupancy,
            bounds=bounds,
            resolution=config.resolution,
            panel_size=panel_size,
            pose=frame_pose.pose,
            overlay_points=current_points,
        )
        info_panel = render_info_panel(
            step_index,
            frame_pose=frame_pose,
            occupancy=occupancy,
            depth_m=depth_m,
            current_points=current_points,
            config=config,
            panel_size=panel_size,
        )

        canvas = Image.new("RGB", canvas_size, (250, 250, 250))
        top_y = margin
        bottom_y = margin + title_height + panel_size[1] + gap_y
        x_positions = [
            margin,
            margin + panel_size[0] + gap_x,
            margin + (panel_size[0] + gap_x) * 2,
        ]

        paste_panel(canvas, rgb_panel, f"Step {step_index}: RGB Image ({frame_pose.action})", (x_positions[0], top_y), panel_size, title_height=title_height)
        paste_panel(
            canvas,
            depth_panel,
            f"Depth (m) [{float(np.min(depth_m)):.2f}, {float(np.max(depth_m)):.2f}]",
            (x_positions[1], top_y),
            panel_size,
            title_height=title_height,
        )
        paste_panel(canvas, point_panel, "Current Frame Point Cloud", (x_positions[2], top_y), panel_size, title_height=title_height)
        paste_panel(
            canvas,
            cumulative_panel,
            f"Cumulative Map (Occupied: {int(np.sum(occupancy))})",
            (x_positions[0], bottom_y),
            panel_size,
            title_height=title_height,
        )
        paste_panel(canvas, overlay_panel, "Map with Current Points", (x_positions[1], bottom_y), panel_size, title_height=title_height)
        paste_panel(canvas, info_panel, "Info", (x_positions[2], bottom_y), panel_size, title_height=title_height)

        canvas.save(step_dir / f"step_{step_index:04d}.jpg", quality=92)

    return step_dir


def generate_topdown_maps(
    trial_dir: Path,
    traj: dict,
    config: TopdownConfig,
    trial_rel_dir: Path | None = None,
) -> dict[int, Path]:
    plan = traj.get("plan")
    if not isinstance(plan, dict) or not isinstance(plan.get("low_actions"), list):
        raise ValueError("plan.low_actions is missing")

    frame_poses = collect_frame_poses(traj, config)
    low_action_start_poses = collect_low_action_start_poses(traj, config.camera_y_offset)
    low_action_end_poses = collect_low_action_poses(traj, config.camera_y_offset)
    points, point_chunks = accumulate_world_points(trial_dir, frame_poses, config)
    bounds = compute_bounds(points, low_action_end_poses, padding=config.padding, square=config.square_bounds)

    chunks_by_low_idx: dict[int, list[np.ndarray]] = defaultdict(list)
    for frame_pose, chunk in zip(frame_poses, point_chunks):
        chunks_by_low_idx[frame_pose.low_idx].append(chunk)

    if config.output_root is not None:
        relative_dir = trial_rel_dir if trial_rel_dir is not None else Path(trial_dir.name)
        output_dir = config.output_root / relative_dir / config.output_subdir
    else:
        output_dir = trial_dir / config.output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)

    counts = build_count_map(bounds=bounds, resolution=config.resolution)
    saved_paths: dict[int, Path] = {}
    low_actions: list[dict] = plan["low_actions"]
    for low_idx in range(len(low_actions)):
        for chunk in chunks_by_low_idx.get(low_idx, []):
            add_points_to_count_map(counts, chunk, bounds=bounds, resolution=config.resolution)

        occupancy = render_occupancy_map(counts, config)
        output_path = output_dir / f"low_{low_idx:04d}.png"
        render_debug_map(occupancy, pose=low_action_start_poses[low_idx], bounds=bounds, config=config).save(output_path)
        saved_paths[low_idx] = output_path

    if config.save_step_grids and frame_poses:
        save_step_grid_visualizations(
            trial_dir=trial_dir,
            frame_poses=frame_poses,
            frame_point_chunks=point_chunks,
            bounds=bounds,
            config=config,
            output_dir=output_dir,
        )

    return saved_paths
