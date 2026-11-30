import json
import math
from functools import lru_cache

import cv2
import numpy as np


class Camera:
    def __init__(self, calibration, pitch_deg, roll_deg):
        if not all(map(math.isfinite, (pitch_deg, roll_deg))):
            raise ValueError("pitch and roll must be finite")
        self.pitch = math.radians(pitch_deg)
        self.roll = math.radians(roll_deg)
        self.calibration = None
        if calibration is not None:
            data = json.loads(calibration.read_text())
            width, height, fx, fy, cx, cy = (
                float(data[key]) for key in ("width", "height", "fx", "fy", "cx", "cy")
            )
            distortion = np.asarray(data.get("distortion", [0] * 5), dtype=float)
            if (not all(map(math.isfinite, (width, height, fx, fy, cx, cy)))
                    or min(width, height, fx, fy) <= 0
                    or distortion.shape not in ((4,), (5,), (8,), (12,), (14,))
                    or not np.isfinite(distortion).all()):
                raise ValueError("expected valid dimensions, focal lengths and distortion")
            self.calibration = width, height, fx, fy, cx, cy, distortion

    @lru_cache(maxsize=2)
    def for_size(self, width, height):
        if self.calibration is None:
            return None, None
        native_width, native_height, fx, fy, cx, cy, distortion = self.calibration
        sx, sy = width / native_width, height / native_height
        intrinsics = fx * sx, fy * sy, (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5
        if not np.any(distortion):
            return intrinsics, None
        fx, fy, cx, cy = intrinsics
        matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        maps = cv2.initUndistortRectifyMap(
            matrix, distortion, None, matrix, (width, height), cv2.CV_32FC1
        )
        return intrinsics, maps

    def position(self, x_px, y_px, depth_m, intrinsics):
        fx, fy, cx, cy = intrinsics
        x = (x_px - cx) * depth_m / fx
        y = (y_px - cy) * depth_m / fy
        right = math.cos(self.roll) * x - math.sin(self.roll) * y
        down = math.sin(self.roll) * x + math.cos(self.roll) * y
        forward = math.cos(self.pitch) * depth_m - math.sin(self.pitch) * down
        return {
            "range_m": math.hypot(right, forward),
            "azimuth_deg": math.degrees(math.atan2(right, forward)),
            "method": "monocular_depth",
        }


def keypoint(landmarks, index, width, height):
    point = landmarks[index]
    if (min(point.visibility, point.presence) < 0.5
            or not (0 <= point.x < 1 and 0 <= point.y < 1)):
        return None
    return np.array([point.x * width, point.y * height])


def torso_pixels(landmarks, mask):
    height, width = mask.shape
    left, right = (keypoint(landmarks, i, width, height) for i in (11, 12))
    if left is None or right is None:
        return None
    shoulders = (left + right) / 2
    shoulder_width = np.linalg.norm(left - right)
    left_hip, right_hip = (keypoint(landmarks, i, width, height) for i in (23, 24))
    if left_hip is not None and right_hip is not None:
        hips = (left_hip + right_hip) / 2
        center = shoulders + 0.3 * (hips - shoulders)
    else:
        center = shoulders + [0, 0.3 * shoulder_width]

    x, y = np.rint(center).astype(int)
    radius = max(2, round(0.2 * shoulder_width))
    x0, x1 = max(0, x - radius), min(width, x + radius + 1)
    y0, y1 = max(0, y - radius), min(height, y + radius + 1)
    ys, xs = np.nonzero(mask[y0:y1, x0:x1])
    return (ys + y0, xs + x0) if len(xs) >= 9 else None


def bounding_box(mask, maps):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    if maps is not None:
        height, width = mask.shape
        xs, ys = maps[0][ys, xs], maps[1][ys, xs]
        valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
        xs, ys = xs[valid], ys[valid]
        if not len(xs):
            return None
    return [math.floor(xs.min()), math.floor(ys.min()),
            math.floor(xs.max()) + 1, math.floor(ys.max()) + 1]


class Estimator:
    def __init__(self, pose_path, depth_model, camera, max_persons):
        import mediapipe as mp
        from depth_pro_2 import create_model_and_transforms

        self.mp = mp
        self.camera = camera
        self.depth, self.transform = create_model_and_transforms(depth_model)
        vision = mp.tasks.vision
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(pose_path)),
            num_poses=max_persons,
            output_segmentation_masks=True,
        ))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.pose.close()

    def __call__(self, image):
        # Both models see the same RGB pixels. Keep the maps for source-image boxes.
        rgb = np.array(image)
        height, width = rgb.shape[:2]
        intrinsics, maps = self.camera.for_size(width, height)
        if maps is not None:
            rgb = cv2.remap(rgb, *maps, interpolation=cv2.INTER_LINEAR)
        result = self.pose.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))

        persons, samples = [], []
        for landmarks, segment in zip(result.pose_landmarks, result.segmentation_masks or []):
            mask = segment.numpy_view().reshape(height, width) >= 0.5
            person = {"bbox_px": bounding_box(mask, maps), "score": None, "position": None}
            persons.append(person)
            pixels = torso_pixels(landmarks, mask)
            if pixels is not None:
                samples.append((person, pixels))
        if not samples:
            return persons

        estimate = self.depth.infer(self.transform(rgb), f_px=intrinsics[0] if intrinsics else None)
        depth = estimate["depth"].detach().float().cpu().numpy().reshape(height, width)
        if intrinsics is None:
            focal = float(estimate["focallength_px"].item())
            if not math.isfinite(focal) or focal <= 0:
                return persons
            intrinsics = focal, focal, (width - 1) / 2, (height - 1) / 2
        for person, (ys, xs) in samples:
            values = depth[ys, xs]
            valid = np.isfinite(values) & (values > 0)
            if np.count_nonzero(valid) >= 9:
                person["position"] = self.camera.position(
                    np.median(xs[valid]), np.median(ys[valid]), np.median(values[valid]), intrinsics
                )
        return persons
