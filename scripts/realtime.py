import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import argparse
import threading
import queue
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm

import cv2
import numpy as np
import onnx
import onnxruntime


MAX_NUM_CLASSES = 200
rds = np.random.RandomState(seed=526)
COLORS = [((rds.random((3,)) * 0.6 + 0.3) * 255).astype(np.uint8).tolist() for _ in range(MAX_NUM_CLASSES)]


def letterbox_4_3(image: np.ndarray, target_hw: Tuple[int, int]):
    """
    image: (H, W, C)
    target_hw: (H, W) = (576, 768) など（4:3）
    
    return:
        padded_image
        scale
        pad (x_pad, y_pad)
    """
    h, w = image.shape[:2]
    target_h, target_w = target_hw

    # スケール（アスペクト維持）
    scale = min(target_w / w, target_h / h)

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # パディング量
    pad_w = target_w - new_w
    pad_h = target_h - new_h

    pad_left = pad_w // 2
    pad_top = pad_h // 2

    padded = np.zeros((target_h, target_w, 3), dtype=image.dtype)
    padded[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized

    return padded, scale, (pad_left, pad_top)


def fast_grid_crop_custom_np(image: np.ndarray, crop_params: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """
    crop_params: [N, 4] -> [x_min, y_min, x_max, y_max]
    target_size: (width, height)
    """
    def crop_and_resize(box):
        x_min, y_min, x_max, y_max = map(int, box)
        cropped = image[y_min:y_max, x_min:x_max]
        if cropped.size == 0:
            return np.zeros((target_size[1], target_size[0], 3), dtype=image.dtype)
        return cv2.resize(cropped, target_size, interpolation=cv2.INTER_LINEAR)

    with ThreadPoolExecutor() as executor:
        crops = list(executor.map(crop_and_resize, crop_params))

    return np.array(crops)


def fast_process_image_np(image: np.ndarray, input_size: Tuple[int, int, int], crop_params: np.ndarray) -> np.ndarray:
    """
    input_size: (height, width, channels)
    return: (N+1, H, W, C)
    """
    target_size = (input_size[1], input_size[0])  # (width, height)
    crops = fast_grid_crop_custom_np(image, crop_params, target_size)
    original_resized = cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)
    resized_crops = np.concatenate([crops, original_resized[None, ...]], axis=0)
    return resized_crops


def _get_scale_and_shift(box: List[int], base_image_size: List[int]):
    # box = [x_min, y_min, x_max, y_max]
    crop_height = box[3] - box[1]
    crop_width = box[2] - box[0]
    y_scale = crop_height / base_image_size[0]
    x_scale = crop_width / base_image_size[1]
    y_shift = box[1] / base_image_size[0]
    x_shift = box[0] / base_image_size[1]

    scale = [x_scale, y_scale, x_scale, y_scale, 1.0, 1.0]
    shift = [x_shift, y_shift, x_shift, y_shift, 0.0, 0.0]
    return scale, shift


def iou_np(a, b, a_area, b_area):
    abx_mn = np.maximum(a[0], b[:, 0])
    aby_mn = np.maximum(a[1], b[:, 1])
    abx_mx = np.minimum(a[2], b[:, 2])
    aby_mx = np.minimum(a[3], b[:, 3])
    w = np.maximum(0, abx_mx - abx_mn + 1)
    h = np.maximum(0, aby_mx - aby_mn + 1)
    intersect = w * h
    return intersect / (a_area + b_area - intersect + 1e-12)


def NMS(pred, th_iou=0.5, delta=2000):
    if pred.size == 0:
        return np.zeros((0, 6), dtype=np.float32)

    bboxes = pred[..., :4]
    scores = pred[..., 4]
    labels = pred[..., 5]

    areas = (bboxes[:, 2] - bboxes[:, 0] + 1) * (bboxes[:, 3] - bboxes[:, 1] + 1)

    shift = delta * labels.astype(np.float32)
    before_nms = bboxes + shift[:, np.newaxis]
    sort_index = np.argsort(-scores)
    final_index = []

    while len(sort_index) > 0:
        best_idx = sort_index[0]
        final_index.append(best_idx)
        if len(sort_index) == 1:
            break

        ind_list = sort_index[1:]
        iou = iou_np(before_nms[best_idx], before_nms[ind_list], areas[best_idx], areas[ind_list])
        sort_index = sort_index[1:][iou < th_iou]

    final_bboxes = bboxes[final_index]
    detections = np.concatenate(
        [
            final_bboxes.astype(np.float32),
            scores[final_index, np.newaxis].astype(np.float32),
            labels[final_index, np.newaxis].astype(np.float32),
        ],
        axis=-1,
    )
    return detections


def draw_bboxes_cv2(
    image_bgr: np.ndarray,
    bboxes: np.ndarray,
    labels: np.ndarray,
    scores: Optional[np.ndarray],
    category_id_to_name: Dict[int, str],
    score_threshold: float = 0.1,
) -> np.ndarray:
    """
    bboxは正規化済み [0,1] を想定
    """
    out = image_bgr.copy()
    h, w = out.shape[:2]

    if bboxes is None or len(bboxes) == 0:
        return out

    for i in range(len(bboxes)):
        score = scores[i] if scores is not None else None
        if score is not None and score < score_threshold:
            continue

        x_min, y_min, x_max, y_max = bboxes[i]
        label = int(labels[i])

        x_min = int(np.clip(x_min * w, 0, w - 1))
        x_max = int(np.clip(x_max * w, 0, w - 1))
        y_min = int(np.clip(y_min * h, 0, h - 1))
        y_max = int(np.clip(y_max * h, 0, h - 1))

        if x_max <= x_min or y_max <= y_min:
            continue

        color = COLORS[label % len(COLORS)]
        color = (int(color[2]), int(color[1]), int(color[0]))  # RGB -> BGR

        cv2.rectangle(out, (x_min, y_min), (x_max, y_max), color, 2)

        class_name = category_id_to_name.get(label, str(label))
        text = class_name if score is None else f"{class_name}: {score * 100:.1f}%"

        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        text_y1 = max(0, y_min - th - baseline - 4)
        text_y2 = y_min
        text_x2 = min(w - 1, x_min + tw + 4)

        cv2.rectangle(out, (x_min, text_y1), (text_x2, text_y2), color, -1)
        cv2.putText(
            out, text, (x_min + 2, y_min - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
        )

    return out


def create_sessions(det_model_path: str, depth_model_path: str, use_cuda: bool = True):
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if use_cuda else ['CPUExecutionProvider']

    sess_options = onnxruntime.SessionOptions()
    sess_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess_det = onnxruntime.InferenceSession(det_model_path, sess_options=sess_options, providers=providers)
    sess_depth = onnxruntime.InferenceSession(depth_model_path, sess_options=sess_options, providers=providers)

    onnx.checker.check_model(onnx.load(det_model_path))
    onnx.checker.check_model(onnx.load(depth_model_path))

    return sess_det, sess_depth


# def preprocess_frame(
#     frame: np.ndarray,
#     frame_index: int,
#     crop_params: np.ndarray,
#     det_input_hw: Tuple[int, int],
#     depth_input_hw: Tuple[int, int],
# ):
#     height, width = frame.shape[:2]
#     base_image_size = [height, width]

#     scale_list = []
#     shift_list = []
#     for box in crop_params:
#         sca, shif = _get_scale_and_shift(box.tolist(), base_image_size)
#         scale_list.append(sca)
#         shift_list.append(shif)

#     scale_list.append([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
#     shift_list.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

#     scale_list = np.array(scale_list, dtype=np.float32)
#     shift_list = np.array(shift_list, dtype=np.float32)

#     x = fast_process_image_np(
#         frame,
#         input_size=(det_input_hw[0], det_input_hw[1], 3),
#         crop_params=crop_params
#     )
#     x = x[..., ::-1].transpose((0, 3, 1, 2)).astype(np.float32) / 255.0

#     depth_input = np.stack([cv2.resize(frame, (depth_input_hw[1], depth_input_hw[0]), interpolation=cv2.INTER_LINEAR)])
#     depth_input = depth_input[..., ::-1].transpose((0, 3, 1, 2)).astype(np.float32) / 255.0

#     return {
#         "frame_index": frame_index,
#         "frame": frame,
#         "x_det": x,
#         "x_depth": depth_input,
#         "scale_list": scale_list,
#         "shift_list": shift_list,
#     }


def preprocess_frame(
    frame: np.ndarray,
    frame_index: int,
    crop_params: np.ndarray,
    det_input_hw: Tuple[int, int],
    depth_input_hw: Tuple[int, int],
    infer_mode: str,
):
    height, width = frame.shape[:2]
    base_image_size = [height, width]

    det_meta = {
        "infer_mode": infer_mode,
        "crop_scales": None,
        "crop_shifts": None,
        "letterbox": None,
    }

    if infer_mode == "crop":
        scale_list = []
        shift_list = []

        for box in crop_params:
            sca, shif = _get_scale_and_shift(box.tolist(), base_image_size)
            scale_list.append(sca)
            shift_list.append(shif)

        # full image branch
        scale_list.append([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        shift_list.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        scale_list = np.array(scale_list, dtype=np.float32)
        shift_list = np.array(shift_list, dtype=np.float32)

        x = fast_process_image_np(
            frame,
            input_size=(det_input_hw[0], det_input_hw[1], 3),
            crop_params=crop_params
        )

        det_meta["crop_scales"] = scale_list
        det_meta["crop_shifts"] = shift_list

    elif infer_mode == "resize_only":
        padded, letterbox_meta = letterbox_image(
            frame,
            (det_input_hw[0], det_input_hw[1])  # (H, W)
        )
        x = padded[None, ...]
        det_meta["letterbox"] = letterbox_meta

    else:
        raise ValueError(f"Unsupported infer_mode: {infer_mode}")

    x = x[..., ::-1].transpose((0, 3, 1, 2)).astype(np.float32) / 255.0

    depth_input = np.stack([cv2.resize(frame, (depth_input_hw[1], depth_input_hw[0]), interpolation=cv2.INTER_LINEAR)])
    depth_input = depth_input[..., ::-1].transpose((0, 3, 1, 2)).astype(np.float32) / 255.0

    return {
        "frame_index": frame_index,
        "frame": frame,
        "x_det": x,
        "x_depth": depth_input,
        "det_meta": det_meta,
    }


# def postprocess_detection(
#     output_onnx: np.ndarray,
#     scale_list: np.ndarray,
#     shift_list: np.ndarray,
#     ignore_labels: List[int],
#     conf_thres: float,
# ):
#     output = []
#     num_crop_outputs = len(scale_list) - 1

#     for batch in range(num_crop_outputs):
#         detection = output_onnx[batch].copy()
#         mask = np.isin(detection[..., 5], ignore_labels)
#         detection[..., 4] = np.where(mask, 0.0, detection[..., 4])

#         detection = detection[detection[:, 4] > conf_thres]
#         if detection.size == 0:
#             continue

#         detection = detection / np.array([768, 576, 768, 576, 1, 1], dtype=np.float32)
#         detection *= scale_list[batch]
#         detection += shift_list[batch]
#         output.extend(detection)

#     detection = output_onnx[num_crop_outputs].copy()
#     detection = detection[detection[:, 4] > conf_thres]
#     if detection.size > 0:
#         detection = detection / np.array([768, 576, 768, 576, 1, 1], dtype=np.float32)
#         output.extend(detection)

#     if len(output) == 0:
#         return (
#             np.zeros((0, 4), dtype=np.float32),
#             np.zeros((0,), dtype=np.float32),
#             np.zeros((0,), dtype=np.int32),
#         )

#     output = NMS(np.reshape(np.array(output, dtype=np.float32), (-1, 6)))
#     bbox = output[:, :4]
#     score = output[:, 4]
#     label = output[:, 5].astype(np.int32)
#     return bbox, score, label

def postprocess_detection(
    output_onnx: np.ndarray,
    det_meta: dict,
    ignore_labels: List[int],
    conf_thres: float,
    det_input_hw: Tuple[int, int],
):
    output = []
    det_h, det_w = det_input_hw
    norm = np.array([det_w, det_h, det_w, det_h, 1, 1], dtype=np.float32)

    infer_mode = det_meta["infer_mode"]

    if infer_mode == "crop":
        scale_list = det_meta["crop_scales"]
        shift_list = det_meta["crop_shifts"]

        num_outputs = len(scale_list)
        for batch in range(num_outputs):
            detection = output_onnx[batch].copy()

            mask = np.isin(detection[..., 5], ignore_labels)
            detection[..., 4] = np.where(mask, 0.0, detection[..., 4])

            detection = detection[detection[:, 4] > conf_thres]
            if detection.size == 0:
                continue

            detection = detection / norm
            detection *= scale_list[batch]
            detection += shift_list[batch]
            output.extend(detection)

    elif infer_mode == "resize_only":
        letterbox = det_meta["letterbox"]

        scale = float(letterbox["scale"])
        pad_left = float(letterbox["pad_left"])
        pad_top = float(letterbox["pad_top"])
        orig_w = float(letterbox["orig_w"])
        orig_h = float(letterbox["orig_h"])

        detection = output_onnx[0].copy()

        mask = np.isin(detection[..., 5], ignore_labels)
        detection[..., 4] = np.where(mask, 0.0, detection[..., 4])

        detection = detection[detection[:, 4] > conf_thres]
        if detection.size > 0:
            # まず model input 上の pixel 座標へ
            detection = detection / norm
            detection[:, [0, 2]] *= det_w
            detection[:, [1, 3]] *= det_h

            # padding を外す
            detection[:, [0, 2]] -= pad_left
            detection[:, [1, 3]] -= pad_top

            # 元画像座標へ
            detection[:, [0, 2]] /= scale
            detection[:, [1, 3]] /= scale

            # 範囲クリップ
            detection[:, [0, 2]] = np.clip(detection[:, [0, 2]], 0, orig_w)
            detection[:, [1, 3]] = np.clip(detection[:, [1, 3]], 0, orig_h)

            # draw_bboxes_cv2 用に元画像正規化へ
            detection[:, [0, 2]] /= orig_w
            detection[:, [1, 3]] /= orig_h

            output.extend(detection)

    else:
        raise ValueError(f"Unsupported infer_mode: {infer_mode}")

    if len(output) == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
        )

    output = NMS(np.reshape(np.array(output, dtype=np.float32), (-1, 6)))
    bbox = output[:, :4]
    score = output[:, 4]
    label = output[:, 5].astype(np.int32)
    return bbox, score, label


def letterbox_image(image: np.ndarray, target_hw: Tuple[int, int]):
    """
    Returns:
        padded_image: (target_h, target_w, 3)
        meta: {
            "scale": float,
            "pad_left": int,
            "pad_top": int,
            "new_w": int,
            "new_h": int,
            "target_w": int,
            "target_h": int,
            "orig_w": int,
            "orig_h": int,
        }
    """
    orig_h, orig_w = image.shape[:2]
    target_h, target_w = target_hw

    scale = min(target_w / orig_w, target_h / orig_h)

    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w = target_w - new_w
    pad_h = target_h - new_h

    pad_left = pad_w // 2
    pad_top = pad_h // 2

    padded = np.zeros((target_h, target_w, 3), dtype=image.dtype)
    padded[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized

    meta = {
        "scale": scale,
        "pad_left": pad_left,
        "pad_top": pad_top,
        "new_w": new_w,
        "new_h": new_h,
        "target_w": target_w,
        "target_h": target_h,
        "orig_w": orig_w,
        "orig_h": orig_h,
    }
    return padded, meta

def infer_one(
    sess_det,
    sess_depth,
    det_input_name: str,
    depth_input_name: str,
    sample: dict,
    ignore_labels: List[int],
    conf_thres: float,
    det_input_hw: Tuple[int, int],
):
    t0 = time.perf_counter()
    output_onnx = sess_det.run(None, {det_input_name: sample["x_det"]})[0]
    t1 = time.perf_counter()

    t2 = time.perf_counter()

    bbox, score, label = postprocess_detection(
        output_onnx=output_onnx,
        det_meta=sample["det_meta"],
        ignore_labels=ignore_labels,
        conf_thres=conf_thres,
        det_input_hw=det_input_hw,
    )
    t3 = time.perf_counter()

    return {
        "frame_index": sample["frame_index"],
        "frame": sample["frame"],
        "bbox": bbox,
        "score": score,
        "label": label,
        "t_detect": t1 - t0,
        "t_depth": t2 - t1,
        "t_post": t3 - t2,
        "depth_image": None,
    }


# def producer_worker(
#     cap: cv2.VideoCapture,
#     crop_params: np.ndarray,
#     det_input_hw: Tuple[int, int],
#     depth_input_hw: Tuple[int, int],
#     out_queue: queue.Queue,
# ):
#     frame_index = 0
#     try:
#         while True:
#             ret, frame = cap.read()
#             if not ret:
#                 break

#             sample = preprocess_frame(
#                 frame=frame,
#                 frame_index=frame_index,
#                 crop_params=crop_params,
#                 det_input_hw=det_input_hw,
#                 depth_input_hw=depth_input_hw,
#             )
#             out_queue.put(sample)
#             frame_index += 1
#     finally:
#         out_queue.put(None)


def producer_worker(
    cap: cv2.VideoCapture,
    crop_params: np.ndarray,
    det_input_hw: Tuple[int, int],
    depth_input_hw: Tuple[int, int],
    infer_mode: str,
    out_queue: queue.Queue,
):
    frame_index = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            sample = preprocess_frame(
                frame=frame,
                frame_index=frame_index,
                crop_params=crop_params,
                det_input_hw=det_input_hw,
                depth_input_hw=depth_input_hw,
                infer_mode=infer_mode,
            )
            out_queue.put(sample)
            frame_index += 1
    finally:
        out_queue.put(None)


def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


def can_use_display() -> bool:
    display = os.environ.get("DISPLAY", "")
    return bool(display) and os.path.exists("/tmp/.X11-unix")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", type=str, required=True, help="入力AVIファイル")
    parser.add_argument("--det_model", type=str, required=True, help="Detection ONNX model path")
    parser.add_argument("--depth_model", type=str, required=True, help="Depth ONNX model path")
    parser.add_argument("--output_mode", type=str, choices=["display", "save"], default="display")
    parser.add_argument("--output_video", type=str, default="./output/output_det.avi", help="output_mode=save の保存動画パス")
    parser.add_argument("--use_cuda", action="store_true", help="CUDAExecutionProvider を使う")
    parser.add_argument("--conf_thres", type=float, default=0.05)
    parser.add_argument("--score_thres_vis", type=float, default=0.1)
    parser.add_argument("--queue_size", type=int, default=12, help="先読みキューサイズ")
    parser.add_argument("--display_fps", type=float, default=0.0, help="0なら動画元FPS準拠。任意FPSで再生したい場合に指定")
    parser.add_argument(
        "--infer_mode",
        type=str,
        choices=["crop", "resize_only"],
        default="resize_only",
        help="crop: 切り抜き複数枚+全体画像 / resize_only: 元画像1枚をリサイズして推論",
    )
    args = parser.parse_args()
    # 600x450
    crop_params = np.array([
        # [0, 200, 800, 800],
        [200, 200, 800, 650],
        # [400, 200, 1200, 800],
        [660, 200, 1260, 650],
        # [800, 200, 1600, 800],
        [1120, 200, 1720, 650],
    ], dtype=np.int32)

    class_id_to_name = {
        0: "car",
        1: "person",
        2: "biker",
        3: "traffic_light_blue",
        4: "traffic_light_yellow",
        5: "traffic_light_red",
        6: "traffic_light_unknown",
        7: "crosswalk",
        8: "stop_line",
        9: "stop_sign",
        10: "stop_mark",
    }
    ignore_labels = []

    if args.output_mode == "display" and not can_use_display():
        print("[WARN] DISPLAY is not available. Fallback to save mode.")
        args.output_mode = "save"

    video_path = args.video_path
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print("=== Video info ===")
    print("path        :", video_path)
    print("frame_count :", frame_count)
    print("fps         :", src_fps)
    print("size        :", (width, height))

    print("infer_mode  :", args.infer_mode)

    sess_det, sess_depth = create_sessions(
        det_model_path=args.det_model,
        depth_model_path=args.depth_model,
        use_cuda=args.use_cuda,
    )

    det_input_name = sess_det.get_inputs()[0].name
    det_input_shape = sess_det.get_inputs()[0].shape
    det_output_name = sess_det.get_outputs()[0].name

    depth_input_name = sess_depth.get_inputs()[0].name
    depth_input_shape = sess_depth.get_inputs()[0].shape
    depth_output_name = sess_depth.get_outputs()[0].name

    print("=== Detection model ===")
    print("Input name  :", det_input_name)
    print("Input shape :", det_input_shape)
    print("Output name :", det_output_name)

    print("=== Depth model ===")
    print("Input name  :", depth_input_name)
    print("Input shape :", depth_input_shape)
    print("Output name :", depth_output_name)

    det_input_hw = (576, 768)   # H, W
    depth_input_hw = (192, 640) # H, W

    writer = None
    if args.output_mode == "save":
        output_video = args.output_video
        ensure_dir(str(Path(output_video).parent))
        out_fps = src_fps if src_fps > 0 else 20.0
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(output_video, fourcc, out_fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter: {output_video}")
        print("output_video:", output_video)

    q_in = queue.Queue(maxsize=args.queue_size)
    # producer = threading.Thread(
    #     target=producer_worker,
    #     args=(cap, crop_params, det_input_hw, depth_input_hw, q_in),
    #     daemon=True,
    # )
    producer = threading.Thread(
        target=producer_worker,
        args=(cap, crop_params, det_input_hw, depth_input_hw, args.infer_mode, q_in),
        daemon=True,
    )
    producer.start()

    display_fps = args.display_fps if args.display_fps > 0 else (src_fps if src_fps > 0 else 30.0)
    wait_ms = max(1, int(1000.0 / display_fps))

    total_det = 0.0
    total_depth = 0.0
    total_post = 0.0
    count = 0

    with tqdm(total=frame_count if frame_count > 0 else None) as pbar:
        while True:
            sample = q_in.get()
            if sample is None:
                break

            result = infer_one(
                sess_det=sess_det,
                sess_depth=sess_depth,
                det_input_name=det_input_name,
                depth_input_name=depth_input_name,
                sample=sample,
                ignore_labels=ignore_labels,
                conf_thres=args.conf_thres,
                det_input_hw=det_input_hw,
            )
            vis = draw_bboxes_cv2(
                image_bgr=result["frame"],
                bboxes=result["bbox"],
                labels=result["label"],
                scores=result["score"],
                category_id_to_name=class_id_to_name,
                score_threshold=args.score_thres_vis,
            )

            frame_idx = result["frame_index"]
            cv2.putText(
                vis,
                f"frame: {frame_idx}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            if args.output_mode == "display":
                cv2.imshow("AVI detection", vis)
                key = cv2.waitKey(wait_ms) & 0xFF
                if key == ord("q") or key == 27:
                    break
            else:
                writer.write(vis)

            total_det += result["t_detect"]
            total_depth += result["t_depth"]
            total_post += result["t_post"]
            count += 1

            pbar.set_postfix(
                detect=f"{result['t_detect']:.4f}s",
                depth=f"{result['t_depth']:.4f}s",
                post=f"{result['t_post']:.4f}s",
            )
            pbar.update(1)

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    if count > 0:
        print("===== Summary =====")
        print(f"processed frames : {count}")
        print(f"avg detect       : {total_det / count:.4f} s")
        print(f"avg depth        : {total_depth / count:.4f} s")
        print(f"avg postprocess  : {total_post / count:.4f} s")

    print("video inference finish")


if __name__ == "__main__":
    main()
