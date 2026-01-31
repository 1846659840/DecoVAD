import argparse
import json
import os
from pathlib import Path

import cv2


def main():
    args = parse_args()
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    frames_root = out_root / "frames"
    frames_root.mkdir(parents=True, exist_ok=True)

    if args.dataset == "ucf-crime":
        items = build_ucf_index(args.raw_root, frames_root, args)
    else:
        items = build_xd_index(args.raw_root, frames_root, args)

    train = [x for x in items if x["split"] == "train"]
    test = [x for x in items if x["split"] == "test"]

    (out_root / "splits").mkdir(exist_ok=True)
    with open(out_root / "splits" / "train.json", "w", encoding="utf-8") as f:
        json.dump(train, f, ensure_ascii=False, indent=2)
    with open(out_root / "splits" / "test.json", "w", encoding="utf-8") as f:
        json.dump(test, f, ensure_ascii=False, indent=2)

    print(f"Prepared {len(train)} train and {len(test)} test videos")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["ucf-crime", "xd-violence"], required=True)
    parser.add_argument("--raw_root", required=True)
    parser.add_argument("--out_root", required=True)
    parser.add_argument("--train_list", default="")
    parser.add_argument("--test_list", default="")
    parser.add_argument("--annotations", default="")
    return parser.parse_args()


def build_ucf_index(raw_root, frames_root, args):
    raw_root = Path(raw_root)
    video_dir = _find_dir(raw_root, ["videos", "Videos", "video", "Video"])
    train_list = Path(args.train_list) if args.train_list else _find_file(
        raw_root, ["Train_split_AD.txt", "train_list.txt"]
    )
    test_list = Path(args.test_list) if args.test_list else _find_file(
        raw_root, ["Test_split_AD.txt", "test_list.txt"]
    )
    ann_file = Path(args.annotations) if args.annotations else _find_file(
        raw_root,
        ["Temporal_Anomaly_Annotation_for_Testing_Videos.txt", "annotations.txt"],
    )

    train_videos = _read_list(train_list)
    test_videos = _read_list(test_list)
    ann_map = _read_ucf_annotations(ann_file)

    items = []
    for split, names in [("train", train_videos), ("test", test_videos)]:
        for name in names:
            video_path = _resolve_video(video_dir, name)
            frames, fps = extract_frames(video_path, frames_root, name)
            frame_labels, class_id = _build_frame_labels(ann_map, name, fps, len(frames))
            label = 1 if sum(frame_labels) > 0 else 0
            items.append(
                {
                    "video_id": Path(name).stem,
                    "frames": frames,
                    "label": label,
                    "class_id": class_id,
                    "frame_labels": frame_labels,
                    "split": split,
                }
            )
    return items


def build_xd_index(raw_root, frames_root, args):
    raw_root = Path(raw_root)
    video_dir = _find_dir(raw_root, ["videos", "Videos", "video", "Video"])
    train_list = Path(args.train_list) if args.train_list else _find_file(
        raw_root, ["train_list.txt", "train.txt"]
    )
    test_list = Path(args.test_list) if args.test_list else _find_file(
        raw_root, ["test_list.txt", "test.txt"]
    )
    ann_file = Path(args.annotations) if args.annotations else _find_file(
        raw_root, ["annotations.txt", "labels.txt"]
    )

    train_videos = _read_list(train_list)
    test_videos = _read_list(test_list)
    ann_map = _read_xd_annotations(ann_file)

    items = []
    for split, names in [("train", train_videos), ("test", test_videos)]:
        for name in names:
            video_path = _resolve_video(video_dir, name)
            frames, fps = extract_frames(video_path, frames_root, name)
            frame_labels, class_id = _build_frame_labels(ann_map, name, fps, len(frames))
            label = 1 if sum(frame_labels) > 0 else 0
            items.append(
                {
                    "video_id": Path(name).stem,
                    "frames": frames,
                    "label": label,
                    "class_id": class_id,
                    "frame_labels": frame_labels,
                    "split": split,
                }
            )
    return items


def extract_frames(video_path, frames_root, video_name):
    out_dir = frames_root / Path(video_name).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_path = out_dir / f"{idx:06d}.jpg"
        if not frame_path.exists():
            cv2.imwrite(str(frame_path), frame)
        frames.append(str(frame_path))
        idx += 1
    cap.release()
    return frames, fps


def _read_ucf_annotations(path):
    if path is None:
        return {}
    ann = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            name = parts[0]
            start = float(parts[1])
            end = float(parts[2])
            class_id = int(parts[4]) if parts[4].isdigit() else 1
            ann[name] = (start, end, class_id)
    return ann


def _read_xd_annotations(path):
    if path is None:
        return {}
    ann = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            name = parts[0]
            start = float(parts[1])
            end = float(parts[2])
            class_id = int(parts[3]) if parts[3].isdigit() else 1
            ann[name] = (start, end, class_id)
    return ann


def _build_frame_labels(ann_map, name, fps, total_frames):
    key = Path(name).name
    if key not in ann_map:
        return [0] * total_frames, 0
    start, end, class_id = ann_map[key]
    start_idx = int(start * fps)
    end_idx = int(end * fps)
    labels = [0] * total_frames
    for i in range(max(0, start_idx), min(total_frames, end_idx + 1)):
        labels[i] = 1
    return labels, class_id


def _find_dir(root, candidates):
    for c in candidates:
        path = root / c
        if path.exists():
            return path
    return root


def _find_file(root, candidates):
    for c in candidates:
        path = root / c
        if path.exists():
            return path
    return None


def _read_list(path):
    if path is None:
        raise FileNotFoundError("Split list not found. Provide train/test list files.")
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def _resolve_video(video_dir, name):
    path = video_dir / name
    if path.exists():
        return path
    # try with common extensions
    for ext in [".mp4", ".avi", ".mkv"]:
        p = video_dir / f"{name}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(name)


if __name__ == "__main__":
    main()
