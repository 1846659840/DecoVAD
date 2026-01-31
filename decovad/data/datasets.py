import json
import os
from typing import List

import cv2
import torch
from torch.utils.data import Dataset

from .transforms import preprocess_frame


class VideoAnomalyDataset(Dataset):
    def __init__(
        self,
        index_path,
        frame_size,
        frame_stride,
        max_frames,
        use_frame_labels=True,
        rule_root=None,
    ):
        with open(index_path, "r", encoding="utf-8") as f:
            self.index = json.load(f)
        self.frame_size = frame_size
        self.frame_stride = frame_stride
        self.max_frames = max_frames
        self.use_frame_labels = use_frame_labels
        self.rule_root = rule_root

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        item = self.index[idx]
        frame_paths = _sample_frames(
            item["frames"], self.frame_stride, self.max_frames
        )
        frames = [_read_frame(p, self.frame_size) for p in frame_paths]
        frames = torch.stack(frames, dim=0)

        label = torch.tensor(item["label"], dtype=torch.float32)
        class_id = torch.tensor(item.get("class_id", 0), dtype=torch.long)

        frame_labels = None
        if self.use_frame_labels and "frame_labels" in item:
            frame_labels = _sample_labels(
                item["frame_labels"], self.frame_stride, self.max_frames
            )
            frame_labels = torch.tensor(frame_labels, dtype=torch.float32)

        rule_text = ""
        if self.rule_root and "video_id" in item:
            rule_path = os.path.join(self.rule_root, f"{item['video_id']}.txt")
            if os.path.exists(rule_path):
                with open(rule_path, "r", encoding="utf-8") as f:
                    rule_text = f.read().strip()

        return {
            "frames": frames,
            "label": label,
            "class_id": class_id,
            "frame_labels": frame_labels,
            "rule_text": rule_text,
            "video_id": item.get("video_id", str(idx)),
        }


def _sample_frames(frame_list: List[str], stride: int, max_frames: int):
    sampled = frame_list[::stride] if stride > 1 else frame_list
    if len(sampled) > max_frames:
        step = len(sampled) / max_frames
        sampled = [sampled[int(i * step)] for i in range(max_frames)]
    return sampled


def _sample_labels(labels: List[int], stride: int, max_frames: int):
    sampled = labels[::stride] if stride > 1 else labels
    if len(sampled) > max_frames:
        step = len(sampled) / max_frames
        sampled = [sampled[int(i * step)] for i in range(max_frames)]
    return sampled


def _read_frame(path, size):
    frame = cv2.imread(path)
    if frame is None:
        raise FileNotFoundError(path)
    return preprocess_frame(frame, size)
