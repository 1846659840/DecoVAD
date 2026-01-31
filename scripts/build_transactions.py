import argparse
import json
import os
from pathlib import Path

import cv2
from ultralytics import YOLO

from decovad.mining.mcp_fp import mcp_fp


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    split_path = data_root / "splits" / "train.json"
    with open(split_path, "r", encoding="utf-8") as f:
        items = json.load(f)

    rule_root = data_root / "rules"
    rule_root.mkdir(exist_ok=True, parents=True)

    model = YOLO(args.yolo_model)
    class_list = _load_class_list(args.class_list)
    if class_list:
        model.set_classes(class_list)
    for item in items:
        transactions = build_transactions(item["frames"], model, args.conf, class_list)
        rules = mcp_fp(transactions, args.min_support, args.min_confidence)
        rule_text = "\n".join(rules)
        with open(rule_root / f"{item['video_id']}.txt", "w", encoding="utf-8") as f:
            f.write(rule_text)


def build_transactions(frame_paths, model, conf, class_list):
    transactions = []
    for path in frame_paths:
        frame = cv2.imread(path)
        if frame is None:
            continue
        results = model.predict(frame, conf=conf, verbose=False)
        labels = []
        if results and results[0].boxes is not None:
            for cls_id in results[0].boxes.cls.tolist():
                if class_list:
                    idx = int(cls_id)
                    if 0 <= idx < len(class_list):
                        labels.append(class_list[idx])
                else:
                    labels.append(str(int(cls_id)))
        if labels:
            transactions.append(labels)
    return transactions


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["ucf-crime", "xd-violence"], required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--yolo_model", default="yolov8x-world.pt")
    parser.add_argument("--class_list", default="")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--min_support", type=float, default=0.02)
    parser.add_argument("--min_confidence", type=float, default=0.7)
    return parser.parse_args()


def _load_class_list(path):
    if not path:
        return []
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


if __name__ == "__main__":
    main()
