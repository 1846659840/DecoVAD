import argparse
import os
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader

from decovad.data.datasets import VideoAnomalyDataset
from decovad.data.feature_dataset import FeatureListDataset
from decovad.models.decovad import DecoVAD
from decovad.utils.config import load_config
from decovad.utils.metrics import compute_ap, compute_auc


def main():
    args = parse_args()
    raw_cfg = load_config(args.config)
    cfg: Dict[str, Any] = raw_cfg if isinstance(raw_cfg, dict) else {}
    device = torch.device(cfg.get("device", "cuda"))

    ds = build_dataset(cfg, split="test")
    loader = DataLoader(
        ds,
        batch_size=1,
        shuffle=False,
        num_workers=cfg.get("num_workers", 4),
        pin_memory=True,
    )

    model = DecoVAD(cfg).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    all_scores = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            if isinstance(batch, dict):
                frames = batch["frames"].to(device)
                frame_labels = batch["frame_labels"]
                if frame_labels is None:
                    continue
                rule_texts = batch["rule_text"]
                frame_scores, _, _, _ = model(frames, rule_texts)
                all_scores.append(frame_scores.squeeze(0).cpu().numpy())
                all_labels.append(frame_labels.squeeze(0).numpy())
            else:
                features, labels = batch
                features = features.to(device)
                rule_texts = ["anomaly"] * features.shape[0]
                frame_scores, _, _, _ = model(
                    frames=None, rule_texts=rule_texts, features=features
                )
                video_scores = frame_scores.max(dim=1).values.cpu().numpy()
                all_scores.append(video_scores)
                all_labels.append(labels.numpy())

    dataset_cfg: Dict[str, Any] = cfg.get("dataset", {}) if isinstance(cfg.get("dataset", {}), dict) else {}
    if dataset_cfg.get("name") == "xd-violence":
        ap = compute_ap(all_labels, all_scores)
        print(f"XD-Violence AP: {ap:.2f}")
    else:
        auc = compute_auc(all_labels, all_scores)
        print(f"UCF-Crime AUC: {auc:.2f}")


def build_dataset(cfg, split):
    dataset_cfg: Dict[str, Any] = cfg.get("dataset", {}) if isinstance(cfg.get("dataset", {}), dict) else {}
    mode = dataset_cfg.get("mode", "frames")
    if mode == "features":
        lists = dataset_cfg.get("list_files", {})
        return FeatureListDataset(
            modality=dataset_cfg.get("modality", "RGB"),
            max_seqlen=dataset_cfg["max_seqlen"],
            rgb_list=lists.get("test_rgb_list") if split == "test" else lists.get("rgb_list"),
            flow_list=lists.get("test_flow_list") if split == "test" else lists.get("flow_list"),
            audio_list=lists.get("test_audio_list") if split == "test" else lists.get("audio_list"),
            test_mode=False,
            normal_flag=dataset_cfg.get("normal_flag", "_label_A"),
        )
    root = dataset_cfg["root"]
    index_path = os.path.join(root, "splits", f"{split}.json")
    rule_root = os.path.join(root, "rules")
    return VideoAnomalyDataset(
        index_path=index_path,
        frame_size=dataset_cfg["frame_size"],
        frame_stride=dataset_cfg["frame_stride"],
        max_frames=dataset_cfg["max_frames"],
        use_frame_labels=dataset_cfg.get("use_frame_labels", True),
        rule_root=rule_root,
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    main()
