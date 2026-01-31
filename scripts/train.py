import argparse
import os
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader

from decovad.data.datasets import VideoAnomalyDataset
from decovad.data.feature_dataset import FeatureListDataset
from decovad.models.decovad import DecoVAD, loss_align, loss_bce, loss_contrast
from decovad.utils.config import load_config
from decovad.utils.logger import Logger
from decovad.utils.seed import set_seed


def main():
    args = parse_args()
    raw_cfg = load_config(args.config)
    cfg: Dict[str, Any] = raw_cfg if isinstance(raw_cfg, dict) else {}
    set_seed(cfg.get("seed", 42))

    device = torch.device(cfg.get("device", "cuda"))

    train_ds = build_dataset(cfg, split="train")
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=cfg.get("num_workers", 4),
        pin_memory=True,
        drop_last=True,
    )

    model = DecoVAD(cfg).to(device)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )

    os.makedirs(cfg["train"]["save_dir"], exist_ok=True)
    logger = Logger(cfg["train"]["save_dir"])

    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader):
            if isinstance(batch, dict):
                frames = batch["frames"].to(device)
                labels = batch["label"].to(device)
                rule_texts = batch["rule_text"]
                frame_scores, logits, video_feat, text_feat = model(frames, rule_texts)
            else:
                features, labels = batch
                features = features.to(device)
                labels = labels.to(device)
                rule_texts = ["anomaly"] * features.shape[0]
                frame_scores, logits, video_feat, text_feat = model(
                    frames=None, rule_texts=rule_texts, features=features
                )

            l_bce = loss_bce(frame_scores, labels)
            l_align = loss_align(video_feat, text_feat)
            l_contrast = loss_contrast(text_feat, cfg["train"]["contrastive_margin"])

            loss = (
                l_bce
                + cfg["train"]["lambda_align"] * l_align
                + cfg["train"]["lambda_contrast"] * l_contrast
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            if step % cfg["train"]["log_every"] == 0:
                logger.write(
                    f"epoch {epoch} step {step} loss {loss.item():.4f}"
                )

        avg = total_loss / max(1, len(train_loader))
        logger.write(f"epoch {epoch} avg_loss {avg:.4f}")

        ckpt_path = os.path.join(cfg["train"]["save_dir"], f"epoch_{epoch}.pt")
        torch.save({"model": model.state_dict(), "cfg": cfg}, ckpt_path)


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
        frame_size=cfg["dataset"]["frame_size"],
        frame_stride=cfg["dataset"]["frame_stride"],
        max_frames=cfg["dataset"]["max_frames"],
        use_frame_labels=cfg["dataset"].get("use_frame_labels", True),
        rule_root=rule_root,
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    main()
