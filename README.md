# DecoVAD (PyTorch)

**DecoVAD: Divide-and-Conquer Multimodal Learning for Video Anomaly Detection System**

Wen-Dong Jiang, Chih-Yung Chang, Ssu-Chi Kuai, Diptendu Sinha Roy

Submitted to **IEEE Transactions on Systems, Man, and Cybernetics: Systems**

This repository provides a faithful PyTorch reproduction of the full paper, including the decoupled implicit/explicit branches, EBMM, distance-based temporal module, MCP-FP rule mining, and the training/evaluation pipeline for UCF-Crime (AUC) and XD-Violence (AP).

## Environment

```bash
pip install -r requirements.txt
```

## Datasets

This project expects you to download datasets from their official sources (license/terms may require manual access):

- UCF-Crime: http://crcv.ucf.edu/projects/real-world/
- XD-Violence: https://roc-ng.github.io/XD-Violence/

After downloading, prepare frame extraction + annotations with:

```bash
python scripts/prepare_datasets.py --dataset ucf-crime --raw_root <UCF_RAW> --out_root data/ucf-crime
python scripts/prepare_datasets.py --dataset xd-violence --raw_root <XD_RAW> --out_root data/xd-violence
```

If your split/annotation filenames differ, pass them explicitly:

```bash
python scripts/prepare_datasets.py --dataset ucf-crime --raw_root <UCF_RAW> --out_root data/ucf-crime \
  --train_list <PATH> --test_list <PATH> --annotations <PATH>
```

These scripts:
- extract frames
- build train/val splits
- create frame-level annotation arrays

## Rule Mining Inputs (YOLO-World)

Generate transactions (object/action/attribute counts) and association rules:

```bash
python scripts/build_transactions.py --dataset ucf-crime --data_root data/ucf-crime --yolo_model yolov8x-world.pt
python scripts/build_transactions.py --dataset xd-violence --data_root data/xd-violence --yolo_model yolov8x-world.pt
```

You can provide an open-vocabulary class list:

```bash
python scripts/build_transactions.py --dataset ucf-crime --data_root data/ucf-crime \
  --yolo_model yolov8x-world.pt --class_list configs/ucf_classes.txt
```

This outputs per-video rule text files used by the explicit branch.

## Training

```bash
python scripts/train.py --config configs/ucf_crime.yaml
python scripts/train.py --config configs/xd_violence.yaml
```

## 4b) Feature-list mode (UCF/XD common loader)

If you already have pre-extracted RGB/Flow/Audio features and list files (same format as many UCF-Crime/XD-Violence baselines), set:

```yaml
dataset:
  mode: features
  modality: RGB
  max_seqlen: 256
  list_files:
    rgb_list: <TRAIN_RGB_LIST>
    test_rgb_list: <TEST_RGB_LIST>
    flow_list: <TRAIN_FLOW_LIST>
    test_flow_list: <TEST_FLOW_LIST>
    audio_list: <TRAIN_AUDIO_LIST>
    test_audio_list: <TEST_AUDIO_LIST>
```

This uses the list-based loader (normal videos marked by `_label_A`) and keeps the rest of the pipeline intact. Note that EBMM is skipped when using pre-extracted features.

## Evaluation

```bash
python scripts/evaluate.py --config configs/ucf_crime.yaml --ckpt <PATH>
python scripts/evaluate.py --config configs/xd_violence.yaml --ckpt <PATH>
```

## Notes

- CLIP backbone: ViT-B/16 (frozen).
- Default sampling and hyperparameters follow the paper.
- If YOLO-World is unavailable, you can run the explicit branch in "text-only" mode using label prompts.
