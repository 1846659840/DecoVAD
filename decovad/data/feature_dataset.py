import numpy as np
import torch
from torch.utils.data import Dataset


class FeatureListDataset(Dataset):
    def __init__(
        self,
        modality,
        max_seqlen,
        rgb_list=None,
        flow_list=None,
        audio_list=None,
        test_mode=False,
        normal_flag="_label_A",
    ):
        self.modality = modality
        self.max_seqlen = max_seqlen
        self.test_mode = test_mode
        self.normal_flag = normal_flag
        self.rgb_list_file = rgb_list
        self.flow_list_file = flow_list
        self.audio_list_file = audio_list
        self._parse_list()

    def _parse_list(self):
        if self.modality == "AUDIO":
            self.list = list(open(self.audio_list_file, "r", encoding="utf-8"))
        elif self.modality == "RGB":
            self.list = list(open(self.rgb_list_file, "r", encoding="utf-8"))
        elif self.modality == "FLOW":
            self.list = list(open(self.flow_list_file, "r", encoding="utf-8"))
        elif self.modality == "MIX":
            self.list = list(open(self.rgb_list_file, "r", encoding="utf-8"))
            self.flow_list = list(open(self.flow_list_file, "r", encoding="utf-8"))
        elif self.modality == "MIX2":
            self.list = list(open(self.rgb_list_file, "r", encoding="utf-8"))
            self.audio_list = list(open(self.audio_list_file, "r", encoding="utf-8"))
        elif self.modality == "MIX3":
            self.list = list(open(self.flow_list_file, "r", encoding="utf-8"))
            self.audio_list = list(open(self.audio_list_file, "r", encoding="utf-8"))
        elif self.modality == "MIX_ALL":
            self.list = list(open(self.rgb_list_file, "r", encoding="utf-8"))
            self.flow_list = list(open(self.flow_list_file, "r", encoding="utf-8"))
            self.audio_list = list(open(self.audio_list_file, "r", encoding="utf-8"))
        else:
            raise ValueError("Modality is wrong")

    def __len__(self):
        return len(self.list)

    def __getitem__(self, index):
        label = 0.0 if self.normal_flag in self.list[index] else 1.0

        if self.modality == "AUDIO":
            features = _load_npy(self.list[index])
        elif self.modality == "RGB":
            features = _load_npy(self.list[index])
        elif self.modality == "FLOW":
            features = _load_npy(self.list[index])
        elif self.modality == "MIX":
            features1 = _load_npy(self.list[index])
            features2 = _load_npy(self.flow_list[index])
            features = _concat_pair(features1, features2)
        elif self.modality == "MIX2":
            features1 = _load_npy(self.list[index])
            features2 = _load_npy(self.audio_list[index // 5])
            features = _concat_pair(features1, features2)
        elif self.modality == "MIX3":
            features1 = _load_npy(self.list[index])
            features2 = _load_npy(self.audio_list[index // 5])
            features = _concat_pair(features1, features2)
        elif self.modality == "MIX_ALL":
            features1 = _load_npy(self.list[index])
            features2 = _load_npy(self.flow_list[index])
            features3 = _load_npy(self.audio_list[index // 5])
            if features1.shape[0] == features2.shape[0]:
                features = np.concatenate((features1, features2, features3), axis=1)
            else:
                features = np.concatenate(
                    (features1[:-1], features2, features3[:-1]), axis=1
                )
        else:
            raise ValueError("Modality is wrong")

        if self.test_mode:
            return torch.from_numpy(features)

        features = process_feat(features, self.max_seqlen, is_random=False)
        return torch.from_numpy(features), torch.tensor(label, dtype=torch.float32)


def process_feat(feat, max_seqlen, is_random=False):
    t = feat.shape[0]
    if t == max_seqlen:
        return feat
    if t < max_seqlen:
        pad = np.zeros((max_seqlen - t, feat.shape[1]), dtype=feat.dtype)
        return np.concatenate([feat, pad], axis=0)
    if is_random:
        start = np.random.randint(0, t - max_seqlen + 1)
        return feat[start : start + max_seqlen]
    idx = np.linspace(0, t - 1, max_seqlen).astype(np.int64)
    return feat[idx]


def _load_npy(path):
    return np.array(np.load(path.strip("\n")), dtype=np.float32)


def _concat_pair(features1, features2):
    if features1.shape[0] == features2.shape[0]:
        return np.concatenate((features1, features2), axis=1)
    return np.concatenate((features1[:-1], features2), axis=1)
