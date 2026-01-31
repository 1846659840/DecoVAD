import os
import yaml


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = _expand_paths(cfg, base=os.path.dirname(os.path.abspath(path)))
    return cfg


def _expand_paths(cfg, base):
    if isinstance(cfg, dict):
        out = {}
        for k, v in cfg.items():
            if k.endswith("root") or k.endswith("dir"):
                if isinstance(v, str) and not os.path.isabs(v):
                    out[k] = os.path.normpath(os.path.join(base, v))
                else:
                    out[k] = v
            else:
                out[k] = _expand_paths(v, base)
        return out
    if isinstance(cfg, list):
        return [_expand_paths(x, base) for x in cfg]
    return cfg
