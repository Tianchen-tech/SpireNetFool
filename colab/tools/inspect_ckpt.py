"""Print the metadata stored in a SpireNet checkpoint (everything except the weight tensors).

    python inspect_ckpt.py <checkpoint.pt>
"""
import sys

import torch


def show(v, limit=800):
    if isinstance(v, dict) and len(v) > 40:
        return f"<{type(v).__name__} with {len(v)} entries>"
    if torch.is_tensor(v):
        return f"<tensor {tuple(v.shape)} {v.dtype}>"
    return repr(v)[:limit]


ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print("type:", type(ck).__name__)
if isinstance(ck, dict):
    for k, v in ck.items():
        print(f"{k} = {show(v)}")
    extra = ck.get("extra")
    if isinstance(extra, dict):
        print("--- extra")
        for k, v in extra.items():
            print(f"extra.{k} = {show(v, 2000)}")
