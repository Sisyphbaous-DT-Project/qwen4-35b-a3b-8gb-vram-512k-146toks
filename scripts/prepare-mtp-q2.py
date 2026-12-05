#!/usr/bin/env python3
"""从 Qwen4 Q8_0 草稿包生成复用主模型词表的轻量 Q2_0 MTP。"""

import argparse
import sys
from pathlib import Path

import numpy as np


def read_index(path):
    return dict(line.split(maxsplit=1) for line in path.read_text(encoding="utf-8").splitlines() if line)


def write_slim_dense(source, output):
    lines = (source / "dense.txt").read_text(encoding="utf-8").splitlines()
    shared = {"token_embd.weight", "output.weight"}
    names = {line.split()[0] for line in lines[-2:]}
    if names != shared:
        raise ValueError("Qwen4 MTP 草稿包末尾应为输入与输出词表")
    keep = lines[:-2]
    boundary = max(int(parts[-2]) + int(parts[-1]) for parts in map(str.split, keep))
    with (source / "dense.bin").open("rb") as data, (output / "dense.bin").open("wb") as slim:
        while boundary:
            chunk = data.read(min(boundary, 8 * 1024 * 1024))
            if not chunk:
                raise ValueError("草稿权重文件在词表前提前结束")
            slim.write(chunk)
            boundary -= len(chunk)
    (output / "dense.txt").write_text("\n".join(keep) + "\n", encoding="utf-8")


def slim_mtp(strata_root, source, output):
    sys.path.insert(0, str(strata_root / "terminal/tools"))
    from mtp_pack import q2_0

    index = read_index(source / "experts.txt")
    if index["format"] != "native" or index["gu_type"] != "8" or index["d_type"] != "8":
        raise ValueError("需要 native Q8_0 专家草稿包")
    expert_count, blob_bytes = int(index["n_expert"]), int(index["blob_bytes"])
    if blob_bytes % 68 or (source / "experts.bin").stat().st_size != expert_count * blob_bytes:
        raise ValueError("Q8_0 专家块与索引大小不符")
    output.mkdir(parents=True, exist_ok=True)
    write_slim_dense(source, output)
    blocks = blob_bytes // 34
    experts = np.memmap(source / "experts.bin", dtype=np.uint8, mode="r", shape=(expert_count, blocks, 34))
    with (output / "experts.bin").open("wb") as destination:
        for expert in experts:
            scales = expert[:, :2].copy().view("<f2").astype(np.float32)
            values = expert[:, 2:].view(np.int8).astype(np.float32)
            q2_0(values * scales).tofile(destination)
    index.update(gu_type="42", d_type="42", blob_bytes=str(blocks // 2 * 18))
    (output / "experts.txt").write_text("".join(f"{key} {value}\n" for key, value in index.items()), encoding="utf-8")
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strata_root", type=Path)
    parser.add_argument("model_root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    slim_mtp(args.strata_root, args.model_root / "mtp-rt", args.out or args.model_root / "mtp-q2-slim-rt")


if __name__ == "__main__":
    main()
