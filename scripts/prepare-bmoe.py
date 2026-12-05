"""Recombine the local Qwen4 trunk and Engram for a separate GGUF runtime."""

import argparse
import pathlib
import sys

import numpy as np


def tensors_for_runtime(trunk, engram):
    entries = {tensor.name: tensor for tensor in trunk.tensors}
    entries.update({tensor.name: tensor for tensor in engram.tensors})
    merges = {
        "attn_qkv_gate.weight": ("attn_qkv.weight", "attn_gate.weight"),
        "ssm_beta_alpha.weight": ("ssm_beta.weight", "ssm_alpha.weight"),
        "hc_attn_down_inject.weight": ("hc_attn_down.weight", "hc_attn_inject.weight"),
        "hc_ffn_down_inject.weight": ("hc_ffn_down.weight", "hc_ffn_inject.weight"),
    }
    for layer in range(40):
        prefix = f"blk.{layer}."
        for merged, pieces in merges.items():
            left, right = (entries.get(prefix + name) for name in pieces)
            if left is None or right is None:
                if left is not None or right is not None:
                    raise ValueError(f"Incomplete tensor pair at {prefix}{merged}")
                continue
            if left.tensor_type != right.tensor_type or left.data.shape[1:] != right.data.shape[1:]:
                raise ValueError(f"Unexpected row format at {prefix}{merged}")
            yield prefix + merged, left.tensor_type, left.data.shape[1:], (left.data, right.data)
            for name in pieces:
                del entries[prefix + name]
    for name, tensor in entries.items():
        yield name, tensor.tensor_type, tensor.data.shape[1:], (tensor.data,)


def pack(strata_root, model_root, output):
    sys.path.insert(0, str(strata_root / "terminal/tools"))
    from _paths import gguf_lib

    gguf = gguf_lib()
    trunk = gguf.GGUFReader(str(model_root / "trunk40.gguf"))
    engram = gguf.GGUFReader(str(model_root / "engram-iq4-nl.gguf"))
    tensors = list(tensors_for_runtime(trunk, engram))
    writer = gguf.GGUFWriter(output, arch="qwen4exp")
    writer.data_alignment = trunk.alignment
    for name, field in trunk.fields.items():
        if name.startswith(("GGUF.", "split.")) or name == "general.architecture":
            continue
        value_type = gguf.GGUFValueType(field.types[0])
        subtype = gguf.GGUFValueType(field.types[1]) if len(field.types) > 1 else None
        writer.add_key_value(name, field.contents(), value_type, subtype)
    for name, quant, remaining_dims, parts in tensors:
        shape = (sum(len(part) for part in parts), *remaining_dims)
        writer.add_tensor_info(name, shape, parts[0].dtype, sum(part.nbytes for part in parts), raw_dtype=quant)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    dst = writer.fout[0] if isinstance(writer.fout, list) else writer.fout
    dst.write(bytes(-dst.tell() % trunk.alignment))
    for _, _, _, parts in tensors:
        for part in parts:
            flat = part.reshape(-1).view(np.uint8)
            for offset in range(0, flat.size, 16 * 1024 * 1024):
                dst.write(memoryview(flat[offset:offset + 16 * 1024 * 1024]))
        dst.write(bytes(-sum(part.nbytes for part in parts) % trunk.alignment))
    writer.close()
    reread = gguf.GGUFReader(str(output))
    assert len(reread.tensors) == len(tensors)
    for tensor, (name, _, _, parts) in zip(reread.tensors, tensors):
        assert tensor.name == name and tensor.data.nbytes == sum(part.nbytes for part in parts)
        lhs = tensor.data.reshape(-1).view(np.uint8)
        rhs = tuple(value.reshape(-1).view(np.uint8) for value in parts)
        assert np.array_equal(lhs[:32], rhs[0][:32]) and np.array_equal(lhs[-32:], rhs[-1][-32:])
    print(f"{len(tensors)} tensors, {output.stat().st_size} bytes: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--strata-root", type=pathlib.Path, required=True)
    parser.add_argument("--model-root", type=pathlib.Path, required=True)
    options = parser.parse_args()
    pack(options.strata_root, options.model_root, options.output)
