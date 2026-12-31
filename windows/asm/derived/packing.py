"""Offline only. Count the exact K=2 matrix traffic and check lossless packing on every byte."""
from collections import defaultdict
import json
import struct
import numpy as np

from evaluate import MODEL, check
from test_formats import check_model


def entropy(counts):
    p = counts[counts > 0] / counts.sum()
    return float(-np.dot(p, np.log2(p)))


def scales(values):
    """256 scales per page. A 32-bit header holds sector offset, bit count and base."""
    data = values.reshape(-1, 256)
    base = data.min(1)
    widths = np.ceil(np.log2(data.max(1).astype(float) - base + 1)).astype(np.uint32)
    start = np.cumsum(widths, dtype=np.uint32) - widths
    check(start.max() < 1 << 20, "Sector offset overflow")
    header = start << 12 | widths << 8 | base
    body = np.zeros((int(widths.sum()), 32), dtype=np.uint8)
    # One 32-byte sector per bit plane. All 32 lanes in a warp can read together.
    diff = data - base[:, None]
    for shift in range(8):
        mask = widths > shift
        body[start[mask]+shift] = np.packbits((diff[mask] >> shift) & 1, axis=1)
    restored = np.broadcast_to((header & 255).astype(np.uint8)[:, None], data.shape).copy()
    for shift in range(8):
        mask = ((header >> 8) & 15) > shift
        restored[mask] += np.unpackbits(body[(header[mask] >> 12)+shift], axis=1) << shift
    check(np.array_equal(restored, data), "Scale mismatch")
    return body.nbytes + (header.nbytes+31)//32*32, int(np.count_nonzero(widths >= 8))


def fp8(values):
    """Common code magnitudes 63..126 with one sign bit. Preserve exceptions by position."""
    data = values.reshape(-1, 256)
    mag = data & 127
    check(mag.max() <= 126, "Reserved code")
    bad = mag < 63
    low = (mag-63) & 63 | ((data & 128) >> 1)
    # Store seven planes for each page and an optional byte-position, original-byte stream.
    totals = bad.sum(axis=1)
    # With 16 or more exceptions the original eight sectors are as small or smaller.
    raw = totals >= 16
    compact = low[~raw]
    out = np.zeros_like(compact)
    for shift in range(7):
        plane = np.packbits((compact >> shift) & 1, axis=1)
        out |= np.unpackbits(plane, axis=1) << shift
    rebuilt = (out & 63) + 63 | ((out & 64) << 1)
    rows, cols = np.nonzero(bad[~raw])
    positions = cols.astype(np.uint8)
    original = data[~raw]
    rebuilt[rows, positions] = original[rows, cols]
    check(np.array_equal(rebuilt, original), "Seven-bit mismatch")
    check(int(np.maximum(totals, 0).max()) <= 256, "Bad counts")
    # Optimistic byte count. Four bytes per page locate the escape stream and flag raw
    # pages. Index for compact/raw page prefixes is not charged here.
    size = raw.sum()*256 + len(out)*224 + 2*len(rows) + ((len(raw)*4+31)//32)*32
    return dict(exceptions=int(bad.sum()), seven_bytes=int(size),
                exception_free=int(np.count_nonzero(totals == 0)*256), raw=int(raw.sum()*256))


def scan():
    check_model(MODEL)
    model = json.loads((MODEL / "config.json").read_bytes())
    check((model["n_input_layers"], model["n_recurrent_layers"], model["num_hidden_layers"]) == (14,24,52),
          "Layer mismatch")
    totals = defaultdict(lambda: defaultdict(float))
    for path in sorted(MODEL.glob("model-*.safetensors")):
        with path.open("rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(size))

        def view(name):
            i, j = header[name]["data_offsets"]
            return np.memmap(path, "u1", "r", 8+size+i, (j-i,))

        for key, spec in header.items():
            if not key.startswith("model.layers.") or not key.endswith(".weight"):
                continue
            layer = int(key.split(".")[2])
            role = ".".join(key.split(".")[3:-1])
            if not (role.startswith("mixer.") and role.endswith("_proj") or
                    layer >= 14 and role in ("loop_conditioning.up_proj", "loop_conditioning.down_proj")):
                continue
            kind = {"U8":"NVFP4", "F8_E4M3":"MXFP8", "BF16":"BF16"}[spec["dtype"]]
            part = "down" if role == "mixer.down_proj" else "dense"
            w = view(key)
            row = dict(matrices=1, weights=w.size)
            if kind != "BF16":
                s = view(key+"_scale")
                packed, uncompressed = scales(s)
                if kind == "NVFP4":
                    hist = np.bincount(w & 15, minlength=16) + np.bincount(w >> 4, minlength=16)
                else:
                    hist = np.bincount(w, minlength=256)
                    row.update(fp8(w))
                row.update(scales=s.size, packed_scales=packed, raw_scale_pages=uncompressed,
                           scale_entropy_bytes=entropy(np.bincount(s))*s.size/8,
                           weight_entropy_bytes=entropy(hist)*hist.sum()/8)
            for mode, times in (("resident", 1), ("scan", 1 + int(14 <= layer < 38))):
                for k, amount in row.items():
                    totals[mode+"_"+part+"_"+kind][k] += float(amount)*times
    return {k:{n:round(v, 2) if "entropy" in n else int(v) for n,v in d.items()} for k,d in totals.items()}


if __name__ == "__main__":
    print(json.dumps(scan(), indent=2, sort_keys=True))
