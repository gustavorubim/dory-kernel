"""Text-only include, macro and repeat directives for handwritten PTX.

No instruction selection. Outputs a listing for ptxas. Build time only.
"""
from pathlib import Path
import re
import sys

source = Path(__file__).resolve().parent / "gpu"
macros = {}


def lines(path):
    for text in (source / path).read_text(encoding="utf-8").splitlines():
        if text.startswith("#include "):
            yield from lines(text.split()[1])
        else:
            yield text


def expand(body, bindings):
    it = iter(body)
    for line in it:
        if line.strip().startswith(("#macro ", "#repeat ")):
            op, name, *args = line.split()
            block, level = [], 1
            for nested in it:
                if nested.strip().startswith(("#macro ", "#repeat ")):
                    level += 1
                if nested.strip() == "#end":
                    level -= 1
                if not level:
                    break
                block.append(nested)
            if level:
                raise ValueError(f"unclosed block {name}")
            if op == "#macro":
                if name in macros:
                    raise ValueError(name)
                macros[name] = args, block
            else:
                values = [bindings[a[1:]] if a.startswith("$") else a for a in args]
                for value in " ".join(values).split(","):
                    yield from expand(block, {**bindings, name: value.strip()})
            continue
        line = re.sub(r"!\{(\w+)\}", lambda m: bindings[m[1]], line)
        if line.strip().startswith("#use "):
            _, name, *args = line.split()
            params, code = macros[name]
            for decl in re.findall(r"\.reg\s+\.\w+\s+([^;]+);", "\n".join(code)):
                collisions = set(re.findall(r"\b[a-zA-Z_]\w*", decl)).intersection(args)
                if collisions:
                    raise ValueError(f"{name} shadows its own argument {collisions}")
            yield from expand(code, dict(zip(params, args, strict=True)))
        elif line.strip().startswith("#"):
            raise ValueError(line)
        else:
            yield line


if __name__ == "__main__":
    listing = "\n".join(expand(lines("pipeline.ptx"), {})) + "\n"
    Path(sys.argv[1]).write_text(listing, encoding="utf-8")
