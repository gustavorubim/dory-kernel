"""Add complete new turns to the 512-wide trainer, keeping old windows and budgets unchanged."""
import argparse
import json
from lab import LAB, BASE, INIT, train, trainer
from checkpoint import EXTENDED
from stage import replace


def sliding(src):
    # Old examples keep their original first[] values. A negative value encodes
    # the start of a new turn. The attention span includes the current token.
    src = replace(src, "struct Text { const signed char *states; int n, prompt; const int *ids; bool packed; int id = -1; };",
                  "struct Text { const signed char *states; int n, prompt; const int *ids; bool packed; int id = -1; bool turn = false; };")
    anchor = "            // A long text is cut into windows."
    src = replace(src, anchor, """            if (set >= 9 && mark != '!') {
                if (which != 1 || t.n > N || t.prompt < 1 || t.n < t.prompt) exit(1);
                t.turn = true;
                texts.push_back(t);
                total += t.n;
                continue;
            }
            if (which != 0 && which != 25 && opt.count("--turns_only")) continue;
""" + anchor)
    src = replace(src, "                b.first[n + i] = n;", "                b.first[n + i] = t.turn ? ~n : n;")
    before = "from = first[t], n = t - from + 1;"
    assert src.count(before) == 2
    src = src.replace(before, "from = first[t] < 0 ? max(~first[t], t - 507) : first[t], n = t - from + 1;")
    src = replace(src, "        const size_t at = size_t(t * HEADS + h) * LONGEST + s - from;",
                  """        if (from < 0 && t - s >= 508) break;
        const int base = from < 0 ? max(~from, t - 507) : from;
        const size_t at = size_t(t * HEADS + h) * LONGEST + s - base;""")
    anchor = "    int waited = 0, cuts = 0;"
    src = replace(src, anchor, """    size_t turn_positions = 0, all_positions = 0, turn_all = 0, all_all = 0;
    double turn_mass = 0;
    int studied = 0;
""" + anchor)
    anchor = "        run(ready[step % 2], true,"
    src = replace(src, anchor, """        {
            const auto &b = ready[step % 2];
            double fraction = 0, denom = 0;
            for (int j = 0; j < b.used; ++j) {
                const bool turn = b.first[j] < 0;
                for (int k = 0; k < WORDS; ++k) {
                    if (b.weight[k][j] > 0) {
                        all_all++; turn_all += turn;
                        if (k == 0) { all_positions++; turn_positions += turn; }
                    }
                    denom += b.weight[k][j];
                    if (turn) fraction += b.weight[k][j];
                }
            }
            turn_mass += fraction / std::max(1e-10, denom);
            ++studied;
        }
""" + anchor)
    anchor = "    save();  // Always export the final step"
    src = replace(src, anchor, r'''    printf("agent positions %zu / %zu, multi-target %zu / %zu, normalized weight %.8f\n",
           turn_positions, all_positions, turn_all, all_all, turn_mass / studied);
''' + anchor)
    return src


def run(stage, seed, data, smoke, vocabulary):
    if stage == "build":
        trainer("turn-trainer", sliding)
        return
    meta = json.loads((LAB / f"{data}.json").read_text())
    shard = LAB / data
    assert shard.with_suffix(".states4").stat().st_size == meta["rows"] * 4608
    copies = 1 if smoke or stage == "D" else meta["copies"]
    if not smoke:
        assert 1 <= copies <= 4
        assert .185 <= meta["share"] <= .215
        share = meta["targets"] * copies / (meta["original"] + meta["targets"] * copies)
        if stage == "D":
            assert .058 <= share <= .06 and vocabulary in ("B", "C")
        print("Agent share before masking", share, flush=True)
    options = ["--turns_only", "1"] if smoke else []
    markers = stage == "C" or (stage == "D" and vocabulary == "C")
    base, init = (EXTENDED, EXTENDED.with_suffix(".init")) if markers else (BASE, INIT)
    from play import cool
    cool()
    train(("check" if smoke else "") + stage, seed, [shard] * copies, base, init,
          variant="turn-trainer", steps=24 if smoke else 10000, options=options)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["build", "B", "C", "D"])
    parser.add_argument("--vocabulary", choices=["B", "C"])
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--data", default="turns")
    parser.add_argument("--smoke", action="store_true")
    run(**vars(parser.parse_args()))
