"""Trains the network in guesser.h, which guesses the next words from the model's hidden states.

    make -C mac && uv run --with numpy python mac/src/train_guesser.py PROMPTS.json     # a list of [weight, tokens]

The engine answers each prompt with LENGTH words, and those are the text to learn from. The network in the repository
learned from the answers to
  - the lines of guess_prompts.txt, asked as a chat. The last 304 were written by the model itself: it was given the
    start of a user's message, one of about a hundred openings, and wrote on.
  - 309 tasks about a text or a piece of code ("Summarize this text in three bullet points.", "Find bugs in this
    code."), each with 400 to 2,500 characters from the manual pages and Python packages of a Mac.
Variety matters more than volume: a network that only saw short questions guessed much worse on everything else. So
the 613 varied prompts count 12 times as much as the older one-line questions.
None of the prompts is in the benchmark. The engine checks every guess, so this affects speed but never the answer.

The network reads h, the hidden states behind the last word at three depths of the model, and guesses the three words
after it:

    a = V h + E[last word]     z = a + d max(a, 0)     odds = softmax(U z)     then a = A z + E[guess], and again

Training nudges all the numbers downhill on the loss, -log(odds of the right word). "Right" is partly the word that the
model chose and partly all the words it considered, by their odds. The slopes are worked out by hand
in `slopes`, by the chain rule from the last word back to the first.
"""
import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "tools"))
from reference import MODEL, W      # the model's weights as ordinary numbers

WIDTH, DEPTHS, RANK, WORDS, BINS = 3072, 3, 256, 3, 12
LENGTH = 320
EPOCHS, BATCH, RATE, DROP = 3, 256, 2e-3, 0.45
WEIGHT = (1, 0.5, 0.25)     # later words matter less: they only count if the earlier ones were right
MIX = 0.6                   # how much to learn from the model's odds for a word, instead of from the word it chose
HELD_OUT = 12               # one answer in this many is kept back to measure how often the guesses are right
f32 = np.float32
np.seterr(all="ignore")      # NumPy's matrix product raises false alarms on a Mac


def write_answers(prompts):
    """The engine's answers, and the hidden states behind every word of them."""
    engine = subprocess.Popen([ROOT / "mac/build/dory", "--model", MODEL, "--loops", "2", "--ctx", "4096"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    states, said, answer = [], [], []
    with tempfile.NamedTemporaryFile() as f:
        for k, prompt in enumerate(prompts):
            engine.stdin.write(json.dumps(dict(op="generate", prompt=prompt, n=LENGTH, states=f.name)) + "\n")
            engine.stdin.flush()
            while "token" in (reply := json.loads(engine.stdout.readline())) or "done" not in reply:
                if "token" in reply:
                    said.append(reply["token"])
                    answer.append(k)
            states.append(np.fromfile(f.name, "<f4").reshape(-1, DEPTHS * WIDTH).astype(np.float16))
    engine.stdin.close()
    return np.concatenate(states), np.array(said), np.array(answer)


def activate(net, a):
    return a + np.maximum(a, 0) * net["d"]


def favourites(states, head, count=16):
    """The words the model itself liked best at every step, and their odds. They say more than the one it chose."""
    best, odds = np.zeros((len(states), count), int), np.zeros((len(states), count), f32)
    for i in range(0, len(states), 4096):
        score = states[i:i + 4096, :WIDTH].astype(f32) @ head.T         # the final hidden state comes first
        top = np.argpartition(score, -count, 1)[:, -count:]
        score = np.take_along_axis(score, top, 1)
        share = np.exp(score - score.max(1, keepdims=True))
        best[i:i + 4096], odds[i:i + 4096] = top, share / share.sum(1, keepdims=True)
    return best, odds


def slopes(net, h, words, liked, chance, rng):
    """The loss of a batch and its slope for every weight. words[:, 0] is the last word, then the three to guess."""
    n, tape, loss = len(h), [], 0
    a = h @ net["V"].T + net["E"][words[:, 0]]
    for w in range(WORDS):
        keep = (rng.random(a.shape, dtype=f32) > DROP) / f32(1 - DROP)      # dropout, against learning by heart
        z = activate(net, a) * keep
        odds = z @ net["U"].T
        odds = np.exp(odds - odds.max(1, keepdims=True))
        odds /= odds.sum(1, keepdims=True)
        right = np.arange(n), words[:, w + 1]
        loss -= WEIGHT[w] * np.log(odds[right] + 1e-9).mean()
        odds[right] -= f32(1 - MIX)                                         # slope of the loss for U z
        odds[right[0][:, None], liked[:, w + 1]] -= f32(MIX) * chance[:, w + 1]
        tape.append((a, z, keep, odds * f32(WEIGHT[w] / n)))
        a = z @ net["A"].T + net["E"][words[:, w + 1]]
    g, da = {k: np.zeros_like(v) for k, v in net.items()}, None
    for w in reversed(range(WORDS)):
        a, z, keep, miss = tape[w]
        g["U"] += miss.T @ z
        dz = miss @ net["U"]
        if da is not None:                                                  # z also feeds the next word's a
            g["A"] += da.T @ z
            dz += da @ net["A"]
        dz *= keep
        g["d"] += (dz * np.maximum(a, 0)).sum(0)
        da = dz * (1 + (a > 0) * net["d"])
        np.add.at(g["E"], words[:, w], da)
    g["V"] = da.T @ h
    return loss, g


def train(states, size, words, starts, share, embed, head):
    rng = np.random.default_rng(0)
    draw = lambda rows, cols: rng.normal(0, cols**-0.5, (rows, cols)).astype(f32)
    # Start E and U from the model's own word vectors, squeezed to RANK numbers by a random projection: it nearly keeps
    # distances, so words the model finds similar start out similar. From a random start the network ends up much worse.
    squeeze = draw(RANK, WIDTH).T
    net = dict(V=draw(RANK, DEPTHS * WIDTH), E=embed @ squeeze, U=head @ squeeze, A=draw(RANK, RANK) / 2, d=np.zeros(RANK, f32))
    net["E"] /= net["E"].std()
    net["U"] *= 0.1 / net["U"].std()
    liked, chance = favourites(states, head)
    mean, square = ({k: np.zeros_like(v) for k, v in net.items()} for _ in range(2))
    steps, shown = EPOCHS * len(starts) // BATCH, []
    turns = rng.choice(starts, (steps, BATCH), p=share / share.sum())
    for step in range(1, steps + 1):                                        # Adam
        i = turns[step - 1]
        ahead = i[:, None] + np.arange(WORDS + 1)
        loss, g = slopes(net, states[i] / size, words[ahead], liked[ahead], chance[ahead], rng)
        rate = RATE * min(1, step / 200) * (1 - step / steps)
        for k in net:
            mean[k] += 0.1 * (g[k] - mean[k])
            square[k] += 0.001 * (g[k] ** 2 - square[k])
            net[k] -= f32(rate / (1 - 0.9**step)) * mean[k] / (np.sqrt(square[k] / f32(1 - 0.999**step)) + f32(1e-7))
        shown.append(loss)
        if step % 500 == 0:
            print(f"step {step} of {steps}, loss {np.mean(shown[-200:]):.2f}", flush=True)
    return net


def calibrate(net, states, size, words, starts):
    """How often a guess turns out right, for 12 levels of the network's own confidence. Guesses feed on guesses."""
    a, alive = (states[starts] / size) @ net["V"].T + net["E"][words[starts]], np.ones(len(starts), bool)
    edges, chances = [], []
    for w in range(WORDS):
        z = activate(net, a)
        odds = z @ net["U"].T
        guess = odds.argmax(1)
        sure = 1 / np.exp(odds - odds.max(1, keepdims=True)).sum(1)
        right = guess == words[starts + 1 + w]
        print(f"word {w + 1} is right {right[alive].mean():.1%} of the time, if the ones before it were")
        edge = np.quantile(sure[alive], np.linspace(0, 1, BINS + 1)[1:-1])
        level = np.digitize(sure, edge)
        share = [(right[alive & (level == b)].sum() + 1) / ((alive & (level == b)).sum() + 3) for b in range(BINS)]
        edges.append(edge)
        chances.append(np.maximum.accumulate(share))
        alive &= right
        a = z @ net["A"].T + net["E"][guess]
    return np.array(edges), np.array(chances)


def pack(m):
    """8-bit numbers with one scale per row and one per column."""
    col = np.abs(m).max(0) + 1e-12
    row = np.abs(m / col).max(1) / 127 + 1e-12
    q = np.round(m / col / row[:, None]).astype(np.int8)
    return row.astype("<f4").tobytes() + col.astype("<f4").tobytes() + q.tobytes()


def fit(states, said, answer, weight):
    """answer: which answer each word belongs to. weight: how much each answer counts, whether it is long or short."""
    vocab, words = np.unique(said, return_inverse=True)
    embed, head = W("model.embed_tokens.weight")[vocab], W("lm_head.weight")[vocab]
    embed /= np.sqrt((embed**2).mean(1, keepdims=True))
    size = np.sqrt((states[::50].astype(f32) ** 2).mean(0)) + 1e-6          # train on numbers of similar size
    starts = np.where(answer[:-WORDS] == answer[WORDS:])[0]
    held = (answer[starts] % HELD_OUT == 0) & (weight[answer[starts]] == weight.max())     # test on what matters most
    share = (weight / np.maximum(np.bincount(answer), 1))[answer[starts[~held]]]
    net = train(states, size, words, starts[~held], share, embed, head)
    edges, chances = calibrate(net, states, size, words, starts[held])
    net["V"] = net["V"] / size
    out = pathlib.Path(__file__).with_name("guesser.bin")
    out.write_bytes(np.array([RANK, len(vocab), DEPTHS * WIDTH], "<u4").tobytes() + edges.astype("<f4").tobytes()
                    + chances.astype("<f4").tobytes() + vocab.astype("<u4").tobytes() + net["d"].astype("<f4").tobytes()
                    + b"".join(pack(net[k]) for k in "VEUA"))
    print(f"{len(said)} words of text, {len(vocab)} different, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    weight, prompts = zip(*json.load(open(sys.argv[1])))
    fit(*write_answers(prompts), np.array(weight, float))
