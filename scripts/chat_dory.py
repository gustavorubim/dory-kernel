# /// script
# requires-python = ">=3.11"
# dependencies = ["tokenizers>=0.22,<1"]
# ///
"""Interactive, local-only client for the dory-kernel JSON-lines engine."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import time

from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream


ROOT = Path(__file__).resolve().parent.parent
START = "<|im_start|>"
END = "<|im_end|>"
ASSISTANT = f"{START}assistant\n<think>\n"


@dataclass
class TurnStats:
    prompt_tokens: int
    generated_tokens: int
    visible_tokens: int
    ttft: float
    decode_seconds: float
    total_seconds: float
    stopped: bool

    @property
    def decode_rate(self) -> float | None:
        if self.generated_tokens < 2 or self.decode_seconds <= 0:
            return None
        return (self.generated_tokens - 1) / self.decode_seconds


class Engine:
    """Keep one model-loaded subprocess; the engine resets and prefills each request."""

    def __init__(self, command, cwd):
        start = time.perf_counter()
        self.process = subprocess.Popen(
            command, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=None, text=True, encoding="utf-8", bufsize=1,
        )
        try:
            if self.read().get("ready") is not True:
                raise RuntimeError("Engine did not send its ready message.")
        except BaseException:
            self.close()
            raise
        self.load_seconds = time.perf_counter() - start

    def read(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"Engine closed its output (exit={self.process.poll()}).")
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Invalid JSON response from engine stdout.") from exc
        if not isinstance(message, dict):
            raise RuntimeError("Engine response must be a JSON object.")
        return message

    def generate(self, prompt, n, stop_ids, vocab_size, on_prefill, on_token):
        if not prompt or n < 1:
            raise ValueError("A nonempty prompt and positive generation budget are required.")
        t0 = time.perf_counter()
        self.process.stdin.write(json.dumps({"op": "generate", "prompt": prompt, "n": n}) + "\n")
        self.process.stdin.flush()
        first = last = None
        generated = 0
        visible = []
        stopped = False
        while True:
            message = self.read()
            now = time.perf_counter()
            if message.get("done") is True:
                if generated != n:
                    raise RuntimeError(f"Engine emitted {generated} tokens; expected {n}.")
                break
            token = message.get("token")
            if type(token) is not int or not 0 <= token < vocab_size:
                raise RuntimeError(f"Invalid token ID in engine response: {token!r}")
            generated += 1
            if generated > n:
                raise RuntimeError("Engine exceeded its generation budget.")
            if first is None:
                first = now
                on_prefill(len(prompt), first - t0)
            last = now
            if not stopped:
                if token in stop_ids:
                    stopped = True
                else:
                    visible.append(token)
                    on_token(token)
            # Do not interrupt the engine on EOS: current generate emits exactly n
            # tokens. Drain the hidden remainder and its done response.
        return visible, TurnStats(
            len(prompt), generated, len(visible), first - t0, last - first,
            now - t0, stopped,
        )

    def close(self):
        p = self.process
        if p.stdin:
            try:
                p.stdin.close()
            except BrokenPipeError:
                pass
        try:
            p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            p.terminate()
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        if p.stdout:
            p.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class ChatTokens:
    """Use the repository's frozen benchmark prompt framing (no automatic BOS)."""

    def __init__(self, tokenizer: Tokenizer, additional_eos=()):
        self.tokenizer = tokenizer
        self.vocab_size = tokenizer.get_vocab_size(with_added_tokens=True)
        for marker in (START, END):
            if tokenizer.token_to_id(marker) is None:
                raise ValueError(f"Tokenizer lacks the required chat delimiter {marker!r}.")
        self.stop_ids = {tokenizer.token_to_id(marker) for marker in (START, END, "<|endoftext|>", *additional_eos)}
        self.stop_ids.discard(None)
        self.assistant_prefix = self.encode(ASSISTANT)
        self.turn_end = self.encode(f"{END}\n")

    @classmethod
    def load(cls, model: Path):
        tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
        config = model / "tokenizer_config.json"
        additional_eos = []
        if config.is_file():
            eos = json.loads(config.read_text(encoding="utf-8")).get("eos_token")
            if isinstance(eos, dict):
                eos = eos.get("content")
            if isinstance(eos, str):
                additional_eos.append(eos)
        return cls(tokenizer, additional_eos)

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def user_turn(self, text):
        if START in text or END in text:
            raise ValueError("Do not include raw chat role delimiters in the prompt.")
        return self.encode(f"{START}user\n{text}{END}\n")

    def prompt(self, history, user, ctx, n):
        current = self.user_turn(user) + self.assistant_prefix
        if len(current) + n > ctx:
            raise ValueError(
                f"Current message needs {len(current)} prompt tokens + {n} output tokens, "
                f"but context is {ctx}. Shorten the message or reduce the output budget."
            )
        pairs = [self.user_turn(question) + self.assistant_prefix + answer + self.turn_end
                 for question, answer in history]
        length = sum(map(len, pairs)) + len(current)
        drop = 0
        while length + n > ctx:
            length -= len(pairs[drop])
            drop += 1
        prompt = [token for pair in pairs[drop:] for token in pair] + current
        return prompt, history[drop:], drop


def safe_text(text):
    # A model can generate control sequences; don't pass them to the terminal.
    return "".join(c if c.isprintable() or c in "\n\t" else "\ufffd" for c in text)


def print_prefill(prompt_tokens, ttft):
    rate = f"{prompt_tokens / ttft:.1f} tok/s" if ttft > 0 else "n/a"
    print(f"[prompt filled: {prompt_tokens} tokens | TTFT {ttft:.3f}s | "
          f"effective prompt rate {rate}]", file=sys.stderr, flush=True)


def print_stats(stats):
    rate = f"{stats.decode_rate:.1f} tok/s" if stats.decode_rate is not None else "n/a"
    note = " | stopped at delimiter; engine tail drained" if stats.stopped else ""
    print(f"[turn: {stats.generated_tokens} generated, {stats.visible_tokens} before stop | "
          f"decode {rate} | total {stats.total_seconds:.3f}s{note}]",
          file=sys.stderr, flush=True)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    default_engine = ROOT / ("windows/build/dory.exe" if sys.platform == "win32" else "mac/build/dory")
    parser.add_argument("--engine", type=Path, default=default_engine)
    parser.add_argument("--model", type=Path, default=ROOT / "models/Dory2.0-4B-NVFP4")
    parser.add_argument("--loops", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--prompt", help="Ask one question and exit instead of opening a chat session.")
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens < args.ctx:
        parser.error("require 1 <= --max-new-tokens < --ctx")
    args.engine = args.engine.resolve()
    args.model = args.model.resolve()
    if not args.engine.is_file():
        parser.error(f"Engine not found: {args.engine}. Build it first (see scripts/CHAT.md).")
    return args


def main():
    args = arguments()
    try:
        tokens = ChatTokens.load(args.model)
        command = [str(args.engine), "--model", str(args.model),
                   "--loops", str(args.loops), "--ctx", str(args.ctx)]
        with Engine(command, ROOT) as engine:
            print(f"Dory ready in {engine.load_seconds:.2f}s; {args.loops} loops, "
                  f"{args.ctx} context, {args.max_new_tokens} fixed output budget.")
            if args.prompt is None:
                print("Type a message. /reset clears history, /quit exits. No API keys or network needed.")
            history = []
            while True:
                if args.prompt is not None:
                    user = args.prompt
                else:
                    try:
                        user = input("\nYou> ")
                    except EOFError:
                        break
                    if user.strip() == "/quit":
                        break
                    if user.strip() == "/reset":
                        history = []
                        print("History cleared.")
                        continue
                if not user.strip():
                    if args.prompt is not None:
                        raise ValueError("--prompt must not be empty.")
                    continue
                try:
                    prompt, kept, dropped = tokens.prompt(history, user, args.ctx, args.max_new_tokens)
                except ValueError as exc:
                    if args.prompt is not None:
                        raise
                    print(exc, file=sys.stderr)
                    continue
                if dropped:
                    print(f"[context: dropped {dropped} oldest turn(s)]", file=sys.stderr)
                stream = DecodeStream(skip_special_tokens=False)
                shown = []
                def show(token):
                    chunk = stream.step(tokens.tokenizer, token)
                    if chunk is not None:
                        shown.append(chunk)
                        print(safe_text(chunk), end="", flush=True)
                print("Dory> ", end="", flush=True)
                answer, stats = engine.generate(
                    prompt, args.max_new_tokens, tokens.stop_ids, tokens.vocab_size, print_prefill, show
                )
                # DecodeStream buffers incomplete UTF-8; render the remaining suffix
                # at the end only if batch decoding agrees with the streamed prefix.
                full = tokens.tokenizer.decode(answer, skip_special_tokens=False)
                prefix = "".join(shown)
                if full.startswith(prefix):
                    print(safe_text(full[len(prefix):]), end="", flush=True)
                print()
                print_stats(stats)
                history = kept + [(user, answer)]
                if args.prompt is not None:
                    break
    except KeyboardInterrupt:
        print("\nSession stopped.", file=sys.stderr)
        return 130
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"Chat stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
