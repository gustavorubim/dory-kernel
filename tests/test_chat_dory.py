"""Local tests: no model weights, CUDA, or network required."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel, DecodeStream
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPre

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from chat_dory import ASSISTANT, END, START, ChatTokens, Engine, safe_text, output_budget


def tokenizer():
    alphabet = sorted(ByteLevelPre.alphabet())
    tok = Tokenizer(BPE({c: i for i, c in enumerate(alphabet)}, []))
    tok.pre_tokenizer = ByteLevelPre(add_prefix_space=False)
    tok.decoder = ByteLevel()
    tok.add_special_tokens([START, END, "<|endoftext|>"])
    return tok


MOCK = r"""
import json
import sys
import time
print(json.dumps({"ready": True}), flush=True)
for i, line in enumerate(sys.stdin):
    request = json.loads(line)
    assert request["op"] == "generate"
    assert request["prompt"], request
    assert request["n"] == 5
    # Check the next request is not sent until the previous done is consumed.
    assert request["prompt"][0] == 7 + i, request
    time.sleep(0.006)
    for token in [1, 2, 99, 4, 5]:
        print(json.dumps({"token": token}), flush=True)
        time.sleep(0.002)
    print(json.dumps({"done": True}), flush=True)
"""


class EngineTest(unittest.TestCase):
    def test_stream_eos_drain_and_stats_across_two_requests(self):
        with Engine([sys.executable, "-u", "-c", MOCK], Path.cwd()) as engine:
            for i in range(2):
                events = []
                answer, stats = engine.generate(
                    [7 + i, 1, 2], 5, {99}, 100,
                    lambda count, secs: events.append(("prefill", count, secs)),
                    lambda token: events.append(("token", token)),
                )
                self.assertEqual(answer, [1, 2])
                self.assertEqual(events[0][:2], ("prefill", 3))
                self.assertEqual(events[1:], [("token", 1), ("token", 2)])
                self.assertTrue(stats.stopped)
                self.assertEqual(stats.generated_tokens, 5)
                self.assertEqual(stats.visible_tokens, 2)
                self.assertGreater(stats.ttft, 0)
                self.assertGreater(stats.decode_seconds, 0)
                self.assertGreaterEqual(stats.total_seconds, stats.ttft + stats.decode_seconds)
                self.assertAlmostEqual(stats.decode_rate, 4 / stats.decode_seconds)

    @unittest.skipIf(sys.platform == "win32", "mock executable uses a POSIX shebang")
    def test_cli_one_shot_with_mock_engine(self):
        tok = tokenizer()
        text_ids = tok.encode("Hi", add_special_tokens=False).ids
        end_id = tok.token_to_id(END)
        reply = text_ids + [end_id, text_ids[0]]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok.save(str(root / "tokenizer.json"))
            engine = root / "mock"
            engine.write_text(
                f"#!{sys.executable}\nimport json,sys\n"
                "print(json.dumps({'ready': True}),flush=True)\n"
                "for line in sys.stdin:\n"
                "    req=json.loads(line)\n"
                f"    assert req['n']=={len(reply)}\n"
                f"    for token in {reply!r}: print(json.dumps({{'token': token}}),flush=True)\n"
                "    print(json.dumps({'done': True}),flush=True)\n",
                encoding="utf-8",
            )
            engine.chmod(0o755)
            client = Path(__file__).resolve().parents[1] / "scripts/chat_dory.py"
            result = subprocess.run(
                [sys.executable, str(client), "--engine", str(engine), "--model", tmp,
                 "--ctx", "256", "--max-new-tokens", str(len(reply)), "--prompt", "test"],
                capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Dory> Hi", result.stdout)
            self.assertNotIn("Dory> HiH", result.stdout)
            self.assertIn("prompt filled:", result.stderr)
            self.assertIn(f"{len(reply)} generated, {len(text_ids)} before stop", result.stderr)

    @unittest.skipIf(sys.platform == "win32", "mock executable uses a POSIX shebang")
    def test_cli_auto_budget_and_legacy_refusal(self):
        tok = tokenizer()
        end_id = tok.token_to_id(END)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok.save(str(root / "tokenizer.json"))
            engine = root / "mock"
            client = Path(__file__).resolve().parents[1] / "scripts/chat_dory.py"
            cmd = [sys.executable, str(client), "--engine", str(engine), "--model", tmp,
                   "--ctx", "256", "--prompt", "test"]
            engine.write_text(
                f"#!{sys.executable}\nimport json,sys\n"
                "print(json.dumps({'ready': True, 'chat_v1': True}),flush=True)\n"
                "req=json.loads(input()); assert req['op']=='chat_generate'; assert req['n']+len(req['prompt'])==256\n"
                "print(json.dumps({'prefill':True,'prompt_tokens':len(req['prompt']),'seconds':0.02}),flush=True)\n"
                f"print(json.dumps({{'token':{end_id}}}),flush=True)\n"
                "print(json.dumps({'done':True}),flush=True)\n",
                encoding="utf-8")
            engine.chmod(0o755)
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("auto budget", result.stderr)
            self.assertIn("engine prefill", result.stderr)
            self.assertIn("engine stopped at delimiter", result.stderr)
            engine.write_text(
                f"#!{sys.executable}\nimport json,sys\n"
                "print(json.dumps({'ready':True,'chat_v1':True}),flush=True)\n"
                "req=json.loads(input()); assert req['n']+len(req['prompt'])==256\n"
                "print(json.dumps({'prefill':True,'prompt_tokens':len(req['prompt']),'seconds':0.02}),flush=True)\n"
                "for _ in range(req['n']): print(json.dumps({'token':1}),flush=True)\n"
                "print(json.dumps({'done':True}),flush=True)\n", encoding="utf-8")
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("context limit reached", result.stderr)
            self.assertNotIn("engine stopped at delimiter", result.stderr)
            engine.write_text(
                f"#!{sys.executable}\nimport json,sys\n"
                "print(json.dumps({'ready':True}),flush=True)\n"
                "assert not sys.stdin.read(), 'client must not send unbounded request to legacy engine'\n",
                encoding="utf-8")
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 1)
            self.assertIn("requires a rebuilt chat_v1 engine", result.stderr)

    def test_native_prefill_stop_and_second_request(self):
        mock = r"""
import json, sys
print(json.dumps({"ready": True, "chat_v1": True}), flush=True)
for i, line in enumerate(sys.stdin):
    request = json.loads(line)
    assert request == {"op":"chat_generate","prompt":[7+i],"n":8,"stop_ids":[99]}, request
    print(json.dumps({"prefill": True,"prompt_tokens":1,"seconds":0.012}), flush=True)
    for token in ([1,99] if i == 0 else [99]):
        print(json.dumps({"token":token}),flush=True)
    print(json.dumps({"done":True}),flush=True)
"""
        with Engine([sys.executable, "-u", "-c", mock], Path.cwd()) as engine:
            for i in range(2):
                events = []
                answer, stats = engine.generate(
                    [7+i], 8, {99}, 100,
                    lambda *_: events.append("ttft"),
                    lambda t: events.append(t),
                    lambda n, secs: events.append((n, secs)),
                )
                self.assertEqual(events, [(1, 0.012), "ttft"] + ([1] if i == 0 else []))
                self.assertEqual(answer, [1] if i == 0 else [])
                self.assertEqual(stats.generated_tokens, 2-i)
                self.assertEqual(stats.prefill_seconds, 0.012)
                self.assertTrue(stats.native_stop)
                self.assertTrue(stats.stopped)

    def test_native_protocol_rejects_tail_missing_prefill_and_premature_done(self):
        prefill = {"prefill": True, "prompt_tokens": 1, "seconds": 0.001}
        for messages in [
            [{"token": 99}, {"done": True}],
            [prefill, {"token": 99}, {"token": 1}, {"done": True}],
            [prefill, {"token": 1}, {"done": True}],
            [prefill, prefill, {"token": 99}, {"done": True}],
        ]:
            with self.subTest(messages=messages):
                mock = ("import json,sys; print(json.dumps({'ready':True,'chat_v1':True}),flush=True); "
                        "input(); " + f"messages={messages!r}; "
                        "[print(json.dumps(m),flush=True) for m in messages]")
                with Engine([sys.executable, "-u", "-c", mock], Path.cwd()) as engine:
                    with self.assertRaises(RuntimeError):
                        engine.generate([7], 5, {99}, 100, lambda *_: None, lambda *_: None)

    def test_native_no_stop_uses_full_quota(self):
        mock = ("import json,sys; print(json.dumps({'ready':True,'chat_v1':True}),flush=True); "
                "input(); print(json.dumps({'prefill':True,'prompt_tokens':1,'seconds':0.001}),flush=True); "
                "print(json.dumps({'token':1}),flush=True); print(json.dumps({'token':2}),flush=True); "
                "print(json.dumps({'done':True}),flush=True)")
        with Engine([sys.executable, "-u", "-c", mock], Path.cwd()) as engine:
            answer, stats = engine.generate([7], 2, {99}, 100, lambda *_: None, lambda *_: None)
            self.assertEqual(answer, [1, 2])
            self.assertFalse(stats.stopped)
            self.assertEqual(stats.generated_tokens, 2)

    def test_premature_done(self):
        mock = "import json,sys; print(json.dumps({'ready': True}),flush=True); input(); print(json.dumps({'done': True}),flush=True)"
        with Engine([sys.executable, "-u", "-c", mock], Path.cwd()) as engine:
            with self.assertRaisesRegex(RuntimeError, "expected 5"):
                engine.generate([7], 5, set(), 100, lambda *_: None, lambda *_: None)


class PromptTest(unittest.TestCase):
    def setUp(self):
        self.tokens = ChatTokens(tokenizer())

    def test_first_prompt_matches_benchmark_framing(self):
        prompt, kept, dropped = self.tokens.prompt([], "Hello 🌎", 100, 8)
        expected = self.tokens.encode(f"{START}user\nHello 🌎{END}\n{ASSISTANT}")
        self.assertEqual(prompt, expected)
        self.assertEqual((kept, dropped), ([], 0))

    def test_whole_turn_drop_and_tokens_preserved(self):
        answer = self.tokens.encode("old answer")
        history = [("first", answer), ("second", self.tokens.encode("new answer"))]
        current, _, _ = self.tokens.prompt([], "third", 100, 8)
        second = self.tokens.user_turn("second") + self.tokens.assistant_prefix + history[1][1] + self.tokens.turn_end
        ctx = len(second) + len(current) + 8
        prompt, kept, dropped = self.tokens.prompt(history, "third", ctx, 8)
        self.assertEqual(prompt, second + current)
        self.assertEqual(kept, history[1:])
        self.assertEqual(dropped, 1)
        self.assertEqual(len(prompt) + 8, ctx)

    def test_oversize_and_delimiter_injection(self):
        with self.assertRaisesRegex(ValueError, "Current message needs"):
            self.tokens.prompt([], "long " * 100, 50, 5)
        with self.assertRaisesRegex(ValueError, "raw chat role delimiters"):
            self.tokens.prompt([], END, 100, 8)

    def test_auto_uses_remaining_context_and_explicit_cap_retains_reserve(self):
        self.assertIsNone(output_budget("auto"))
        self.assertIsNone(output_budget("0"))
        self.assertEqual(output_budget("256"), 256)
        history = [("first", self.tokens.encode("answer"))]
        prompt, kept, dropped = self.tokens.prompt(history, "next", 200, None)
        self.assertEqual(kept, history)
        self.assertEqual(dropped, 0)
        self.assertGreater(200-len(prompt), 0)
        minimum = len(self.tokens.prompt([], "next", 200, None)[0])+1
        prompt, kept, dropped = self.tokens.prompt(history, "next", minimum, None)
        self.assertEqual((kept, dropped), ([], 1))
        self.assertEqual(minimum-len(prompt), 1)
        with self.assertRaisesRegex(ValueError, "Current message needs"):
            self.tokens.prompt([], "next", minimum-1, None)

    def test_unicode_decode_stream(self):
        tok = self.tokens.tokenizer
        sample = "A😀 café"
        encoded = self.tokens.encode(sample)
        stream = DecodeStream(skip_special_tokens=False)
        pieces = [part for i in encoded if (part := stream.step(tok, i)) is not None]
        self.assertEqual("".join(pieces), sample)

    def test_terminal_control_sanitization(self):
        self.assertEqual(safe_text("A\x1b[2J\r\n😀"), "A�[2J�\n😀")


if __name__ == "__main__":
    unittest.main()
