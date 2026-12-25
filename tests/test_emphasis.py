"""Prompt emphasis: the parser (cosmos_stream/emphasis.py) and the embedding maths (sd_engine.PromptEncoder).

    python tests/test_emphasis.py [--tokenizer <folder holding sd-turbo's tokenizer/>]

Needs torch and transformers, no model weights. The text encoder here is a tiny CLIPTextModel with random weights and
the tokenizer is a stand-in that splits text the way CLIP's does, so this checks the arithmetic and the token
positions, not what a picture looks like. With --tokenizer (or EMPH_TOKENIZER) the token positions are also checked
against the real sd-turbo tokenizer. Not covered: the real text encoder, fp16, MPS, and any image result.
"""
import argparse, os, re, sys, zlib
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cosmos_stream.emphasis import parse_emphasis, plain_text
from cosmos_stream.sd_engine import PromptEncoder, SDConfig, SDTurboStream

ap = argparse.ArgumentParser()
ap.add_argument("--tokenizer", default=os.environ.get("EMPH_TOKENIZER"))
args = ap.parse_args()
FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"   {detail}" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def approx(pieces, want):
    return len(pieces) == len(want) and all(a[0] == b[0] and abs(a[1] - b[1]) < 1e-6 for a, b in zip(pieces, want))


# ---------------------------------------------------------------- parser
PARSE = {
    "a red+++ ball": [("a", 1.0), ("red", 1.331), ("ball", 1.0)],
    "+++red ball": [("red", 1.331), ("ball", 1.0)],
    "(purple haze)++ raining bananas": [("purple haze", 1.21), ("raining bananas", 1.0)],
    "calm-- sea": [("calm", 0.81), ("sea", 1.0)],
    "a red++, ball": [("a", 1.0), ("red", 1.21), (", ball", 1.0)],
    "a ball, red++.": [("a ball,", 1.0), ("red", 1.21), (".", 1.0)],
    '"red++", she said': [('"', 1.0), ("red", 1.21), ('", she said', 1.0)],
    "red,--fog": [("red,", 1.0), ("fog", 0.81)],
    "a red++ car, (wet street)-, night": [("a", 1.0), ("red", 1.21), ("car,", 1.0), ("wet street", 0.9), (", night", 1.0)],
    "(a (red)++ sports car)1.3 in fog--, 4k!": [("a", 1.3), ("red", 1.573), ("sports car", 1.3), ("in", 1.0), ("fog", 0.81), (", 4k!", 1.0)],
    "---fog, ++(neon lights), f/1.8, -5 degrees": [("fog", 0.729), (",", 1.0), ("neon lights", 1.21), (", f/1.8, -5 degrees", 1.0)],
    "(red:1.4) barn": [("red", 1.4), ("barn", 1.0)],
    "+red+ car": [("red", 1.21), ("car", 1.0)],
    "--(dark sky)+": [("dark sky", 0.891)],
    "red++++++++++++ thing": [("red", 2.0), ("thing", 1.0)],                 # clamped
    "broken (paren++ here": [("broken (", 1.0), ("paren", 1.21), ("here", 1.0)],
    # no marks: one piece, text unchanged
    "a photo of a forest": [("a photo of a forest", 1.0)],
    "blue-green sea, sci-fi city": [("blue-green sea, sci-fi city", 1.0)],
    "a cat (sleeping) on a mat": [("a cat (sleeping) on a mat", 1.0)],
    "c\\+\\+ code - on a screen": [("c++ code - on a screen", 1.0)],
    "(time 12:30), 1+1 = 2, f/1.8": [("(time 12:30), 1+1 = 2, f/1.8", 1.0)],
    "++(abc": [("++(abc", 1.0)],
    "a ) b ( c": [("a ) b ( c", 1.0)],
    "": [],
}
for prompt, want in PARSE.items():
    got = parse_emphasis(prompt)
    check(f"parse {prompt!r}", approx(got, want), f"got {got}")
check("parse with other bases", approx(parse_emphasis("a red++ ball, fog-", up=1.5, down=0.5), [("a", 1.0), ("red", 2.0), ("ball,", 1.0), ("fog", 0.5)]))
for junk in ["(" * 5000, "(a" * 2000 + ")+" * 2000, "+-" * 3000, "\\", "((x)+)-)1.5(", ":1.2)", "(:1.2)", "+", "()++"]:
    try:
        parse_emphasis(junk); ok = True
    except Exception as e:
        ok = False
    check(f"never raises: {junk[:16]!r}", ok)


# ---------------------------------------------------------------- stand-ins for tokenizer and text encoder
class StubTok:
    """Splits like CLIP's tokenizer (letter runs, single digits, punctuation runs); ids are hashes."""
    model_max_length, bos_token_id, eos_token_id, pad_token_id = 77, 1, 2, 0

    class _Out:
        pass

    def __call__(self, text, add_special_tokens=True, padding=None, max_length=None, truncation=False, return_tensors=None):
        ids = [3 + zlib.crc32(t.encode()) % 990 for t in re.findall(r"[^\W\d_]+|\d|[^\s\w]+|_", text.lower())]
        if add_special_tokens:
            L = max_length or self.model_max_length
            ids = [self.bos_token_id] + ids[:L - 2] + [self.eos_token_id]
            if padding == "max_length":
                ids += [self.pad_token_id] * (L - len(ids))
        o = self._Out(); o.input_ids = torch.tensor([ids]) if return_tensors == "pt" else ids
        return o


def tiny_text():
    from transformers import CLIPTextConfig, CLIPTextModel
    torch.manual_seed(0)
    cfg = CLIPTextConfig(vocab_size=1000, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                         max_position_embeddings=77, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    return CLIPTextModel(cfg).eval()


tok, text = StubTok(), tiny_text()


@torch.no_grad()
def today(prompt):
    """What set_prompt did before emphasis existed."""
    ids = tok(prompt, padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt").input_ids
    return text(ids)[0]


enc = PromptEncoder(tok, text, torch.device("cpu"), torch.float32)
E0 = today("")


def rows(prompt, clean, weights):
    """The embedding of `prompt` must be that of `clean`, with the rows in `weights` scaled away from the empty prompt."""
    e, n = enc(prompt)
    ref = today(clean)
    want = ref.clone()
    for i, w in weights.items():
        want[0, i] = E0[0, i] + w * (ref[0, i] - E0[0, i])
    same = [i for i in range(77) if i not in weights]
    n_ref = len(tok(clean, add_special_tokens=False).input_ids) + 2
    check(f"embed {prompt!r}: weighted rows", torch.allclose(e, want, atol=1e-5) and all(not torch.equal(e[0, i], ref[0, i]) for i in weights))
    check(f"embed {prompt!r}: other rows untouched", torch.equal(e[0, same], ref[0, same]))
    check(f"embed {prompt!r}: token count", n == n_ref, f"{n} != {n_ref}")


# ---------------------------------------------------------------- embedding maths
for p in ["a photo of a forest", "blue-green sea, sci-fi city", "a cat (sleeping) on a mat", "wow!!! (really) - 100% f/1.8", "", "word " * 200]:
    check(f"no marks = today's embedding: {p[:30]!r}", torch.equal(enc(p)[0], today(p)))
check("escapes only = today's embedding of the plain text", torch.equal(enc("c\\+\\+ code")[0], today("c++ code")))
check("marks with a net weight of 1 still leave the text", torch.equal(enc("a (cat:1.0) on a mat")[0], today("a cat on a mat")))
check("emph_up 1 switches emphasis off without encoding the signs", torch.equal(enc("a red++ ball", 1.0, 0.9)[0], today("a red ball")))
rows("a red+++ ball", "a red ball", {2: 1.331})
rows("+++red ball", "red ball", {1: 1.331})
rows("(purple haze)++ raining bananas", "purple haze raining bananas", {1: 1.21, 2: 1.21})
rows("calm-- sea", "calm sea", {1: 0.81})
rows("a red++, ball! (wet street)-.", "a red, ball! wet street.", {2: 1.21, 6: 0.9, 7: 0.9})
rows("(a (red)++ sports car)1.3 in fog--, 4k!", "a red sports car in fog, 4k!", {1: 1.3, 2: 1.573, 3: 1.3, 4: 1.3, 6: 0.81})
check("prefix and suffix forms agree", torch.equal(enc("a +++red ball")[0], enc("a red+++ ball")[0]))
check("weight 0 gives the empty prompt's row", torch.allclose(enc("a (red)0 ball")[0][0, 2], E0[0, 2], atol=1e-6))
long = "word " * 100 + "red++"
check("marks past 77 tokens are cut off without error", torch.equal(enc(long)[0], today("word " * 100 + "red")) and enc(long)[1] == 77)
e_up = enc("a red+ ball", 1.5, 0.9)[0]
check("emph_up changes the weight", torch.allclose(e_up[0, 2], E0[0, 2] + 1.5 * (today("a red ball")[0, 2] - E0[0, 2]), atol=1e-5))

before = enc.passes
for _ in range(3):
    enc("a red+++ ball"); enc("a photo of a forest")
check("cached texts run no encoder pass", enc.passes == before)
small = PromptEncoder(tok, text, torch.device("cpu"), torch.float32, size=4)
for i in range(6):
    small(f"prompt {i}")
n0 = small.passes; small("prompt 5"); small("prompt 2"); n1 = small.passes; small("prompt 0")
check("cache keeps the newest texts and drops the oldest", len(small.cache) == 4 and n1 == n0 and small.passes == n1 + 1)
check("the cache holds at least 64 texts", enc.size >= 64)

# ---------------------------------------------------------------- engine: set_prompt and live modulation (no models loaded)
eng = SDTurboStream.__new__(SDTurboStream)
eng.cfg, eng.tok, eng.text, eng.encode = SDConfig(), tok, text, PromptEncoder(tok, text, torch.device("cpu"), torch.float32)
eng.prompt, eng._emb, eng._mod, eng._mix_key, eng._mix_emb = "", None, {}, None, None
eng.set_prompt("a red++ ball")
check("set_prompt keeps the text as typed", eng.prompt == "a red++ ball" and eng._text[2] == 5)
check("set_prompt uses the weighted embedding", torch.equal(eng._emb, enc("a red++ ball", eng.cfg.emph_up, eng.cfg.emph_down)[0]))
check("no modulation: the prompt's own embedding", eng._cond_emb() is eng._emb)
eng.apply_mod({"prompt_b": "a blue cube", "mix": 0.25, "strength": 7, "control_scale": -1, "junk": 1})
a, b = enc("a red++ ball", eng.cfg.emph_up, eng.cfg.emph_down)[0], enc("a blue cube")[0]
check("mod: values are clamped", eng._mod["strength"] == 1.0 and eng._mod["control_scale"] == 0.0 and "junk" not in eng._mod)
check("mod: mix blends the two prompts", torch.allclose(eng._cond_emb(), a + 0.25 * (b - a), atol=1e-6))
eng.apply_mod({"prompt_b": "a blue cube", "mix": 0.5, "suffix": "at night--"})
a2, b2 = enc("a red++ ball, at night--", eng.cfg.emph_up, eng.cfg.emph_down)[0], enc("a blue cube, at night--", eng.cfg.emph_up, eng.cfg.emph_down)[0]
check("mod: suffix is added to both prompts, marks and all", torch.allclose(eng._cond_emb(), a2 + 0.5 * (b2 - a2), atol=1e-6))
n0 = eng.encode.passes
for mix in (0.1, 0.9, 0.5, 0.1, 1.0, 0.0):
    eng.apply_mod({"prompt_b": "a blue cube", "mix": mix, "suffix": "at night--"}); eng._cond_emb()
check("mod: a moving mix runs no encoder pass", eng.encode.passes == n0)
eng.apply_mod({"prompt_b": "a blue cube", "mix": 1.0})
check("mod: mix 1 is prompt_b", torch.equal(eng._cond_emb(), b))
eng.apply_mod({"mix": 0.7})
check("mod: mix without prompt_b does nothing", eng._cond_emb() is eng._emb)
eng.apply_mod({"prompt_b": "a blue cube", "mix": 0.5}); eng.set_prompt("a green tree")
a3 = enc("a green tree")[0]
check("mod: a new prompt keeps the modulation", torch.allclose(eng._cond_emb(), a3 + 0.5 * (b - a3), atol=1e-6))
eng.apply_mod({})
check("mod: cleared", eng._cond_emb() is eng._emb and eng._mod == {})

# ---------------------------------------------------------------- the real tokenizer, when there is one
if args.tokenizer:
    from transformers import CLIPTokenizer
    real = CLIPTokenizer.from_pretrained(args.tokenizer, subfolder="tokenizer")
    for prompt in list(PARSE) + ["a red++, ball! (wet street)-.", "(x)!, y+", "it's+ a dog's (life)1.2!!"]:
        pieces = parse_emphasis(prompt)
        ids = [i for t, _ in pieces for i in real(t, add_special_tokens=False).input_ids]
        check(f"real tokenizer, same ids as the plain text: {prompt!r}", ids == real(plain_text(pieces), add_special_tokens=False).input_ids)
    renc = PromptEncoder(real, None, torch.device("cpu"), torch.float32)
    renc._run = lambda ids: ids                      # no encoder: look at the ids and the count only
    check("real tokenizer: '!' is not counted as padding", renc._plain("wow!!! a cat!")[1] == len(real("wow!!! a cat!").input_ids))
else:
    print("skip real-tokenizer checks (pass --tokenizer or set EMPH_TOKENIZER)")

print(f"\n{'FAILED: ' + str(len(FAILS)) if FAILS else 'all passed'}")
sys.exit(1 if FAILS else 0)
