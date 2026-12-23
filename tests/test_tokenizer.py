import os
import subprocess
import sys
import time

import pytest

from minibpe import Tokenizer, train

HERE = os.path.dirname(__file__)
SAMPLE = os.path.join(HERE, "..", "data", "sample.txt")


@pytest.fixture(scope="module")
def sample_text():
    with open(SAMPLE, encoding="utf-8") as f:
        return f.read()


@pytest.fixture(scope="module")
def tok(sample_text):
    return train(sample_text, 400)


@pytest.mark.parametrize("text", [
    "",
    "hello world",
    "  leading and trailing spaces  ",
    "line one\nline two\r\n\ttabbed",
    "caf\u00e9 na\u00efve \u00fcber \u4f60\u597d \u043f\u0440\u0438\u0432\u0435\u0442",
    "party \U0001f389 time \U0001f680\U0001f680",
    "numbers 12345 and symbols !?#$%^&*()",
])
def test_round_trip(tok, text):
    assert tok.decode(tok.encode(text)) == text


def test_empty_string_gives_no_tokens(tok):
    assert tok.encode("") == []


def test_untrained_text_still_round_trips():
    # a tokenizer with zero merges is just bytes
    plain = train("abc", 256)
    s = "anything \U0001f600 at all"
    assert plain.encode(s) == list(s.encode("utf-8"))
    assert plain.decode(plain.encode(s)) == s


def test_training_is_deterministic(sample_text):
    a = train(sample_text, 350)
    b = train(sample_text, 350)
    assert a.merges == b.merges


def test_compression_improves_with_vocab(sample_text):
    sizes = [256, 300, 400, 600]
    lengths = [len(train(sample_text, v).encode(sample_text)) for v in sizes]
    assert lengths == sorted(lengths, reverse=True)
    assert lengths[0] == len(sample_text.encode("utf-8"))
    assert lengths[-1] < lengths[0] * 0.7


def test_save_and_load(tok, tmp_path):
    path = tmp_path / "tok.json"
    tok.save(path)
    again = Tokenizer.load(path)
    text = "The bakery on the corner opens early."
    assert again.merges == tok.merges
    assert again.encode(text) == tok.encode(text)


def test_vocab_size_below_256_is_rejected():
    with pytest.raises(ValueError):
        train("hello", 100)


def test_training_speed_2000_merges():
    # build ~50 KB by shuffling sample words so there is plenty of variety
    import random
    with open(SAMPLE, encoding="utf-8") as f:
        words = f.read().split()
    rng = random.Random(1)
    text = " ".join(rng.choice(words) for _ in range(9000))
    start = time.time()
    t = train(text, 256 + 2000)
    assert time.time() - start < 30
    assert len(t.merges) > 500
    assert t.decode(t.encode(text[:2000])) == text[:2000]


def test_cli_flow(tmp_path):
    tokfile = str(tmp_path / "t.json")
    run = lambda *a: subprocess.run([sys.executable, "-m", "minibpe", *a], capture_output=True,
                                    text=True, cwd=os.path.join(HERE, ".."))
    r = run("train", SAMPLE, "--vocab", "300", "--out", tokfile)
    assert r.returncode == 0, r.stderr
    r = run("encode", "the river", "--tok", tokfile)
    ids = r.stdout.split()
    r = run("decode", *ids, "--tok", tokfile)
    assert r.stdout.strip() == "the river"
    r = run("stats", SAMPLE, "--tok", tokfile)
    assert "bytes per token" in r.stdout
    out = str(tmp_path / "v.html")
    r = run("viz", "a <b> & c", "--tok", tokfile, "--out", out)
    page = open(out, encoding="utf-8").read()
    assert "&lt;" in page and "<b>" not in page.split('id="out"')[1].split("</div>")[0]
