import ast
import base64
import json
from chat_tokens import ASSETS, FILES, sha


def reference():
    for name, (_, length, h) in FILES.items():
        p = ASSETS / name
        if p.stat().st_size != length or sha(p) != h:
            raise ValueError("wrong pinned file " + name)
    import tiktoken

    if tiktoken.__version__ != "0.12.0":
        raise ValueError("wrong tiktoken version")
    ranks = {
        base64.b64decode(b, validate=True): int(n)
        for b, n in (l.split() for l in (ASSETS / "tiktoken.model").read_bytes().splitlines())
    }
    if len(ranks) != 248044 or set(ranks.values()) != set(range(len(ranks))):
        raise ValueError("unexpected BPE ranks")
    cfg = json.loads((ASSETS / "tokenizer_config.json").read_bytes())
    known = {int(i): v["content"] for i, v in cfg["added_tokens_decoder"].items()}
    sp = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(248044, 248320)}
    # Extract the official class's literal pattern, without importing HF or remote loaders.
    mod = ast.parse((ASSETS / "tokenization_qwen4.py").read_bytes())
    cls = next(c for c in mod.body if isinstance(c, ast.ClassDef) and c.name == "Qwen4Tokenizer")
    pat = next(
        ast.literal_eval(n.value)
        for n in cls.body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "pat_str"
    )
    assert pat == cfg["pretokenize_regex"] and sp["<|im_end|>"] == 248046
    return tiktoken.Encoding(name="blackjack-qwen4-reference", pat_str=pat, mergeable_ranks=ranks, special_tokens=sp)
