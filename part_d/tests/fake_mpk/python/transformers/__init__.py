class _Enc:
    def __init__(self, ids):
        self.input_ids = ids


class _Tok:
    def __call__(self, texts, **kw):
        if isinstance(texts, str):
            return _Enc([1 + (ord(c) % 200) for c in texts] or [1])
        return _Enc([[1 + (ord(c) % 200) for c in t] or [1] for t in texts])

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        return "".join(f"<{m['role']}>{m['content']}" for m in msgs) + "<assistant>"

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(i) for i in ids[:8]) + (" ..." if len(ids) > 8 else "")


class AutoTokenizer:
    @staticmethod
    def from_pretrained(name):
        return _Tok()
