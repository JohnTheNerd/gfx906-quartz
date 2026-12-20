"""Exercise OpenAI tool history and replay diagnostics without a model or GPU."""
import os
from unittest.mock import patch

from check_nemochonk_quality import first_difference, repeated_tail
import quartz_server as q


class Capture:
    def render(self, **args):
        assert args["bos_token"] == "<s>" and args["eos_token"] == "</s>"
        return args["messages"]


eng = q.Engine.__new__(q.Engine)
eng.arch = "nemochonk"
eng.template = Capture()
history = [{"role": "user", "content": "Update the preview"}]
for i, name in enumerate(("Read", "Read", "Edit")):
    call = {"id": str(i), "type": "function", "function": {"name": name, "arguments": "{}"}}
    history.extend([{"role": "assistant", "content": "Updating the preview"},
                    {"role": "assistant", "content": None, "tool_calls": [call]},
                    {"role": "tool", "tool_call_id": str(i), "content": "ok"}])
history = q.normalize_messages(history)
with patch.dict(os.environ, QZ_NC_NATIVE_TURNS="0"):
    legacy = eng.render(history)
    assert sum(m["role"] == "user" for m in legacy) == 3
    assert eng.render(history, preserve_turns=True) == history
with patch.dict(os.environ, QZ_NC_NATIVE_TURNS="1"):
    assert eng.render(history) == history
    assert eng.render(history[:1]) == history[:1]

dialect = q.dialects.for_arch("nemochonk")
for text, expected, n_calls in [
    ('[THINK]plan[/THINK]\n{"title":"Local CSS"}', '{"title":"Local CSS"}', 0),
    ('[THINK]plan[/THINK]\nChecking[TOOL_CALLS]Read[ARGS]{}', 'Checking', 1),
]:
    r, c, calls = dialect.parse(text, False, True)
    assert (r, c, len(calls)) == ("plan", expected, n_calls)
    parts = [[], [], []]
    stream = dialect.stream(False, True, lambda t: parts[0].append(t) or True,
                            lambda t: parts[1].append(t) or True, lambda v: parts[2].extend(v) or True)
    for ch in text:
        assert stream.feed(ch)
    stream.close()
    assert ("".join(parts[0]), "".join(parts[1]), len(parts[2])) == (r, c, n_calls)

assert first_difference([1], [1]) is None
assert first_difference([1, 2], [1]) == 1
assert first_difference([1, 2], [1, 3]) == 1
assert repeated_tail([7] + [1, 2, 3] * 20) == "60 tokens (period 3)"
assert repeated_tail([1] * 31) == repeated_tail(list(range(100))) == "-"
print("PASS NemoChonk history, title and tool parsing, token comparisons and repeated tails")
