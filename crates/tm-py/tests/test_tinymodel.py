"""End-to-end Python verification for tinymodel PyO3 abi3 bindings (`F-22`)."""

import json
import os
import tempfile
import tinymodel as tm

assert tm.__version__ == "0.1.0"

# 1. Tool-calling parser (streaming byte-by-byte vs whole)
raw_xml = (
    "<think>checking</think>\n\n"
    "<tool_call>\n<function=get_weather>\n"
    "<parameter=city>\n北京\n</parameter>\n"
    "<parameter=celsius>\nTrue\n</parameter>\n"
    "</function>\n</tool_call>"
)
whole = json.loads(tm.parse_tool_calls(raw_xml, format="xml_function"))
assert whole[0] == {"type": "reasoning", "text": "checking"}, whole
assert whole[1]["type"] == "tool_call"
assert whole[1]["name"] == "get_weather"
assert whole[1]["arguments"] == {"city": "北京", "celsius": True}

parser = tm.StreamingToolParser(format="xml_function")
stream_events = []
for b in raw_xml.encode("utf-8"):
    stream_events.extend(json.loads(parser.feed_bytes(bytes([b]))))
stream_events.extend(json.loads(parser.finish()))
tool_evs = [e for e in stream_events if e["type"] == "tool_call"]
assert len(tool_evs) == 1 and tool_evs[0]["arguments"] == {"city": "北京", "celsius": True}

# 2. Standalone ChatTemplate
ct = tm.ChatTemplate(
    "{% for m in messages %}{{ '[' + m.role + '] ' + m.content + '\n' }}{% endfor %}{% if add_generation_prompt %}{{ '[assistant] ' }}{% endif %}"
)
rendered = ct.render(json.dumps([{"role": "user", "content": "hi"}]))
assert rendered == "[user] hi\n[assistant] ", repr(rendered)

# 3. Real GGUF models (SmolLM2-360M-Instruct & Qwen3.5-0.8B)
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
smol_path = os.path.join(repo_root, "models", "SmolLM2-360M-Instruct-Q4_0.gguf")
if os.path.exists(smol_path):
    model = tm.Model(smol_path, threads=4)
    assert model.arch == "llama"
    assert model.vocab_size > 10000
    ids = model.encode("Hello Python bindings!", add_bos=False)
    assert model.decode(ids) == "Hello Python bindings!"

    sess = model.session(max_ctx=256, kv_type="q8_0", prefix_cache_mib=16)
    # Drop `model` reference to verify Session safely keeps Arc<OwnedModelInner> alive!
    del model

    cached, evaluated = sess.prefill(ids)
    assert evaluated == len(ids) and cached == 0
    logits = sess.step(ids[0])
    assert len(logits) > 10000

    with tempfile.NamedTemporaryFile(suffix=".tmsess", delete=False) as tf:
        save_path = tf.name
    try:
        sess.save_state(save_path, ids)
        sess.reset()
        assert sess.pos == 0
        restored = sess.load_state(save_path)
        assert restored == ids
        assert sess.pos == len(ids) + 1
    finally:
        os.unlink(save_path)

    out = sess.generate("The capital of France is", max_tokens=8, sampler=tm.SamplerParams(temperature=0.0))
    assert len(out) > 0, "empty generate output"

    chat_resp = json.loads(
        sess.chat_json(
            json.dumps(
                {
                    "messages": [{"role": "user", "content": "Say hello in 3 words."}],
                    "max_tokens": 12,
                    "temperature": 0.0,
                }
            )
        )
    )
    assert chat_resp["object"] == "chat.completion"
    assert chat_resp["choices"][0]["message"]["content"]
    print("SmolLM2 Python chat:", repr(chat_resp["choices"][0]["message"]["content"]))

qwen35_path = os.path.join(repo_root, "models", "Qwen3.5-0.8B-Q4_0.gguf")
if os.path.exists(qwen35_path):
    qmodel = tm.Model(qwen35_path, threads=4)
    assert qmodel.arch == "qwen35"
    assert qmodel.tool_format == "xml_function"
    qsess = qmodel.session(max_ctx=256, kv_type="f16", prefix_cache_mib=16)
    resp = json.loads(
        qsess.chat_json(
            json.dumps(
                {
                    "messages": [{"role": "user", "content": "Reply OK."}],
                    "max_tokens": 10,
                    "temperature": 0.0,
                    "enable_thinking": False,
                }
            )
        )
    )
    assert resp["object"] == "chat.completion"
    print("Qwen3.5 Python chat:", repr(resp["choices"][0]["message"]["content"]))

print("ALL PYTHON BINDING TESTS PASSED!")
