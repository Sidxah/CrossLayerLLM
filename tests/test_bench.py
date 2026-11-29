"""The hand-written decode loop must produce the same tokens as model.generate().

If it does, the loop is a correct greedy decoder and its timings mean something.
Run with:  python -m pytest
"""

import torch

from crosslayer.bench import generate_timed, load_model, make_prompt

TINY_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def test_decode_loop_matches_generate():
    tokenizer, model = load_model(TINY_MODEL, "cpu")
    prompt = make_prompt(tokenizer, batch=2, context=48, device="cpu")
    assert prompt.shape == (2, 48)

    tokens, ttft, step_times = generate_timed(model, prompt, new_tokens=12)

    # Plain greedy, like our loop: no sampling, no repetition penalty (some
    # models, e.g. Qwen, set one in their generation config), and no stop at
    # end-of-sequence (min_new_tokens). There is no padding; the mask only
    # silences a warning.
    reference = model.generate(
        prompt, attention_mask=torch.ones_like(prompt),
        max_new_tokens=12, min_new_tokens=12,
        do_sample=False, repetition_penalty=1.0,
    )
    assert torch.equal(tokens, reference[:, 48:])
    assert ttft > 0 and len(step_times) == 11
