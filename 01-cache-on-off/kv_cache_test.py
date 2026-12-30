"""Same model, same prompt, same answer: once with the KV cache, once without it."""
import statistics, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
NEW_TOKENS = 200
ROUNDS = 3
torch.set_num_threads(4)

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()

text = tok.apply_chat_template(
    [{"role": "system", "content": "You are Caramel AI, a helpful assistant."},
     {"role": "user", "content": "Explain, step by step and in detail, how a bank checks a loan application."}],
    tokenize=False, add_generation_prompt=True)
prompt = tok(text, return_tensors="pt").input_ids


@torch.inference_mode()
def generate(use_cache):
    ids, cache, times = prompt, None, []
    step_input = prompt
    for _ in range(NEW_TOKENS):                      # fixed length, so both runs do the same work
        t = time.perf_counter()
        out = model(step_input, cache=cache, use_cache=use_cache, logits_to_keep=1)
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        times.append(time.perf_counter() - t)
        ids = torch.cat([ids, nxt], dim=1)
        if use_cache:
            cache, step_input = out.cache, nxt   # only the new token goes in
        else:
            step_input = ids                               # the whole text goes in again
    return ids, times, cache


def cache_bytes(cache):
    return sum(l.keys.nbytes + l.values.nbytes for l in cache.layers)


generate(True)                                       # warm-up, not counted
runs = {True: [], False: []}
for r in range(ROUNDS):                              # alternate, so background load hits both
    for mode in (True, False):
        ids, times, cache = generate(mode)
        runs[mode].append(times)
        if mode:
            ids_on, size, seq = ids, cache_bytes(cache), cache.get_seq_length()
        else:
            ids_off = ids
        print(f"round {r+1} cache={'on ' if mode else 'off'} total {sum(times):6.2f} s", flush=True)

print(f"\nprompt tokens {prompt.shape[1]}, new tokens {NEW_TOKENS}")
print("same answer with and without cache:", torch.equal(ids_on, ids_off))
med = lambda mode, a, b: 1000 * statistics.median(statistics.mean(t[a:b]) for t in runs[mode])
for mode in (True, False):
    total = statistics.median(sum(t) for t in runs[mode])
    print(f"cache {'on ' if mode else 'off'}: median total {total:6.2f} s, {NEW_TOKENS/total:5.1f} tokens/s | "
          f"first token {med(mode,0,1):6.1f} ms | tokens 2-21 {med(mode,1,21):6.1f} ms each | last 20 {med(mode,-20,None):6.1f} ms each")
print(f"cache size: {size/1e6:.2f} MB for {seq} tokens = {size/seq/1024:.1f} KB per token")
c = model.config
kv = 2 * c.num_hidden_layers * c.num_key_value_heads * (c.hidden_size // c.num_attention_heads) * 4
print(f"formula   : 2 x {c.num_hidden_layers} layers x {c.num_key_value_heads} KV heads x {c.hidden_size//c.num_attention_heads} head dim x 4 bytes = {kv/1024:.1f} KB per token")
