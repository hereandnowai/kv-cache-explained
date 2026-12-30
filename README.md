# KV cache: the same AI, the same answer, about 5 times faster

A small, repeatable test by **[HERE AND NOW AI](https://hereandnowai.com)** · *AI is Good*

The code behind our video about the KV cache on the
[HERE AND NOW AI YouTube channel](https://youtube.com/@hereandnow_ai).

An AI writes one token (roughly a word or a part of a word) at a time, and before each one it looks back at everything so far.
The **KV cache** keeps the notes it made about the earlier tokens, their keys and values, so it doesn't have to make them again.

| Folder or file | What it shows |
|---|---|
| `01-cache-on-off/kv_cache_test.py` | One small open-weight model answers one question twice: with the cache and without it. It times every token and checks that both answers are the same. |
| `01-cache-on-off/output.txt` | The output of our own run |
| `cost_model.py` | Our estimate of what 1,000, 100,000 and 1 million daily users need and cost, with every assumption at the top |
| `cost_model_output.txt` | The output of that estimate |
| `cost_check.py` | Pay per token, rent or own: how busy a server must be before renting is cheaper |
| `cost_check_output.txt` | The output of that check |

## Run it
You need [uv](https://docs.astral.sh/uv/getting-started/installation/), git and an internet connection for the first run. No GPU needed.

```sh
git clone https://github.com/hereandnowai/kv-cache-explained
cd kv-cache-explained
uv venv --python 3.12
uv pip install -r requirements.txt
uv run --no-project python 01-cache-on-off/kv_cache_test.py
uv run --no-project python cost_model.py
uv run --no-project python cost_check.py
```

The first run downloads the model, [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), from Hugging Face.
`cost_model.py` and `cost_check.py` download nothing.

## Expected output
This is our run (three rounds each way, 200 new tokens):

```text
round 1 cache=on  total   2.76 s
round 1 cache=off total  14.51 s
round 2 cache=on  total   2.70 s
round 2 cache=off total  14.24 s
round 3 cache=on  total   2.84 s
round 3 cache=off total  14.75 s

prompt tokens 41, new tokens 200
same answer with and without cache: True
cache on : median total   2.76 s,  72.6 tokens/s | first token   42.5 ms | tokens 2-21   13.7 ms each | last 20   13.5 ms each
cache off: median total  14.51 s,  13.8 tokens/s | first token   44.1 ms | tokens 2-21   42.5 ms each | last 20  102.1 ms each
cache size: 5.90 MB for 240 tokens = 24.0 KB per token
formula   : 2 x 24 layers x 2 KV heads x 64 head dim x 4 bytes = 24.0 KB per token
```

What to look for:
- **With the cache, each token takes about the same time** from start to end. Only the newest token goes into the model.
- **Without it, the tokens get slower and slower,** because the whole text goes in again and keeps growing.
- **The answer is the same.** The cache changes the speed, not the words.
- **The cache takes memory,** and it grows with every token. That is the catch, and it is why many users at once need a lot of it.

## Your times will be different
We ran this on an Apple M4 Max laptop with four threads and nothing else running. A slower or busier computer needs longer: with other work
running, the same test took 5.36 s with the cache and 39.60 s without it on this same laptop. So compare your two times with each
other, not with ours. The gap also depends on the length: the longer the text, the more the cache saves.
The cache size per token should match ours, because it depends on the model and not on the computer.

This is one small model, one question and one fixed length. It shows how the idea works; it is not a benchmark of large models.

## About the cost estimate
`cost_model.py` is an estimate, not a quote. It uses list prices read in December 2026, one model (gpt-oss-120b), and our own assumptions:
5 questions per user per day, 1,000 tokens in and 250 out, and a busiest moment at 4 times the average. Staff, storage and network
are not included. Prices change, so put in today's numbers before you plan anything with it.

## License and credits
Our code: MIT. The model has its own license, see its [model page](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
This is an independent test. HERE AND NOW AI is not affiliated with the companies and projects named here.

Questions or a project in mind? [hereandnowai.com](https://hereandnowai.com) · info@hereandnowai.com
