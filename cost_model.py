"""What do 1,000 / 100,000 / 1,000,000 daily users need and cost? Every assumption is here, on purpose.
List prices read 28 Dec 2026 at the official sources. Output is an estimate, not a quote."""
import math

# --- assumptions (ours) ---
ASKS, TOK_IN, TOK_OUT = 5, 1000, 250   # questions per user per day, tokens in and out per question
PEAK = 4                               # busiest moment vs. the daily average
SAFE = 0.5                             # plan on half of the benchmark speed
SECONDS_PER_ANSWER = 10
DAYS, HOURS = 30, 730
# --- sources ---
SERVER_TOKS = 24103                    # gpt-oss-120b, 8x H200, MLPerf v6.0 server scenario (Red Hat submission)
API = {"Azure (global)": (0.15, 0.60), "Google Cloud": (0.09, 0.36)}   # $ per 1M tokens in, out
SERVER = {"AWS p5en.48xlarge": 63.296, "Azure ND96isr H200 v5": 84.80}  # $ per hour, 8x H200
ONE_GPU = 6.88                         # AWS p5.4xlarge, 1x H100, $ per hour
# gpt-oss-120b: 18 full layers + 18 layers that keep only the last 128 tokens; 8 KV heads x 64; 16-bit cache assumed
LAYER = 2 * 8 * 64 * 2
kv = lambda t: LAYER * (18 * t + 18 * min(t, 128))

per_chat = kv(TOK_IN + TOK_OUT)
print(f"KV cache per active chat ({TOK_IN+TOK_OUT} tokens): {per_chat/2**20:.0f} MiB\n")
for users in (1_000, 100_000, 1_000_000):
    asks = users * ASKS
    rps = asks / 86400 * PEAK
    toks = rps * TOK_OUT
    need = toks / (SERVER_TOKS * SAFE)
    active = rps * SECONDS_PER_ANSWER
    print(f"{users:,} daily users: {asks:,} questions/day, peak {rps:.1f}/s, {toks:,.0f} output tokens/s")
    print(f"  active chats at peak ~{active:,.0f}, KV cache ~{active*per_chat/2**30:,.1f} GiB")
    for n, (i, o) in API.items():
        print(f"  pay per token, {n}: ${asks*DAYS*(TOK_IN*i+TOK_OUT*o)/1e6:,.0f}/month")
    if need < 1/8:
        print(f"  own model, 2 single-GPU machines (1 spare): ${2*ONE_GPU*HOURS:,.0f}/month")
    else:
        k = math.ceil(need) + 1
        for n, p in SERVER.items():
            print(f"  own model, {k} servers (1 spare), {n}: ${k*p*HOURS:,.0f}/month")
    busy = users * 0.10                                  # NVIDIA sizing example: 10% active at the same moment
    k = math.ceil(busy * TOK_OUT / SECONDS_PER_ANSWER / (SERVER_TOKS * SAFE)) + 1
    print(f"  STRESS CASE, 10% of users at the same moment: {busy:,.0f} active, KV cache ~{busy*per_chat/2**30:,.0f} GiB, {k} servers\n")
