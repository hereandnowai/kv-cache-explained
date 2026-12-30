"""Is paying per token really cheaper than renting GPUs? Same model, same traffic, changed one thing at a time.
Official list prices read 28-29 Dec 2026. gpt-oss-120b. MLPerf's speed test uses 5,000 tokens in / 1,250 out, the same 4:1 mix as our example."""
import math
IN, OUT, H = 1000, 250, 730
API = {"Google Cloud": (0.09, 0.36), "Azure": (0.15, 0.60)}                       # open model, $ per 1M tokens
CLOSED = {"Claude Sonnet 5.6": (2, 10), "Claude Opus 5.6": (4, 20)}               # large closed models
H200, B200 = 24103, 71588                                                         # tokens/s per 8-GPU server, MLPerf v6.0 server scenario
SERVERS = {"H200 on demand, AWS": (H200, 63.296), "H200 reserved 3 years, Azure": (H200, 42.22), "H200 on demand, Runpod": (H200, 8*5.29),
           "B200 on demand, AWS": (B200, 113.9328), "B200 3-year commitment, Google": (B200, 56.7072)}
month = lambda users, p: users*5*30*(IN*p[0]+OUT*p[1])/1e6
def servers(users, tps, peak=4, safe=.5, spare=1):
    return math.ceil(users*5/86400*peak*OUT/(tps*safe))+spare
print("A. OUR EXAMPLE, 1 million users a day, busy moment 4x average, half speed, 1 spare")
for n,p in {**API, **CLOSED}.items(): print(f"   pay per token  {n:32s} ${month(1e6,p):>11,.0f} a month")
for n,(tps,d) in SERVERS.items():
    k=servers(1e6,tps); use=1e6*5/86400*OUT/(k*tps); print(f"   rent           {n:32s} ${k*d*H:>11,.0f} a month   {k} servers, used {use:.0%} on average")
print("B. HOW BUSY must one server be, day and night, before renting is cheaper than paying per token for the SAME model?")
for n,(tps,d) in SERVERS.items():
    print(f"   {n:32s}", "  ".join(f"vs {a}: {d/(tps*3600/1e6*(p[1]+p[0]*IN/OUT)):.0%}" for a,p in API.items()))
print("C. SERVER FULL day and night: what the same tokens cost, per month")
for n in ("H200 on demand, AWS","B200 3-year commitment, Google"):
    tps,d=SERVERS[n]; tok=tps*3600*H/1e6; print(f"   {n:32s} rent ${d*H:,.0f}   per token "+", ".join(f"{a} ${tok*(p[1]+p[0]*IN/OUT):,.0f}" for a,p in API.items()))
