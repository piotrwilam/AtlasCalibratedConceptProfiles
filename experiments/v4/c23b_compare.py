"""C23b (Paper 1 v4): separate carrier set from prompts in the removal test's change at the end.

C23 changed two things for the seven of the twelve in §6.2's test: the carrier set (v4, 480-prompt
profile) and the prompts the loss is read on (indented only). C23b reads the v1 sets on the same
indented prompts with the same 200 random masks (checked: identical draws and baselines). This
compares v1 (released ablation files), C23 and C23b per construct and over the 16.
Prints only; run after copying paper1_v4/c23b/ from Drive.
"""
import json, pathlib, numpy as np
from profilebattery.paths import data_root
from math import comb
V=data_root()/"validation"
V1=data_root()/"validation/ablation"
REFS=["pretrain_iter_0001000","pretrain_iter_0020000","pretrain_iter_0484865"]
SEVEN=["For","If","Import","ImportFrom","Try","While","With"]
def load(p): return json.load(open(p))["constructs"]
def eff(c): return c["current"]-c["random_mean"]
def rank(c):
    r=np.array(c["random_per_mask"]); return int(1+(r>=c["current"]).sum())
def sign_p(k,n): return sum(comb(n,i) for i in range(k,n+1))/2**n
for ref in REFS:
    v1=load(V1/f"FULL_{ref}.json"); a=load(V/f"paper1_v4/c23/FULL_{ref}.json"); b=load(V/f"paper1_v4/c23b/FULL_{ref}.json")
    print(f"== {ref}")
    for c in SEVEN:
        same=np.allclose(a[c]["random_per_mask"],b[c]["random_per_mask"])
        print(f"  {c:11} v1 {eff(v1[c]):+.3f} | v4 set {eff(a[c]):+.3f} r{rank(a[c]):>3} | v1 set {eff(b[c]):+.3f} r{rank(b[c]):>3} | rand-same {same} base {a[c]['baseline_nats']:.4f}/{b[c]['baseline_nats']:.4f} v1base {v1[c]['baseline_nats']:.4f}")
    for name,src in (("v1",None),("c23",a),("c23b",b)):
        effs=[eff(src[c]) if (src is not None and c in SEVEN) else eff(e) for c,e in v1.items()]
        k=sum(x>0 for x in effs); n=len(effs)
        print(f"  {name:5} n={n} median {np.median(effs):.3f} above {k}/{n} sign p {sign_p(k,n):.3f}")
