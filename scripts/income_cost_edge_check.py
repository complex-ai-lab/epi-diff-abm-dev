#!/usr/bin/env python
"""Check that scripts/income_cost.py rebuilds exactly the work (occ) edges the engine keeps, for every
work state, including the CF 99 selective states (essential closed / non-essential open, and so on).

Runs main.py in-process for one iteration of a test CF 99 spec that cycles through every work state, plus
built-in CF 4 (all closed) and 19 (non-essential closed), with apply_intervention_fast wrapped to record a
checksum of the kept occ edges at every step. The engine source is not changed. Prints PASS / FAIL per CF.
(Port of COVID-ABM/epi-diff-abm-dev/results/Nature_run/p0/closure_cost_edge_check.py.)

Usage (repo root, GPU node; the config must have R_T, INITIAL_INFECTED and K set, or set CF_PARAM_FILE):
  CONFIG=reference_results_simple/01031/config_01031.yaml FIPS=01031 .venv/bin/python scripts/income_cost_edge_check.py
"""
import os
import runpy
import sys
import tempfile

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
FIPS = os.environ.get("FIPS", "01031")
os.environ["ABM_CONFIG"] = os.path.abspath(os.environ.get("CONFIG", "config.yaml"))
tmp = tempfile.mkdtemp(prefix="income_cost_edge_check_")
spec = os.path.join(tmp, "edge_check.yaml")
open(spec, "w").write("""name: edge_check
school: flipped
work:
  - {from: 2020-11-01, to: 2020-11-30, value: {essential: closed, nonessential: open}}
  - {from: 2020-12-01, to: 2020-12-31, value: {essential: open, nonessential: closed}}
  - {from: 2021-01-01, to: 2021-01-31, value: {essential: closed, nonessential: closed}}
  - {from: 2021-02-01, to: 2021-02-28, value: {essential: open, nonessential: open}}
  - {from: 2021-03-01, value: closed}
""")
CTS = [99, 4, 19]
os.environ.update(CF_TYPES=",".join(map(str, CTS)), CF_ITERS="1", CF_SPEC=spec, GENERATING_COUNTERFACTUAL="true",
                  R_SPLINE="0", CF_OUTPUT_DIR=tmp)

from covid_abm.substeps.new_transmission import transition as tr  # noqa: E402
import income_cost as ic  # noqa: E402

rec = []
_orig = tr.NewTransmission.apply_intervention_fast


def wrapped(self, intervention, edges, t=0, net_id="net", essential_edge_mask=None, nonessential_intervention=1):
    out = _orig(self, intervention, edges, t, net_id, essential_edge_mask, nonessential_intervention)
    if net_id == "occ":
        md = self.config["simulation_metadata"]
        rec.append((int(md["COUNTERFACTUAL_TYPE"]), int(md.get("_cf_iter", 0)), int(t), int(self._net_t(t)),
                    int(self.burn_in_days), int(md["random_seed"])) + ic_checksum(out))
    return out


def ic_checksum(edges):
    h = edges[:, 0].long() * 1000003 + edges[:, 1].long()
    return int(edges.size(0)), int(h.sum().item()), int((h * h).sum().item())


tr.NewTransmission.apply_intervention_fast = wrapped
sys.argv = ["main.py", FIPS]
runpy.run_path("main.py", run_name="__main__")

eng = pd.DataFrame(rec, columns=["ct", "run", "t", "net_day", "burn_in", "seed", "n", "s1", "s2"])
eng = eng.drop_duplicates(["ct", "run", "t"], keep="last")
T = int(eng.t.max()) + 1
ic.IV_PATH = f"{REPO}/populations/pop{FIPS}/intervention.csv"
iv = pd.read_csv(ic.IV_PATH).sort_values("t")
iv = iv[iv.t < T].reset_index(drop=True)
burn = int(open(f"populations/pop{FIPS}/burnin_days.txt").read().strip())
c = ic.county_inputs(FIPS, burn, T - burn)
net_dir = os.environ.get("NETWORKS_DIR") or "data/networks/covid_output_p0"
net_dir = net_dir if os.path.isabs(net_dir) else os.path.join(REPO, net_dir)
if not os.path.isdir(f"{net_dir}/{FIPS}/mobility_networks/occnets"):
    net_dir = ic.SCRATCH_NETWORKS
rb = ic.EdgeRebuilder(FIPS, int(eng.seed.iloc[0]), burn, T - burn, net_dir, c["ess_code"])
bad = 0
for ct in CTS:
    L, desc = ic.levers(ct, iv, T, tmp, spec if ct == 99 else None, 0, True)
    sub = eng[eng.ct == ct]
    mism, seen = 0, set()
    for r in sub.itertuples():
        row = L.iloc[r.t]
        st = ("sel", int(row.work_ess), int(row.work_noness)) if row.selective else ("all", int(row.work_ess))
        seen.add(st)
        kept, _, _ = rb.kept(r.run, r.t, [st])
        _, edges, _, _ = rb.net(r.t)
        mine = (rb.net(r.t)[0],) + ic_checksum(edges[kept[st]])
        if r.burn_in != burn or mine != (r.net_day, r.n, r.s1, r.s2):
            mism += 1
            if mism <= 3:
                print(f"[edge_check] CF {ct} t={r.t} {st}: engine {(r.net_day, r.n, r.s1, r.s2)} rebuilt {mine}")
    bad += mism > 0 or sub.empty
    print(f"[edge_check] CF {ct} ({desc}): {len(sub)} steps, states {sorted(seen)}, {mism} mismatches -- "
          f"{'PASS' if mism == 0 and not sub.empty else 'FAIL'}", flush=True)
sys.exit(1 if bad else 0)
