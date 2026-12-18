#!/usr/bin/env python
"""Income cost of a counterfactual run: sick cost, closure cost and total cost (USD) per run and day.

Ported from COVID-ABM/epi-diff-abm-dev/results/Nature_run/p0/edge_cost_county.py (+ closure_cost_edges.py),
plans/C_direct_Daily_Closure_Cost.md there. Same formula; what changed is that the work and school levers of
each day are read for ANY counterfactual: built-in CF types 1-30 (logic_map of transition.py, read from its
source so the two cannot drift), CF_START_DAY runs, and custom CF 99 specs (counterfactual_interventions.csv,
or the spec yaml itself via covid_abm/custom_cf.py). Selective work closures with either value on either side
(essential / non-essential) are costed as the engine applies them.

For county c, run i, day t of the scored window, sector s:
  V_s      = y_s * N_s                      sector day value (y: BEA 2019 value added per worker-day, N: agents)
  u_s(t)   = 0.649 * sum_a mix_{s,a} * I_a(t) / P_a      share of the sector's workers off sick
             (I_a(t): agents of age group a infectious on t = infected on t-E-I .. t-E-1, from the run's
              counterfactual_data<k>_age_incidence_raw.csv; E, I = EXPOSED_TO_INFECTED / INFECTED_TO_RECOVERED)
  C_sick   = sum_s V_s * u_s(t)
  C_closure= sum_s y_s (1 - g_s)(1 - u_s(t)) [ cg_s sch(t) + (N_s - cg_s sch(t)) delta_s(t) xbar_s(t) ]
             g_s     share of the sector's work that can be done from home (Dingel & Neiman 2020)
             delta_s 1 if the sector's workplaces are closed on day t under this CF, else 0
             xbar_s  mean home share of the sector's workers: x_j = clip(1 - (kept_j / contacts_j) / (1 - r_open), 0, 1)
                     from the work-network edges the engine keeps for (run i, day t), rebuilt on the GPU from the
                     engine's own common random numbers (no epidemic is re-run)
             cg_s    childcare (default on, --no-childcare to drop): in a household with a child (0-19) and no
                     non-working adult, one worker (drawn with seed 20261005 + FIPS) stays home on every
                     school-closed day sch(t) = 1; xbar_s is then the mean over the sector's other workers
  C_total  = C_sick + C_closure
  Y        = n_days * sum_s V_s                 the county's normal output over the scored window (for scale)

An all-open day costs no closure: removing r_open of the contacts is the normal, open-workplace state.

Usage (from the repo root, on a GPU node):
  .venv/bin/python scripts/income_cost.py --cf-dir results/01031/run/my_cf          # every CF found there
  .venv/bin/python scripts/income_cost.py --cf-dir results/01031/run --cf 7 --fips 01031
  .venv/bin/python scripts/income_cost.py --cf-dir DIR --cf 99 --cf-spec counterfactuals/my_cf.yaml
  .venv/bin/python scripts/income_cost.py --cf-dir DIR --cf 4 --cf-start-day 60

Inputs: <cf-dir>/counterfactual_data<k>_age_incidence_raw.csv (required), <cf-dir>/config_used.yaml (optional:
  FIPS, seed, E and I, networks dir), <cf-dir>/counterfactual_interventions.csv (CF 99, written by every CF 99
  run; else --cf-spec), populations/pop<FIPS>/{intervention.csv, burnin_days.txt},
  data/population_data/*/<FIPS>_population.csv, <networks>/<FIPS>/mobility_networks/occnets/<day>.{npz,pkl},
  data/econ/other_split_c24030.csv (ACS C24030 split of OTHER; national share for a county not in it).
Outputs (<out>, default <cf-dir>/income_cost/):
  cost_runs_cf<k>.csv     run, C_sick, C_closure, C_total, Y, N, n_days                       (USD, whole window)
  cost_summary_cf<k>.csv  per cost: mean, sd, p2.5, p97.5 over runs; also per resident and as days of output
  cost_daily_cf<k>.csv    run, t, date, school_closed, work_ess_closed, work_noness_closed, C_sick, C_closure, C_total
  cost_meta_cf<k>.json    every input and setting used
"""
import argparse
import ast
import glob
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from covid_abm.substeps.new_transmission import transition as _tr  # noqa: E402
from covid_abm.substeps.new_transmission.transition import (  # noqa: E402
    NewTransmission, ESSENTIAL_SECTORS, NON_ESSENTIAL_SECTORS, CF_SELECTIVE_OCC)
from covid_abm.custom_cf import CustomCF, CUSTOM_CF_TYPE  # noqa: E402

SIGMA = 0.649                 # share of infectious workers who miss work (plan section 3)
CC_SEED = 20261005            # childcare caregiver draw, seed + FIPS (as edge_cost_county.py)
SECTORS = sorted(ESSENTIAL_SECTORS | NON_ESSENTIAL_SECTORS)
# y ($/worker/day, BEA 2019 TVA105-A value added / NIPA 6.4D employees / 365) and g (Dingel & Neiman 2020
# Table 3, wage-weighted); copied from edge_cost_county.py (sources: plans/C_direct_Daily_Closure_Cost.md s3)
Y = dict(AGRICULTURE=317, MINING=1195, UTILITIES=1655, CONSTRUCTION=341, MANUFACTURING=485,
         WHOLESALETRADE=601, RETAILTRADE=222, TRANSPORTATION=339, INFORMATION=1096,
         FINANCEINSURANCE=701, REALESTATERENTAL=963, SCIENTIFICTECHNICAL=470,
         ENTERPRISEMANAGEMENT=462, WASTEMANAGEMENT=196, EDUCATION=197, HEALTHCARE=216,
         ART=263, FOOD=133)
G = dict(AGRICULTURE=.13, MINING=.37, UTILITIES=.41, CONSTRUCTION=.22, MANUFACTURING=.36,
         WHOLESALETRADE=.67, RETAILTRADE=.22, TRANSPORTATION=.25, INFORMATION=.80,
         FINANCEINSURANCE=.85, REALESTATERENTAL=.54, SCIENTIFICTECHNICAL=.86,
         ENTERPRISEMANAGEMENT=.86, WASTEMANAGEMENT=.43, EDUCATION=.71, HEALTHCARE=.24,
         ART=.36, FOOD=.07)
Y_81, Y_92, G_81, G_92 = 178, 287, 0.43, 0.47     # OTHER = other services (81) + public administration (92)
OTHER_SPLIT = os.path.join(REPO, "data", "econ", "other_split_c24030.csv")
# engine constants (transition.py apply_intervention_fast / _crn_call_ids)
OPEN_RM_MEAN, CLOSED_RM_MEAN, RM_SD = 0.125, 0.875, 0.0625
CALL_IDS = {"init_infect": 11, "isolation": 23, "interv_school": 31, "interv_occ": 43,
            "vaccine": 57, "expose": 61, "waning": 79, "interv_occ_selective": 47, "vaccine_hh": 83}
SCRATCH_NETWORKS = "/scratch/alrodri_root/alrodri/pkbiswas/epi-diff-abm-dev/networks/covid_output_p0"


# ----------------------------------------------------------------------------------------------- levers
def engine_logic_map():
    """{cf_type: (school, work)} exactly as the literal `logic_map` in transition.py forward()."""
    src = open(_tr.__file__).read()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "logic_map" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError(f"no `logic_map = {{...}}` literal in {_tr.__file__}")


def _apply(lever, factual):
    if lever == "F":
        return factual.copy()
    if lever == "CF":
        return 1 - factual
    return np.full_like(factual, int(lever))


def levers(ct, iv, T, cf_dir, cf_spec, cf_start, with_vacc):
    """Per simulated day t = 0..T-1: school, work_ess, work_noness (0 open / 1 closed) and selective (bool),
    as the engine applies them to CF ct. Returns (DataFrame, description)."""
    f_sch = iv.school_intervention.to_numpy().astype(int)
    f_occ = iv.occ_intervention.to_numpy().astype(int)
    if ct == CUSTOM_CF_TYPE:
        p = os.path.join(cf_dir, "counterfactual_interventions.csv")
        if cf_spec:
            tab, src = CustomCF(cf_spec, IV_PATH, T, with_vacc=with_vacc).table, f"spec {cf_spec}"
        elif os.path.exists(p):
            tab, src = pd.read_csv(p).sort_values("t").reset_index(drop=True), p
        else:
            raise RuntimeError(f"CF 99 needs {p} (written by the run) or --cf-spec <yaml>")
        tab = tab[tab.t < T]
        if len(tab) != T:
            raise RuntimeError(f"{src}: {len(tab)} days, the run has {T}")
        for col, f in (("factual_school_intervention", f_sch), ("factual_occ_intervention", f_occ)):
            if col in tab and not np.array_equal(tab[col].to_numpy().astype(int), f):
                raise RuntimeError(f"{src}: {col} != {IV_PATH} (spec built from another intervention.csv?)")
        L = pd.DataFrame(dict(school=tab.school_intervention.astype(int).to_numpy(),
                              work_ess=tab.occ_essential_intervention.astype(int).to_numpy(),
                              work_noness=tab.occ_nonessential_intervention.astype(int).to_numpy(),
                              selective=(tab.work_closure_scope == "selective").to_numpy()))
        return L, f"custom CF 99 from {src}"
    lm = engine_logic_map()
    if ct in lm:
        s, w = lm[ct]
        sch, occ = _apply(s, f_sch), _apply(w, f_occ)
        desc = f"built-in CF {ct}: school {s}, work {w}" + (" (non-essential closed)" if ct in CF_SELECTIVE_OCC else "")
    else:
        sch, occ = f_sch.copy(), f_occ.copy()
        desc = f"CF {ct} not in transition.py logic_map: school and work factual (as the engine does)"
    sel = np.full(T, ct in CF_SELECTIVE_OCC)
    noness = np.where(sel, 1, occ)            # CF 19-23: non-essential workplaces always closed
    if cf_start:
        pre = np.arange(T) < cf_start         # factual (= CF 7) before CF_START_DAY
        sch, occ, noness = np.where(pre, f_sch, sch), np.where(pre, f_occ, occ), np.where(pre, f_occ, noness)
        sel = sel & ~pre
        desc += f", factual before t={cf_start}"
    return pd.DataFrame(dict(school=sch, work_ess=occ, work_noness=noness, selective=sel)), desc


# ----------------------------------------------------------------------------------------- edge rebuild
class EdgeRebuilder:
    """Which work (occ) edges the engine keeps on (run, step), from its own CRN generators, network-day map
    and loader (closure_cost_edges.py, extended to every selective state). Needs a GPU, like the engine."""

    def __init__(self, fips, seed, burn_in, n_net, net_dir, ess_code):
        self.fips, self.net_dir, self.device = fips, net_dir, torch.device("cuda")
        self.ess_code = torch.tensor(ess_code, device=self.device)
        self.stub = type("Stub", (), {})()
        self.stub.config = {"simulation_metadata": {"random_seed": seed, "_cf_iter": 0}}
        self.stub._crn_call_ids, self.stub.device, self.stub.burn_in_days = CALL_IDS, self.device, burn_in
        self.stub.networks = {"occ": [None] * n_net}
        self._nets, self._deg, self._em = {}, {}, {}

    def net(self, t):
        nd = NewTransmission._net_t(self.stub, t)
        if nd not in self._nets:
            e = NewTransmission._load_single_net(self.stub, f"{self.net_dir}/{self.fips}/mobility_networks/occnets/{nd}.pkl")
            self._nets[nd] = e
            self._deg[nd] = torch.bincount(e.reshape(-1), minlength=len(self.ess_code))
            self._em[nd] = (self.ess_code[e[:, 0]] == 1) & (self.ess_code[e[:, 1]] == 1)
        return nd, self._nets[nd], self._deg[nd], self._em[nd]

    def _gen(self, run, t, call, device=None):
        self.stub.config["simulation_metadata"]["_cf_iter"] = run
        return NewTransmission._crn_gen(self.stub, t, call, device=device)

    def kept(self, run, t, states):
        """{state: kept edge rows} for states ('all', v) or ('sel', v_ess, v_noness); plus r_open, r_closed."""
        _, edges, _, em = self.net(t)
        E = edges.size(0)
        eps = torch.randn((1,), generator=self._gen(run, t, "interv_occ", device="cpu"))
        open_rm = torch.clamp(OPEN_RM_MEAN + RM_SD * eps, 0.0, 0.25)
        closed_rm = torch.clamp(CLOSED_RM_MEAN + RM_SD * eps, 0.75, 1.0)
        out = {}
        perm = None
        for st in states:
            if st[0] == "all":
                if perm is None:
                    perm = torch.randperm(E, device=self.device, generator=self._gen(run, t, "interv_occ"))
                rm = (open_rm if st[1] == 0 else closed_rm).to(self.device)
                out[st] = perm[:int(E * (1.0 - rm).item())]
            else:
                ess_rm = open_rm if st[1] == 0 else closed_rm
                ne_rm = open_rm if st[2] == 0 else closed_rm
                e_idx = em.nonzero(as_tuple=True)[0]
                ne_idx = (~em).nonzero(as_tuple=True)[0]
                g = self._gen(run, t, "interv_occ_selective")
                ke, kne = int(e_idx.numel() * (1.0 - ess_rm.item())), int(ne_idx.numel() * (1.0 - ne_rm.item()))
                kept_e = e_idx[torch.randperm(e_idx.numel(), device=self.device, generator=g)[:ke]]
                kept_ne = ne_idx[torch.randperm(ne_idx.numel(), device=self.device, generator=g)[:kne]]
                out[st] = torch.cat([kept_e, kept_ne])
        return out, float(open_rm.item()), float(closed_rm.item())


# ---------------------------------------------------------------------------------------------- county
def county_inputs(fips, burn, n_obs):
    hits = glob.glob(os.path.join(REPO, "data", "population_data", "*", f"{fips}_population.csv"))
    if len(hits) != 1:
        raise RuntimeError(f"expected one data/population_data/*/{fips}_population.csv, found {hits}")
    pop = pd.read_csv(hits[0])
    age, occ = pop["Age"].to_numpy(), pop["Occupations"]
    bad = set(occ.dropna().unique()) - set(SECTORS) - {"Unemployed"}
    if bad:
        raise RuntimeError(f"unknown sectors {bad}")
    sp = pd.read_csv(OTHER_SPLIT, dtype={"fips": str}).set_index("fips")
    if fips in sp.index:
        w81, w_src = float(sp.w81[fips]), "county"
    else:
        w81, w_src = float(sp.n_81.sum() / (sp.n_81.sum() + sp.n_92.sum())), "all counties in the file (county missing)"
        print(f"[income_cost] {fips} not in {OTHER_SPLIT}: OTHER split w81={w81:.3f} from all counties there")
    y = dict(Y, OTHER=w81 * Y_81 + (1 - w81) * Y_92)
    g = dict(G, OTHER=w81 * G_81 + (1 - w81) * G_92)
    ag = np.where(age < 20, 0, np.where(age < 65, 1, 2))          # child / adult / elderly as age_incidence
    sidx = np.full(len(pop), -1)
    for j, s in enumerate(SECTORS):
        sidx[(occ == s).to_numpy()] = j
    N = np.bincount(sidx[sidx >= 0], minlength=len(SECTORS))
    mix = np.array([[((sidx == j) & (ag == a)).sum() for a in range(3)] for j in range(len(SECTORS))]) / np.maximum(N, 1)[:, None]
    ess_code = np.zeros(len(pop), dtype=np.int64)
    ess_code[occ.isin(ESSENTIAL_SECTORS).to_numpy()] = 1
    ess_code[occ.isin(NON_ESSENTIAL_SECTORS).to_numpy()] = 2
    # childcare caregivers (edge_cost_county.py caregivers())
    worker = (age >= 20) & occ.isin(SECTORS).to_numpy()
    d = pd.DataFrame(dict(hh=pop["Household ID"].to_numpy(), child=age <= 19, worker=worker,
                          free=(age >= 20) & ~worker))[pop["GQ"].to_numpy() == 0]
    h = d.groupby("hh").agg(child=("child", "any"), free=("free", "any"), worker=("worker", "any"))
    need = h.index[h.child & ~h.free & h.worker]
    rng = np.random.RandomState(CC_SEED + int(fips))
    cand = d[d.worker & d.hh.isin(need)]
    cg = np.zeros(len(pop), dtype=bool)
    if len(cand):
        pick = cand.groupby("hh").apply(lambda q: q.index[rng.randint(len(q))], include_groups=False).to_numpy()
        cg[pick.astype(int)] = True
    yv, gv = np.array([y[s] for s in SECTORS], float), np.array([g[s] for s in SECTORS], float)
    return dict(N=N, P=np.bincount(ag, minlength=3), mix=mix, y=yv, g=gv, sidx=sidx, ess_code=ess_code, cg=cg,
                ncg=np.bincount(sidx[cg & (sidx >= 0)], minlength=len(SECTORS)),
                ess=np.array([s in ESSENTIAL_SECTORS for s in SECTORS]), n_agents=len(pop),
                Y=n_obs * float((yv * N).sum()), w81=w81, w81_source=w_src, pop_csv=hits[0],
                caregivers=int(cg.sum()))


def home_shares(rb, c, L, t_obs, n_runs, childcare):
    """xbar[run, sector, day] (all workers) and xbar_nc (non-caregiver workers) under this CF's work state."""
    dev = rb.device
    S = len(SECTORS)
    sidx = torch.tensor(c["sidx"], device=dev)
    worker = sidx >= 0
    cg = torch.tensor(c["cg"], device=dev)
    ess = torch.tensor(c["ess"], device=dev)
    xb = np.zeros((n_runs, S, len(t_obs)))
    xb_nc = np.zeros_like(xb)
    for run in range(n_runs):
        for j, t in enumerate(t_obs):
            r = L.iloc[t]
            st = ("sel", int(r.work_ess), int(r.work_noness)) if r.selective else ("all", int(r.work_ess))
            if (st[0] == "all" and st[1] == 0) or (st[0] == "sel" and st[1] == 0 and st[2] == 0):
                continue                                      # every workplace open: no closure loss today
            kept, r_open, r_closed = rb.kept(run, int(t), [st])
            _, edges, deg, _ = rb.net(int(t))
            conn = worker & (deg > 0)
            kap = torch.bincount(edges[kept[st]].reshape(-1), minlength=rb.ess_code.numel()).double()
            x = torch.clamp(1 - (kap[conn] / deg[conn].double()) / (1 - r_open), 0.0, 1.0)
            n_conn = torch.bincount(sidx[conn], minlength=S).double()
            tot = torch.zeros(S, device=dev, dtype=torch.float64).index_add_(0, sidx[conn], x)
            # a sector with no connected worker today takes the expected share of its state
            closed_sec = torch.ones(S, dtype=torch.bool, device=dev) if st[0] == "all" else \
                torch.where(ess, torch.tensor(bool(st[1]), device=dev), torch.tensor(bool(st[2]), device=dev))
            exp_share = torch.where(closed_sec, torch.tensor((r_closed - r_open) / (1 - r_open), device=dev,
                                                             dtype=torch.float64), torch.zeros(S, device=dev, dtype=torch.float64))
            m = torch.where(n_conn > 0, tot / n_conn.clamp(min=1), exp_share)
            xb[run, :, j] = m.cpu().numpy()
            if childcare and L.school.iloc[t]:
                nc = ~cg[conn]
                n_nc = torch.bincount(sidx[conn][nc], minlength=S).double()
                t_nc = torch.zeros(S, device=dev, dtype=torch.float64).index_add_(0, sidx[conn][nc], x[nc])
                xb_nc[run, :, j] = torch.where(n_nc > 0, t_nc / n_nc.clamp(min=1), m).cpu().numpy()
            else:
                xb_nc[run, :, j] = xb[run, :, j]
    return xb, xb_nc


def cost(c, L, inc_path, t_obs, E, I, childcare, rb):
    df = pd.read_csv(inc_path).sort_values("t")
    runs = sorted({int(m.group(1)) for col in df.columns if (m := re.fullmatch(r"child_new_(\d+)", col))})
    if runs != list(range(len(runs))):
        raise RuntimeError(f"{inc_path}: run columns {runs} are not 0..n-1")
    new = np.stack([np.stack([df[f"{a}_new_{i}"].to_numpy(float) for a in ("child", "adult", "elderly")]) for i in runs])
    csum = np.concatenate([np.zeros((len(runs), 3, 1)), np.cumsum(new, axis=2)], axis=2)
    if t_obs[0] - E - I < 0:
        raise RuntimeError(f"first scored day {t_obs[0]} < E + I = {E + I}: no infection history for the sick share")
    inf = csum[:, :, t_obs - E] - csum[:, :, t_obs - E - I]          # infected on t-E-I .. t-E-1
    u = SIGMA * np.einsum("sa,rat->rst", c["mix"], inf / np.maximum(c["P"], 1)[None, :, None])
    sick = np.einsum("s,rst->rt", c["y"] * c["N"], u)
    xb, xb_nc = home_shares(rb, c, L, t_obs, len(runs), childcare)
    Lo = L.iloc[t_obs]
    delta = np.where(c["ess"][:, None], Lo.work_ess.to_numpy()[None, :], Lo.work_noness.to_numpy()[None, :]).astype(float)
    sch = Lo.school.to_numpy().astype(float) if childcare else np.zeros(len(t_obs))
    ncg = c["ncg"][:, None] * sch[None, :]                                   # [sector, day] caregivers at home
    x = np.where(sch[None, None, :] > 0, xb_nc, xb)
    per = ncg[None] + (c["N"][:, None] - ncg)[None] * delta[None] * x       # worker-days lost to closure
    closure = np.einsum("s,rst->rt", c["y"] * (1 - c["g"]), (1 - u) * per)
    return sick, closure, len(runs)


# ------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cf-dir", required=True, help="folder with counterfactual_data<k>_age_incidence_raw.csv")
    ap.add_argument("--cf", default="all", help="CF type(s), comma-separated, or 'all' (every one in --cf-dir)")
    ap.add_argument("--fips", help="county (default: POPULATION in <cf-dir>/config_used.yaml)")
    ap.add_argument("--cf-spec", help="CF 99 spec yaml (default: <cf-dir>/counterfactual_interventions.csv)")
    ap.add_argument("--cf-start-day", type=int, default=None,
                    help="CF_START_DAY of the run (built-in CFs; default: S if --cf-dir is named s<S>, else 0)")
    ap.add_argument("--scored-days", type=int, default=None,
                    help="days costed from the end of the burn-in (default: every simulated day after it)")
    ap.add_argument("--no-childcare", action="store_true", help="drop the work lost to childcare on school-closed days")
    ap.add_argument("--networks-dir", help="default: $NETWORKS_DIR, config_used.yaml, data/networks/covid_output_p0, scratch copy")
    ap.add_argument("--seed", type=int, help="base seed of the run (default: SEED in config_used.yaml, $SEED, 42)")
    ap.add_argument("--out", help="output folder (default: <cf-dir>/income_cost)")
    a = ap.parse_args()
    os.chdir(REPO)
    if not torch.cuda.is_available():
        sys.exit("[income_cost] needs a GPU: the engine draws its kept work edges with a CUDA generator")

    cf_dir = os.path.abspath(a.cf_dir)
    cfg_p = os.path.join(cf_dir, "config_used.yaml")
    cfg = yaml.safe_load(open(cfg_p)) if os.path.exists(cfg_p) else {}
    rs, epi, md = cfg.get("run_settings") or {}, cfg.get("epidemic") or {}, cfg.get("simulation_metadata") or {}
    fips = a.fips or (str(md["POPULATION"]).zfill(5) if md.get("POPULATION") else None)
    if not fips:
        sys.exit("[income_cost] give --fips (no simulation_metadata.POPULATION in config_used.yaml)")
    fips = str(fips).zfill(5)
    E = int(epi.get("EXPOSED_TO_INFECTED_TIME", 3))
    I = int(epi.get("INFECTED_TO_RECOVERED_TIME", 5))
    with_vacc = bool(md.get("WITH_VACC", True))
    base_seed = a.seed if a.seed is not None else int(rs.get("SEED") or os.environ.get("SEED") or 42)
    from main import seed_everything                       # same seed + determinism flags as `main.py <fips>`
    seed = seed_everything(base_seed, fips, 0, True)
    net_dir = a.networks_dir or os.environ.get("NETWORKS_DIR") or rs.get("NETWORKS_DIR") or "data/networks/covid_output_p0"
    net_dir = net_dir if os.path.isabs(net_dir) else os.path.join(REPO, net_dir)
    if not os.path.isdir(f"{net_dir}/{fips}/mobility_networks/occnets"):
        net_dir = SCRATCH_NETWORKS                          # as run.sh
    cf_start = a.cf_start_day
    if cf_start is None:
        m = re.fullmatch(r"s(\d+)", os.path.basename(cf_dir))
        cf_start = int(m.group(1)) if m else 0
        if m:
            print(f"[income_cost] {cf_dir} looks like a CF_START_DAY run: start day {cf_start} (--cf-start-day to override)")
    childcare = not a.no_childcare

    found = sorted(int(m.group(1)) for p in glob.glob(f"{cf_dir}/counterfactual_data*_age_incidence_raw.csv")
                   if (m := re.fullmatch(r"counterfactual_data(\d+)_age_incidence_raw\.csv", os.path.basename(p))))
    cts = found if a.cf == "all" else [int(x) for x in a.cf.split(",") if x.strip()]
    if not cts:
        sys.exit(f"[income_cost] no counterfactual_data<k>_age_incidence_raw.csv in {cf_dir}")
    missing = [k for k in cts if k not in found]
    if missing:
        sys.exit(f"[income_cost] CF {missing}: no counterfactual_data<k>_age_incidence_raw.csv in {cf_dir}")

    global IV_PATH
    pop_dir = os.path.join(REPO, "populations", f"pop{fips}")
    IV_PATH = os.path.join(pop_dir, "intervention.csv")
    burn = int(open(os.path.join(pop_dir, "burnin_days.txt")).read().strip())
    out = os.path.abspath(a.out or os.path.join(cf_dir, "income_cost"))
    os.makedirs(out, exist_ok=True)

    for ct in cts:
        t0 = time.time()
        inc = f"{cf_dir}/counterfactual_data{ct}_age_incidence_raw.csv"
        T = len(pd.read_csv(inc, usecols=["t"]))
        n_obs = a.scored_days or (T - burn)
        if burn + n_obs > T:
            sys.exit(f"[income_cost] burn-in {burn} + {n_obs} scored days > {T} simulated days")
        t_obs = np.arange(burn, burn + n_obs)
        iv = pd.read_csv(IV_PATH).sort_values("t")
        iv = iv[iv.t < T].reset_index(drop=True)
        if len(iv) != T or list(iv.t) != list(range(T)):
            sys.exit(f"[income_cost] {IV_PATH}: needs one row for each t = 0..{T - 1}")
        L, desc = levers(ct, iv, T, cf_dir, a.cf_spec if ct == CUSTOM_CF_TYPE else None,
                         cf_start if ct != CUSTOM_CF_TYPE else 0, with_vacc)
        c = county_inputs(fips, burn, n_obs)
        rb = EdgeRebuilder(fips, seed, burn, T - burn, net_dir, c["ess_code"])
        print(f"[income_cost] {fips} CF {ct}: {desc}; days {burn}..{burn + n_obs - 1}", flush=True)
        sick, clos, n_runs = cost(c, L, inc, t_obs, E, I, childcare, rb)
        tot = sick + clos

        runs = pd.DataFrame(dict(run=np.arange(n_runs), C_sick=sick.sum(1), C_closure=clos.sum(1),
                                 C_total=tot.sum(1), Y=c["Y"], N=c["n_agents"], n_days=n_obs))
        runs.to_csv(f"{out}/cost_runs_cf{ct}.csv", index=False)
        rows = []
        for k in ("C_sick", "C_closure", "C_total"):
            v = runs[k].to_numpy()
            for unit, s in (("usd", 1.0), ("usd_per_resident", 1.0 / c["n_agents"]), ("days_of_output", n_obs / c["Y"])):
                rows.append(dict(cost=k, unit=unit, mean=v.mean() * s, sd=v.std(ddof=1) * s if n_runs > 1 else 0.0,
                                 p2_5=np.percentile(v, 2.5) * s, p97_5=np.percentile(v, 97.5) * s))
        pd.DataFrame(rows).to_csv(f"{out}/cost_summary_cf{ct}.csv", index=False)
        Lo = L.iloc[t_obs]
        dates = iv.date.iloc[t_obs].to_numpy()
        pd.DataFrame(dict(run=np.repeat(np.arange(n_runs), n_obs), t=np.tile(t_obs, n_runs), date=np.tile(dates, n_runs),
                          school_closed=np.tile(Lo.school.to_numpy(), n_runs),
                          work_ess_closed=np.tile(Lo.work_ess.to_numpy(), n_runs),
                          work_noness_closed=np.tile(Lo.work_noness.to_numpy(), n_runs),
                          C_sick=sick.reshape(-1), C_closure=clos.reshape(-1), C_total=tot.reshape(-1))
                     ).to_csv(f"{out}/cost_daily_cf{ct}.csv", index=False)
        json.dump(dict(fips=fips, cf=ct, levers=desc, cf_dir=cf_dir, incidence=inc, cf_start_day=cf_start,
                       intervention_csv=IV_PATH, population_csv=c["pop_csv"], networks_dir=net_dir,
                       base_seed=base_seed, seed=seed, burn_in=burn, scored_days=[int(t_obs[0]), int(t_obs[-1])],
                       dates=[str(dates[0]), str(dates[-1])], n_runs=n_runs, E=E, I=I, sigma=SIGMA,
                       childcare=childcare, caregivers=c["caregivers"], other_w81=c["w81"],
                       other_w81_source=c["w81_source"], Y_normal_output=c["Y"], n_agents=c["n_agents"],
                       y_per_worker_day=dict(zip(SECTORS, c["y"].tolist())),
                       g_telework=dict(zip(SECTORS, c["g"].tolist())),
                       workers=dict(zip(SECTORS, c["N"].tolist())), seconds=round(time.time() - t0, 1)),
                  open(f"{out}/cost_meta_cf{ct}.json", "w"), indent=2)
        m = runs.mean()
        print(f"[income_cost] {fips} CF {ct}: sick ${m.C_sick:,.0f}  closure ${m.C_closure:,.0f}  "
              f"total ${m.C_total:,.0f}  (mean of {n_runs} runs; ${m.C_total / c['n_agents']:,.0f} per resident, "
              f"{n_obs * m.C_total / c['Y']:.2f} days of output)  {time.time() - t0:.0f}s -> {out}", flush=True)


IV_PATH = None
if __name__ == "__main__":
    main()
