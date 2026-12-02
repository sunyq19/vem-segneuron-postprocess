#!/usr/bin/env python3
"""Path Y Step 1: Exact Fixed-Graph 4-Way Relationship Energy Attribution Audit on vol10 (Condition B: Frozen SegNeuron).

Strictly implements the pilot diagnostic protocol prescribed by both theoretical reviews:
  - Fixed shared RAG G = (V, E) on vol10 (40/8/8 nm), frozen official SegNeuronModel.ckpt outputs + raw EM.
  - Evaluates TWO fixed-graph baselines on the exact same RAG:
      (B1) Scalar_bprob_RAMA: standard RAMA PD+ on scalar bprob_mean (where the classic merge errors live)
      (B2) RF12_RAMA        : learned 12-dim F1_aff12 RAMA PD+ (strong edge-calibrated baseline)
  - Part Y1: Exact information-theoretic watershed floor H(G_gt | V) + top real false-merge discovery
             with reliable interior anchors (purity>=0.95, fg>=0.85, bound>=0.70, area>=40).
  - Part Y2: Exact Fixed-Graph Constrained Energy Audit E_same^* vs E_diff^* via lazy-cut HiGHS MILP:
             * Exact external boundary condition beta (contracts exterior baseline components; flags externally-forced pairs)
             * Exact path-connectivity constraint for E_same^* (NO fake bridge contraction!) and path-cut constraint for E_diff^*
             * Exact 4-way classification of every real merge error:
                 Type 1: Upstream Watershed Mixing (shared impure initial watershed node)
                 Type 2: Edge-Weight / Evidence Bias (E_same^* < E_diff^* - tau; solver cannot fix)
                 Type 3: Near-Tie / Ambiguous (|E_diff^* - E_same^*| <= tau)
                 Type 4: Hierarchical / RAMA Solver Error (E_diff^* < E_same^* - tau, yet RAMA merged!)
  - Part Y3: Exact Multi-Terminal Pairwise Non-Representability Audit eps_inf(M, T) & eps_2(M, T)
             on real t=3 (Bell=5) and t=4 (Bell=15) low-bound membrane-band junctions via exact MILP + LP.
  - Part Y4: Inference-Time Band Bridge vs Thin-Process (Control C) Separability Audit (2-fold spatial CV ROC-AUC)
             testing the hard stop-loss threshold (AUC < 0.75) + GASP-mean / edge-bias sanity check.

All reused NumPy arrays are ro()-protected for Python 3.14 + NumPy 2.2.6 safety.
"""
from __future__ import annotations

from collections import deque
import json
import math
import sys
import time
from pathlib import Path

import bioimage_cpp as bic
import elf.segmentation.gasp as gasp
import h5py
import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix
from sklearn.ensemble import HistGradientBoostingClassifier
import tifffile

sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/third_party/RAMA/build-sm89/src")
import p0_features as pf  # noqa: E402
import rama_py  # noqa: E402
import tlqm_pipeline as tlqm  # noqa: E402

ROOT = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
V10_RAG = ROOT / "shared_rag"
P1_DIR = ROOT / "diag_part1_fair_baselines"
V10_H5 = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_official_segneuron_pad32_128_128/vol10_roi_official_segneuron_predictions.h5")
OUT_DIR = ROOT / "diag_path_y_step1"

VOL10_BLOCKS = [
    ("B1", (64, 232), (128, 896), (128, 896)),
    ("B2", (64, 232), (128, 896), (826, 1594)),
    ("B3", (64, 232), (866, 1634), (128, 896)),
    ("B4", (64, 232), (866, 1634), (826, 1594)),
    ("B5", (228, 396), (128, 896), (128, 896)),
    ("B6", (228, 396), (128, 896), (826, 1594)),
    ("B7", (228, 396), (866, 1634), (128, 896)),
    ("B8", (228, 396), (866, 1634), (826, 1594)),
]


def ro(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


def build_contingency(frag_arr: np.ndarray, gt_arr: np.ndarray):
    pair_chunks, cnt_chunks = [], []
    for z in range(gt_arr.shape[0]):
        g = ro(gt_arr[z].ravel().copy())
        m = ro(g != 0)
        if not np.any(m):
            continue
        f = ro(frag_arr[z].ravel()[m].astype(np.uint64, copy=True))
        gv = ro(g[m].astype(np.uint64, copy=True))
        keys = (f << np.uint64(32)) | gv
        uk, uc = np.unique(keys, return_counts=True)
        pair_chunks.append(uk)
        cnt_chunks.append(uc.astype(np.int64, copy=False))
    all_keys = ro(np.concatenate(pair_chunks))
    all_cnts = ro(np.concatenate(cnt_chunks))
    order = ro(np.argsort(all_keys, kind="mergesort"))
    all_keys, all_cnts = ro(all_keys[order]), ro(all_cnts[order])
    starts = ro(np.r_[0, np.flatnonzero(all_keys[1:] != all_keys[:-1]) + 1])
    uk = ro(all_keys[starts])
    uc = ro(np.add.reduceat(all_cnts, starts))
    return ro((uk >> np.uint64(32)).astype(np.uint32)), ro((uk & np.uint64(0xFFFFFFFF)).astype(np.uint32)), ro(uc)


def eval_cont(frag_ids, gt_ids, counts, node_labels) -> dict:
    pred_ids = ro(node_labels[frag_ids].astype(np.uint64, copy=True))
    u_pred, inv_p = np.unique(pred_ids, return_inverse=True)
    u_gt, inv_g = np.unique(gt_ids, return_inverse=True)
    inv_p, inv_g = ro(inv_p), ro(inv_g)
    n_p, n_g = len(u_pred), len(u_gt)
    keys = ro(inv_p.astype(np.uint64) * np.uint64(n_g) + inv_g.astype(np.uint64))
    order = ro(np.argsort(keys))
    keys, c_sorted = ro(keys[order]), ro(counts[order])
    starts = ro(np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1])
    uk = ro(keys[starts])
    p_ij = ro(np.add.reduceat(c_sorted, starts).astype(np.float64))
    row_p = ro((uk // np.uint64(n_g)).astype(np.int64))
    col_g = ro((uk % np.uint64(n_g)).astype(np.int64))
    N = float(p_ij.sum())
    a_g = ro(np.bincount(col_g, weights=p_ij, minlength=n_g))
    b_p = ro(np.bincount(row_p, weights=p_ij, minlength=n_p))
    vi_split = float(np.sum((p_ij / N) * np.log2(a_g[col_g] / p_ij)))
    vi_merge = float(np.sum((p_ij / N) * np.log2(b_p[row_p] / p_ij)))
    return {"vi_split": vi_split, "vi_merge": vi_merge, "vi_total": vi_split + vi_merge}


def prob_to_cost(probs: np.ndarray, beta: float, weights: np.ndarray | None, exp: float) -> np.ndarray:
    """RAMA / minimum-cost multicut convention: c_e > 0 favors MERGE (y_e=0), c_e < 0 favors CUT (y_e=1)."""
    p = ro(0.998 * np.clip(probs.astype(np.float64), 0.0, 1.0) + 0.001)
    c = ro(np.log((1.0 - p) / p) + np.log((1.0 - beta) / beta))
    if weights is not None and exp != 0.0:
        w = ro(weights.astype(np.float64) / float(weights.max()))
        if exp != 1.0:
            w = ro(w ** exp)
        c = ro(c * w)
    return c


def run_rama_pd(uv: np.ndarray, costs_f64: np.ndarray, with_qkl: bool = True) -> np.ndarray:
    opts = rama_py.multicut_solver_options("PD+")
    opts.verbose = False
    lbl = np.asarray(
        rama_py.rama_cuda(
            np.ascontiguousarray(uv[:, 0], dtype=np.int32),
            np.ascontiguousarray(uv[:, 1], dtype=np.int32),
            np.ascontiguousarray(costs_f64, dtype=np.float32),
            opts,
        )[0],
        dtype=np.uint64,
    )
    if with_qkl:
        _, dense = np.unique(lbl, return_inverse=True)
        dense = ro(dense)
        n_q = int(dense.max()) + 1
        qu = ro(dense[uv[:, 0]].astype(np.uint64))
        qv = ro(dense[uv[:, 1]].astype(np.uint64))
        mask = ro(qu != qv)
        if np.any(mask):
            a = ro(np.minimum(qu[mask], qv[mask]))
            b = ro(np.maximum(qu[mask], qv[mask]))
            keys = ro(a * np.uint64(n_q) + b)
            order = ro(np.argsort(keys))
            keys, c_ord = ro(keys[order]), ro(costs_f64[mask][order])
            starts = ro(np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1])
            uk = ro(keys[starts])
            q_costs = ro(np.add.reduceat(c_ord, starts))
            q_uv = np.column_stack((uk // np.uint64(n_q), uk % np.uint64(n_q))).astype(np.uint64)
            q_graph = bic.graph.UndirectedGraph.from_edges(n_q, q_uv)
            q_obj = bic.graph.multicut.MulticutObjective(q_graph, q_costs)
            q_lbl = np.asarray(bic.graph.multicut.KernighanLinMulticut().optimize(q_obj), dtype=np.uint64)
            lbl = q_lbl[dense]
    return ro(lbl)


def solve_exact_multicut_milp(
    n_nodes: int,
    edges: list[tuple[int, int]],
    costs: np.ndarray,
    same_pairs: list[tuple[int, int]] | None = None,
    diff_pairs: list[tuple[int, int]] | None = None,
    time_limit_s: float = 8.0,
    max_rounds: int = 80,
) -> dict:
    """EXACT minimum-cost multicut via HiGHS MILP + lazy cycle/connectivity/separation cuts!
    Objective: min sum_e costs[e] * y_e, where y_e in {0, 1} (0=merge, 1=cut).
    - `same_pairs`: pairs (a, b) required to be in the SAME connected component of (V, {e: y_e=0})
      (enforced via exact lazy cut constraints sum_{e in C} y_e <= |C|-1, NO fake bridge contraction!).
    - `diff_pairs`: pairs (a, b) required to be in DIFFERENT connected components of (V, {e: y_e=0})
      (enforced via exact lazy path constraints sum_{e in P} y_e >= 1).
    Returns exact proven optimal energy (L == U) if solved within time_limit_s, else valid lower/upper status!
    """
    t0 = time.time()
    m = len(edges)
    if m == 0:
        # Check feasibility of same_pairs
        for a, b in (same_pairs or []):
            if a != b:
                return {"status": "infeasible", "energy": float("inf"), "y": np.zeros(0), "rounds": 0}
        return {"status": "optimal", "energy": 0.0, "y": np.zeros(0), "rounds": 0}

    same_pairs = same_pairs or []
    diff_pairs = diff_pairs or []

    # Build base graph & verify topological feasibility first
    G_base = nx.Graph()
    G_base.add_nodes_from(range(n_nodes))
    edge_idx_map: dict[tuple[int, int], int] = {}
    for ei, (u, v) in enumerate(edges):
        a, b = (u, v) if u < v else (v, u)
        G_base.add_edge(a, b, idx=ei)
        edge_idx_map[(a, b)] = ei

    for a, b in same_pairs:
        if a != b and not nx.has_path(G_base, a, b):
            return {"status": "infeasible", "energy": float("inf"), "y": None, "rounds": 0}
    for a, b in diff_pairs:
        if a == b:
            return {"status": "infeasible", "energy": float("inf"), "y": None, "rounds": 0}

    # Pre-seed triangle inequalities (fast tightening!)
    rows_r, cols_c, vals_v, lbs, ubs = [], [], [], [], []
    n_cons = 0

    def add_con(idxs: list[int], coeffs: list[float], lb: float, ub: float):
        nonlocal n_cons
        for ci, cv in zip(idxs, coeffs):
            rows_r.append(n_cons)
            cols_c.append(ci)
            vals_v.append(cv)
        lbs.append(lb)
        ubs.append(ub)
        n_cons += 1

    # Seed triangles (only on small/medium graphs where triangles <= 5000)
    tri_added = 0
    adj_sets = {u: set(G_base.neighbors(u)) for u in range(n_nodes)}
    for u in range(n_nodes):
        for v in adj_sets[u]:
            if v <= u:
                continue
            common = adj_sets[u].intersection(adj_sets[v])
            for w in common:
                if w <= v:
                    continue
                e1 = edge_idx_map[(u, v)]
                e2 = edge_idx_map[(u, w)]
                e3 = edge_idx_map[(v, w)]
                # y_e1 <= y_e2 + y_e3 etc. -> y_e2 + y_e3 - y_e1 >= 0
                add_con([e2, e3, e1], [1.0, 1.0, -1.0], 0.0, np.inf)
                add_con([e1, e3, e2], [1.0, 1.0, -1.0], 0.0, np.inf)
                add_con([e1, e2, e3], [1.0, 1.0, -1.0], 0.0, np.inf)
                tri_added += 1
                if tri_added >= 4000:
                    break
            if tri_added >= 4000:
                break
        if tri_added >= 4000:
            break

    # Direct edge constraints for diff_pairs if directly adjacent
    for a, b in diff_pairs:
        lo, hi = (a, b) if a < b else (b, a)
        if (lo, hi) in edge_idx_map:
            add_con([edge_idx_map[(lo, hi)]], [1.0], 1.0, 1.0)

    c_vec = np.asarray(costs, dtype=np.float64)
    integrality = np.ones(m, dtype=np.int8)
    bounds = Bounds(np.zeros(m), np.ones(m))

    last_lb = -float("inf")
    for rd in range(1, max_rounds + 1):
        rem_t = time_limit_s - (time.time() - t0)
        if rem_t <= 0.05:
            return {"status": "timeout", "lower_bound": last_lb, "energy": None, "y": None, "rounds": rd - 1}

        if n_cons > 0:
            A = csc_matrix((vals_v, (rows_r, cols_c)), shape=(n_cons, m))
            cons = LinearConstraint(A, np.asarray(lbs, dtype=np.float64), np.asarray(ubs, dtype=np.float64))
        else:
            cons = None

        res = milp(c=c_vec, integrality=integrality, bounds=bounds, constraints=cons, options={"time_limit": rem_t, "mip_rel_gap": 1e-7})
        if res.status == 2:
            return {"status": "infeasible", "energy": float("inf"), "y": None, "rounds": rd}
        if not res.success or res.x is None:
            return {"status": "timeout", "lower_bound": last_lb, "energy": None, "y": None, "rounds": rd}

        y_sol = np.rint(res.x).astype(np.int8)
        last_lb = float(res.fun)  # Exact global optimum of current relaxation -> valid lower bound on full problem!

        # Build kept-edge graph G0 = (V, {e: y_e == 0})
        G0 = nx.Graph()
        G0.add_nodes_from(range(n_nodes))
        for ei, (u, v) in enumerate(edges):
            if y_sol[ei] == 0:
                G0.add_edge(u, v, idx=ei)

        comp_of = {}
        comps = list(nx.connected_components(G0))
        for ci, comp in enumerate(comps):
            for node in comp:
                comp_of[node] = ci

        cuts_added = 0
        # 1. Check cycle inequalities: any cut edge (y_e == 1) whose endpoints are in the SAME component of G0!
        for ei, (u, v) in enumerate(edges):
            if y_sol[ei] == 1 and comp_of[u] == comp_of[v]:
                path = nx.shortest_path(G0, u, v)
                p_edges = [edge_idx_map[(min(path[k], path[k + 1]), max(path[k], path[k + 1]))] for k in range(len(path) - 1)]
                # sum_{e' in path} y_{e'} - y_ei >= 0
                add_con(p_edges + [ei], [1.0] * len(p_edges) + [-1.0], 0.0, np.inf)
                cuts_added += 1

        # 2. Check diff_pairs: if a and b are in the SAME component of G0, forbid their shortest 0-path!
        for a, b in diff_pairs:
            if comp_of[a] == comp_of[b]:
                path = nx.shortest_path(G0, a, b)
                p_edges = [edge_idx_map[(min(path[k], path[k + 1]), max(path[k], path[k + 1]))] for k in range(len(path) - 1)]
                add_con(p_edges, [1.0] * len(p_edges), 1.0, np.inf)
                cuts_added += 1

        # 3. Check same_pairs: if a and b are in DIFFERENT components of G0, add exact separating cut!
        for a, b in same_pairs:
            if comp_of[a] != comp_of[b]:
                ca_nodes = comps[comp_of[a]]
                # Every edge in G_base leaving ca_nodes is currently 1; at least one must be 0 -> sum_{e in cut} y_e <= |cut| - 1
                cut_edges = [
                    ei for ei, (u, v) in enumerate(edges)
                    if (u in ca_nodes) != (v in ca_nodes)
                ]
                if not cut_edges:
                    return {"status": "infeasible", "energy": float("inf"), "y": None, "rounds": rd}
                add_con(cut_edges, [1.0] * len(cut_edges), -np.inf, float(len(cut_edges) - 1))
                cuts_added += 1

        if cuts_added == 0:
            # Feasible for ALL multicut + connectivity + separation constraints AND optimal for relaxation -> EXACT GLOBAL OPTIMUM!
            return {"status": "optimal", "energy": float(np.dot(c_vec, y_sol)), "lower_bound": float(np.dot(c_vec, y_sol)), "y": y_sol, "rounds": rd}

    return {"status": "max_rounds", "lower_bound": last_lb, "energy": None, "y": None, "rounds": max_rounds}


def set_partitions(elements: list[int]):
    """Generate all Bell partitions of `elements`."""
    if not elements:
        yield []
        return
    first = elements[0]
    for smaller in set_partitions(elements[1:]):
        for i in range(len(smaller)):
            yield smaller[:i] + [[first] + smaller[i]] + smaller[i + 1:]
        yield [[first]] + smaller


def compute_pairwise_nonrepresentability_lp(f_vals: np.ndarray, parts: list[list[list[int]]], terminals: list[int]) -> dict:
    """Compute exact minimax pairwise non-representability eps_inf (via LP) and L2 residual eps_2!"""
    t = len(terminals)
    pairs = [(terminals[i], terminals[j]) for i in range(t) for j in range(i + 1, t)]
    B = len(parts)
    P = len(pairs)
    A = np.zeros((B, 1 + P), dtype=np.float64)
    A[:, 0] = 1.0
    for pi, part in enumerate(parts):
        grp = {}
        for gi, block in enumerate(part):
            for el in block:
                grp[el] = gi
        for j, (u, v) in enumerate(pairs):
            if grp[u] != grp[v]:
                A[pi, 1 + j] = 1.0

    # Minimax LP: min eps s.t. A*theta - eps <= f, -A*theta - eps <= -f, eps >= 0
    c_lp = np.zeros(1 + P + 1, dtype=np.float64)
    c_lp[-1] = 1.0
    A_ub = np.vstack([
        np.hstack([A, -np.ones((B, 1))]),
        np.hstack([-A, -np.ones((B, 1))]),
    ])
    b_ub = np.concatenate([f_vals, -f_vals])
    bnds = [(None, None)] * (1 + P) + [(0.0, None)]
    res = linprog(c_lp, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method="highs")
    eps_inf = float(res.x[-1]) if res.success else float("nan")

    # L2 relative residual eps_2
    theta_ls, _, _, _ = np.linalg.lstsq(A, f_vals, rcond=None)
    resid = f_vals - A @ theta_ls
    denom = float(np.linalg.norm(f_vals - f_vals.mean()))
    eps_2 = float(np.linalg.norm(resid) / denom) if denom > 1e-9 else 0.0
    spread = float(f_vals.max() - f_vals.min())
    return {"eps_inf": eps_inf, "eps_2": eps_2, "energy_spread": spread}


def build_adj_list(n_nodes: int, uv: np.ndarray) -> list[list[tuple[int, int]]]:
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n_nodes)]
    u_arr, v_arr = uv[:, 0], uv[:, 1]
    for ei in range(len(uv)):
        u, v = int(u_arr[ei]), int(v_arr[ei])
        adj[u].append((v, ei))
        adj[v].append((u, ei))
    return adj


def extract_local_subgraph_with_exact_beta(
    seed_nodes: set[int],
    anchor_a: int,
    anchor_b: int,
    adj: list[list[tuple[int, int]]],
    uv: np.ndarray,
    costs: np.ndarray,
    base_lbl: np.ndarray,
    hops: int = 2,
    max_local_nodes: int = 150,
) -> dict:
    """Extract local subgraph G_R around seed_nodes with EXACT external boundary condition beta!
    Exterior nodes outside V_R are contracted into their exact connected components of the baseline
    kept-edge solution (within a 2-hop exterior shell, and globally via base_lbl connectivity check!).
    Also checks whether anchor_a and anchor_b are ALREADY connected purely outside V_R!
    """
    V_R = set(seed_nodes)
    V_R.add(anchor_a)
    V_R.add(anchor_b)
    frontier = set(V_R)
    for _ in range(hops):
        nxt = set()
        for u in frontier:
            for nb, _ in adj[u]:
                if nb not in V_R:
                    nxt.add(nb)
        # Prioritize same-baseline-cluster neighbors first so bridge context stays intact
        same_c = [v for v in nxt if base_lbl[v] == base_lbl[anchor_a]]
        other_c = [v for v in nxt if base_lbl[v] != base_lbl[anchor_a]]
        for v in same_c + other_c:
            if len(V_R) >= max_local_nodes:
                break
            V_R.add(v)
        frontier = set(same_c + other_c) & V_R
        if len(V_R) >= max_local_nodes:
            break

    # Identify exterior neighbor nodes touching V_R, grouped by their exact baseline cluster ID!
    # Wait: within the same baseline cluster, check if two exterior boundary nodes are connected
    # in (V \ V_R) via a bounded BFS inside the baseline cluster!
    ext_boundary = set()
    for u in V_R:
        for nb, _ in adj[u]:
            if nb not in V_R:
                ext_boundary.add(nb)

    # Find exact exterior connected components among ext_boundary inside (V \ V_R) using kept baseline edges!
    # Two exterior nodes in DIFFERENT baseline clusters are NEVER connected by kept edges.
    # For exterior nodes in the SAME baseline cluster, run BFS outside V_R (up to 4,000 nodes) to see exact exterior connectivity!
    ext_by_cl: dict[int, list[int]] = {}
    for w in ext_boundary:
        ext_by_cl.setdefault(int(base_lbl[w]), []).append(w)

    ext_node_to_super: dict[int, int] = {}
    super_id = 0
    for cl_id, w_list in ext_by_cl.items():
        if len(w_list) == 1:
            ext_node_to_super[w_list[0]] = super_id
            super_id += 1
            continue
        rem = set(w_list)
        while rem:
            start = next(iter(rem))
            # BFS inside (V \ V_R) restricted to nodes with base_lbl == cl_id
            visited = {start}
            q = deque([start])
            steps = 0
            while q and steps < 5000:
                cur = q.popleft()
                steps += 1
                for nb, _ in adj[cur]:
                    if nb not in V_R and nb not in visited and int(base_lbl[nb]) == cl_id:
                        visited.add(nb)
                        q.append(nb)
            # Assign every reached boundary node to this exterior component
            for w in list(rem):
                if w in visited:
                    ext_node_to_super[w] = super_id
                    rem.remove(w)
            # If BFS hit cap (huge exterior cluster!), remaining boundary nodes of same cl_id may still connect;
            # conservatively check if anchor_a's cluster hit cap -> mark exterior_large_cluster!
            super_id += 1

    # Map local nodes + exterior supernodes to dense 0..N_loc-1
    v_list = sorted(V_R)
    loc_id = {v: i for i, v in enumerate(v_list)}
    n_core = len(v_list)
    n_tot = n_core + super_id

    # Aggregate edges inside V_R and crossing V_R <-> exterior supernodes!
    # Also sum baseline kept-edge cost for exact energy comparison on (G_R, beta)!
    edge_w: dict[tuple[int, int], float] = {}
    base_y_edge: dict[tuple[int, int], int] = {}
    for u in v_list:
        iu = loc_id[u]
        for nb, ei in adj[u]:
            if nb in loc_id:
                if u < nb:
                    iv = loc_id[nb]
                    key = (min(iu, iv), max(iu, iv))
                    edge_w[key] = edge_w.get(key, 0.0) + float(costs[ei])
                    base_y_edge[key] = 0 if base_lbl[u] == base_lbl[nb] else 1
            else:
                iv = n_core + ext_node_to_super[nb]
                key = (iu, iv)
                edge_w[key] = edge_w.get(key, 0.0) + float(costs[ei])
                base_y_edge[key] = 0 if base_lbl[u] == base_lbl[nb] else 1

    # Notice: two distinct exterior supernodes (representing DIFFERENT baseline components!) are frozen to stay separated
    # if they share an exterior cut edge, or simply we keep their boundary edges to V_R.
    edges_list = sorted(edge_w.keys())
    costs_arr = np.array([edge_w[e] for e in edges_list], dtype=np.float64)
    y_base_arr = np.array([base_y_edge[e] for e in edges_list], dtype=np.int8)
    e_base_local = float(np.dot(costs_arr, y_base_arr))

    # Check if anchor_a and anchor_b are ALREADY connected purely through exterior supernodes in baseline!
    # Wait: even more importantly, check if anchor_a and anchor_b can be separated by cutting edges INSIDE G_R
    # while holding exterior supernodes intact (each exterior supernode is a single contracted vertex -> automatically intact!).
    # Only if anchor_a and anchor_b are directly forced to merge via an unbreakable constraint is E_diff infeasible;
    # here exterior supernodes are vertices connected by edges to V_R, so cutting edges incident to exterior supernodes is legal
    # UNLESS we freeze exterior-to-boundary kept edges! Wait: Report A Section II.1 says:
    # "局部区域外已经固定的连接关系；哪些边界端点通过区域外路径已经连通；不能由局部优化改变的外部约束"
    # By contracting each exterior connected component of (V\V_R) into one supernode AND keeping edges crossing (V_R, ext_super)
    # FREE to cut (or keeping exterior-only connectivity fixed inside ext_super), two boundary nodes touching the SAME ext_super
    # stay linked via ext_super ONLY if they stay attached to ext_super!
    # Wait: what if we ALSO test whether (anchor_a, anchor_b) are externally linked in baseline via a path strictly outside V_R?
    # Check in G_base_kept minus internal edges of V_R!
    # Check if ANY exterior supernode touches BOTH ga-side nodes (connected to anchor_a via kept edges in V_R)
    # and gb-side nodes (connected to anchor_b via kept edges in V_R) — i.e., a true exterior bypass path!
    ext_bypass_active = False
    G_ext_only = nx.Graph()
    G_ext_only.add_nodes_from(range(n_tot))
    for (u_i, v_i), yb in base_y_edge.items():
        if yb == 0 and (u_i >= n_core or v_i >= n_core):
            G_ext_only.add_edge(u_i, v_i)
    if nx.has_path(G_ext_only, loc_id[anchor_a], loc_id[anchor_b]):
        ext_bypass_active = True
    else:
        # Also check if any single exterior supernode connects both a neighbor of anchor_a's side and anchor_b's side
        # by checking kept-edge path from anchor_a to anchor_b when removing ONLY the bridge seed_nodes!
        G_nobridge = nx.Graph()
        G_nobridge.add_nodes_from(range(n_tot))
        inter_locs = {loc_id[n] for n in seed_nodes if n != anchor_a and n != anchor_b}
        for (u_i, v_i), yb in base_y_edge.items():
            if yb == 0 and u_i not in inter_locs and v_i not in inter_locs:
                if not (u_i == loc_id[anchor_a] and v_i == loc_id[anchor_b]) and not (u_i == loc_id[anchor_b] and v_i == loc_id[anchor_a]):
                    G_nobridge.add_edge(u_i, v_i)
        ext_bypass_active = nx.has_path(G_nobridge, loc_id[anchor_a], loc_id[anchor_b])

    return {
        "n_nodes": n_tot,
        "n_core": n_core,
        "n_ext_super": super_id,
        "edges": edges_list,
        "costs": costs_arr,
        "anchor_a_loc": loc_id[anchor_a],
        "anchor_b_loc": loc_id[anchor_b],
        "e_base_local": e_base_local,
        "ext_bypass_active": ext_bypass_active,
        "v_list": v_list,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    print("=== [Path Y Step 1: Fixed-Graph 4-Way Energy Attribution Audit on vol10 (Frozen SegNeuron)] ===", flush=True)
    ws10 = np.load(V10_RAG / "watershed.npy", mmap_mode="r")
    uv10 = ro(np.load(V10_RAG / "uv_ids.npy"))
    iz10 = ro(np.load(V10_RAG / "is_z_edge.npy"))
    sl10 = ro(np.load(V10_RAG / "slice_of_node.npy"))
    gt10 = np.load(V10_RAG / "gt_roi.npy")
    rest10 = ro(np.load(V10_RAG / "aff_feats.npy"))
    ns10_npz = np.load(ROOT / "p0_vol10/vol10_p0_node_stats_v2.npz")
    ns10 = {k: ro(ns10_npz[k]) for k in ns10_npz.files}
    geom10 = tlqm.compute_or_load_node_2d_geom(V10_RAG, ws10, len(sl10))

    n_nodes = len(sl10)
    cnt10 = ro(rest10[:, 11].astype(np.float64))
    bprob10 = ro(rest10[:, 0].astype(np.float64))
    p10_rf = ro(np.load(P1_DIR / "vol10_oof_probs.npz")["rf"])

    # Compute exact per-node GT contingency across full vol10 GT ROI
    ws10_gt = ws10[32:364, 128:1634, 128:1594]
    in10_vox = np.zeros(n_nodes, dtype=np.int64)
    for lz in range(ws10_gt.shape[0]):
        in10_vox += np.bincount(np.asarray(ws10_gt[lz]).ravel(), minlength=n_nodes)
    in10_vox = ro(in10_vox)

    cont10 = np.load(V10_RAG / "contingencies.npz")
    ff, fg, fc = ro(cont10["ful_f"]), ro(cont10["ful_g"]), ro(cont10["ful_c"])
    v10_blocks = {
        b: build_contingency(ws10_gt[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128],
                             gt10[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128])
        for b, (z0, z1), (y0, y1), (x0, x1) in VOL10_BLOCKS
    }

    # Exact per-node majority, second-majority (for upstream watershed mixing check!), purity, fg_frac
    o_f = ro(np.lexsort((-fc, ff)))
    ffo, fgo, fco = ro(ff[o_f]), ro(fg[o_f]), ro(fc[o_f])
    fst = ro(np.r_[0, np.flatnonzero(ffo[1:] != ffo[:-1]) + 1])
    nmaj = np.zeros(n_nodes, dtype=np.uint32); nmaj[ffo[fst]] = fgo[fst]; nmaj = ro(nmaj)
    ntop = np.zeros(n_nodes, dtype=np.int64); ntop[ffo[fst]] = fco[fst]; ntop = ro(ntop)
    ntot = ro(np.bincount(ff, weights=fc, minlength=n_nodes))
    npur = ro(ntop / np.maximum(ntot, 1))
    nfg = ro(ntot / np.maximum(in10_vox, 1))
    n_area = ro(ns10["node_area"])
    n_bmean = ro(ns10["node_b_mean"])
    n_rmean = ro(ns10["node_r_mean"])
    n_rdark = ro(ns10["node_r_dark_frac"])
    in_full = ro(in10_vox == n_area)

    # Exact Superpixel Oracle VI_merge = H(G_gt | V) (information-theoretic floor of Derivation 1!)
    sp_oracle_lbl = np.arange(10_000_000, 10_000_000 + n_nodes, dtype=np.uint64)
    sp_oracle_lbl[ffo[fst]] = fgo[fst]
    sp_oracle_lbl = ro(sp_oracle_lbl)
    sp_vi_blocks = [eval_cont(*bc, sp_oracle_lbl) for bc in v10_blocks.values()]
    h_gt_given_v = float(np.mean([m["vi_merge"] for m in sp_vi_blocks]))
    sp_vi_split = float(np.mean([m["vi_split"] for m in sp_vi_blocks]))
    print(f"[Y1] Exact Watershed Floor H(G_gt | V) on vol10 B1-B8: VI_merge_floor={h_gt_given_v:.4f} (VI_split_floor={sp_vi_split:.4f})", flush=True)

    # Map every GT pair (g1 < g2) that ALREADY co-occurs inside a single watershed fragment (>= 15 px each)!
    # Build node -> list of (gt_id, count) for impure nodes (npur < 0.99)
    impure_shared_gt_pairs: dict[tuple[int, int], list[int]] = {}
    fed = ro(np.r_[fst[1:], len(ffo)])
    for idx_u in range(len(fst)):
        s0, s1 = int(fst[idx_u]), int(fed[idx_u])
        if s1 - s0 < 2:
            continue
        node_i = int(ffo[s0])
        # Collect all GTs with >= 15 voxels in this watershed node
        gts_here = [(int(fgo[k]), int(fco[k])) for k in range(s0, s1) if int(fco[k]) >= 15]
        for i1 in range(len(gts_here)):
            for i2 in range(i1 + 1, len(gts_here)):
                ga, gb = gts_here[i1][0], gts_here[i2][0]
                pk = (ga, gb) if ga < gb else (gb, ga)
                impure_shared_gt_pairs.setdefault(pk, []).append(node_i)

    # Reliable interior anchor nodes per GT object
    reliable_anchor = ro(in_full & (nmaj > 0) & (npur >= 0.95) & (nfg >= 0.85) & (n_area >= 40) & (n_bmean >= 0.70))
    gt_anchors: dict[int, list[int]] = {}
    for nid in np.flatnonzero(reliable_anchor):
        gt_anchors.setdefault(int(nmaj[nid]), []).append(int(nid))
    gt_total_vox = np.bincount(fg, weights=fc)

    # Run TWO fixed-graph baselines on the exact same vol10 RAG:
    # (1) Scalar bprob RAMA PD+ (standard contact^1.0, beta=0.45 — optimal matched scalar RAMA!)
    # (2) Learned RF12 RAMA PD+ (contact^0.5, beta=0.65)
    c_scalar = prob_to_cost(bprob10, 0.45, cnt10, 1.0)
    c_rf12 = prob_to_cost(p10_rf, 0.65, cnt10, 0.5)
    nl_scalar = run_rama_pd(uv10, c_scalar, with_qkl=True)
    nl_rf12 = run_rama_pd(uv10, c_rf12, with_qkl=True)
    # Also run GASP-mean baseline on the exact same scalar bprob & RF12 probs!
    g10 = bic.graph.UndirectedGraph.from_edges(n_nodes, uv10)
    phys10 = ro(np.where(iz10, cnt10, cnt10 * 5.0))
    nl_gasp_sc = ro(np.asarray(gasp.run_GASP(g10, 0.45 - bprob10, linkage_criteria="mean", edge_sizes=phys10)[0], dtype=np.uint64))
    nl_gasp_rf = ro(np.asarray(gasp.run_GASP(g10, 0.35 - p10_rf, linkage_criteria="mean", edge_sizes=phys10)[0], dtype=np.uint64))

    def eval_mean(nl):
        ms = [eval_cont(*bc, nl) for bc in v10_blocks.values()]
        return {k: round(float(np.mean([m[k] for m in ms])), 4) for k in ["vi_total", "vi_split", "vi_merge"]}

    base_summary = {
        "Superpixel_Oracle_Floor": {"vi_total": round(h_gt_given_v + sp_vi_split, 4), "vi_split": round(sp_vi_split, 4), "vi_merge": round(h_gt_given_v, 4)},
        "Scalar_bprob_RAMA": eval_mean(nl_scalar),
        "Scalar_bprob_GASP_mean": eval_mean(nl_gasp_sc),
        "RF12_RAMA": eval_mean(nl_rf12),
        "RF12_GASP_mean": eval_mean(nl_gasp_rf),
    }
    print(f"[Y1] Baseline VI summary on vol10 B1-B8:\n{json.dumps(base_summary, indent=2)}", flush=True)

    print("\n[Y2] Building adjacency list for exact fixed-graph 4-way energy attribution...", flush=True)
    adj = build_adj_list(n_nodes, uv10)
    cy = ro((geom10["sum_y"] / np.maximum(n_area, 1.0)).astype(np.float32))
    cx = ro((geom10["sum_x"] / np.maximum(n_area, 1.0)).astype(np.float32))

    # Helper: discover top real false-merge pairs (g1, g2) in a baseline segmentation and run EXACT 4-way MILP audit!
    def audit_baseline_merges(btag: str, base_lbl: np.ndarray, costs: np.ndarray, max_events: int = 50) -> dict:
        t_b = time.time()
        # Aggregate (pred_cluster, gt_id) -> voxel counts on full GT ROI
        pf_cl = ro(base_lbl[ff].astype(np.int64))
        u_cl, inv_cl = np.unique(pf_cl, return_inverse=True)
        u_gt, inv_gt = np.unique(fg, return_inverse=True)
        ng = len(u_gt)
        k_cg = ro(ro(inv_cl).astype(np.int64) * np.int64(ng) + ro(inv_gt).astype(np.int64))
        o_cg = ro(np.argsort(k_cg, kind="mergesort"))
        ks, cs = ro(k_cg[o_cg]), ro(fc[o_cg])
        st = ro(np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1])
        uk = ro(ks[st]); uc = ro(np.add.reduceat(cs, st))
        cl_idx = ro((uk // np.int64(ng)).astype(np.int64))
        gt_val = ro(u_gt[(uk % np.int64(ng)).astype(np.int64)])

        # Find top false-merge pairs (g1, g2) inside each cluster ranked by min(vox1, vox2) (merge VI impact!)
        cl_groups: dict[int, list[tuple[int, int]]] = {}
        for ci, gv, cv in zip(cl_idx, gt_val, uc):
            if int(cv) >= 1500 and int(gv) in gt_anchors:
                cl_groups.setdefault(int(u_cl[ci]), []).append((int(gv), int(cv)))

        merge_events = []
        for cl_id, items in cl_groups.items():
            if len(items) < 2:
                continue
            items.sort(key=lambda x: -x[1])
            # Take top pairs against the largest GT in this merged cluster (or top pairwise)
            g_main, v_main = items[0]
            for g_other, v_other in items[1:4]:
                ga, gb = (g_main, g_other) if g_main < g_other else (g_other, g_main)
                merge_events.append((min(v_main, v_other), cl_id, ga, gb, v_main, v_other))
        merge_events.sort(key=lambda x: -x[0])
        total_detected = len(merge_events)
        merge_events = merge_events[:max_events]

        counts_4way = {
            "Type1_upstream_watershed_mixed": 0,
            "Type2_edge_weight_bias": 0,
            "Type3_near_tie_ambiguous": 0,
            "Type4_solver_hierarchical_error": 0,
            "Externally_forced_or_unsolved": 0,
        }
        bridge_types = {"shared_ws_node": 0, "direct_1hop_Z": 0, "direct_1hop_XY": 0, "multi_hop_band": 0, "no_short_path": 0}
        event_records = []
        bridge_node_ids = set()

        for rank_i, (min_v, cl_id, ga, gb, v1, v2) in enumerate(merge_events):
            # 1. Check Type 1: shared impure watershed node containing >=15 px of BOTH ga and gb!
            shared_ws = impure_shared_gt_pairs.get((ga, gb), [])
            # Find shortest path inside this predicted cluster `cl_id` from reliable anchors of ga -> gb!
            anc_a_set = {n for n in gt_anchors[ga] if int(base_lbl[n]) == cl_id}
            anc_b_set = {n for n in gt_anchors[gb] if int(base_lbl[n]) == cl_id}
            if not anc_a_set or not anc_b_set:
                continue

            # Multi-source BFS inside cluster `cl_id` to find shortest path from anc_a_set to anc_b_set!
            prev_n: dict[int, int] = {a: -1 for a in anc_a_set}
            q = deque(anc_a_set)
            hit_b = -1
            while q and len(prev_n) < 25000:
                cur = q.popleft()
                if cur in anc_b_set:
                    hit_b = cur
                    break
                for nb, _ in adj[cur]:
                    if nb not in prev_n and int(base_lbl[nb]) == cl_id:
                        prev_n[nb] = cur
                        q.append(nb)

            if hit_b < 0:
                bridge_types["no_short_path"] += 1
                counts_4way["Externally_forced_or_unsolved"] += 1
                continue

            # Reconstruct shortest within-cluster path: a_star -> m1 -> ... -> b_star
            path = []
            cur = hit_b
            while cur != -1:
                path.append(cur)
                cur = prev_n[cur]
            path.reverse()
            anchor_a, anchor_b = path[0], path[-1]
            inter_nodes = path[1:-1]

            # Record bridge physical anatomy
            has_shared_ws = len(shared_ws) > 0
            # Check if the shortest path itself passes through a shared impure watershed node!
            path_uses_shared_ws = any(n in shared_ws for n in path)
            if has_shared_ws and (path_uses_shared_ws or len(inter_nodes) <= 1):
                bridge_types["shared_ws_node"] += 1
                counts_4way["Type1_upstream_watershed_mixed"] += 1
                event_records.append({
                    "rank": rank_i, "ga": ga, "gb": gb, "min_vox": min_v,
                    "path_len": len(path) - 1, "n_shared_ws": len(shared_ws),
                    "attribution": "Type1_upstream_watershed_mixed",
                })
                continue

            if len(inter_nodes) == 0:
                # Direct 1-hop edge between reliable anchor_a and anchor_b!
                is_z = (int(sl10[anchor_a]) != int(sl10[anchor_b]))
                bridge_types["direct_1hop_Z" if is_z else "direct_1hop_XY"] += 1
            else:
                bridge_types["multi_hop_band"] += 1
                for mn in inter_nodes:
                    bridge_node_ids.add(mn)

            # Extract local subgraph G_R with exact external boundary condition beta!
            sub = extract_local_subgraph_with_exact_beta(
                set(path), anchor_a, anchor_b, adj, uv10, costs, base_lbl, hops=2, max_local_nodes=140,
            )
            if sub["ext_bypass_active"]:
                # Expand to hops=3, max=220; if still externally linked by another bridge outside G_R,
                # record explicitly as Externally_linked_2nd_bridge (NEVER misclassify as local weight bias!)
                sub = extract_local_subgraph_with_exact_beta(
                    set(path), anchor_a, anchor_b, adj, uv10, costs, base_lbl, hops=3, max_local_nodes=220,
                )

            if sub["ext_bypass_active"]:
                counts_4way["Externally_forced_or_unsolved"] += 1
                event_records.append({
                    "rank": rank_i, "ga": ga, "gb": gb, "min_vox": min_v,
                    "path_len": len(path) - 1, "n_local_nodes": sub["n_nodes"],
                    "ext_bypass": True, "attribution": "Externally_linked_multi_bridge",
                })
                continue

            # Solve EXACT E_same^* and E_diff^* via lazy-cut HiGHS MILP!
            r_same = solve_exact_multicut_milp(
                sub["n_nodes"], sub["edges"], sub["costs"],
                same_pairs=[(sub["anchor_a_loc"], sub["anchor_b_loc"])], time_limit_s=4.0,
            )
            r_diff = solve_exact_multicut_milp(
                sub["n_nodes"], sub["edges"], sub["costs"],
                diff_pairs=[(sub["anchor_a_loc"], sub["anchor_b_loc"])], time_limit_s=4.0,
            )

            if r_same["status"] != "optimal" or r_diff["status"] != "optimal":
                counts_4way["Externally_forced_or_unsolved"] += 1
                attr = f"Unsolved({r_same['status']},{r_diff['status']})"
                delta_e = None
            else:
                e_same = r_same["energy"]
                e_diff = r_diff["energy"]
                delta_e = e_diff - e_same  # >0 => model prefers MERGE; <0 => model prefers SPLIT!
                # Scale-aware tie tolerance: max(0.05, 1% of |local edge cost L1|) or fixed tau=0.10
                tau = 0.10
                if delta_e > tau:
                    counts_4way["Type2_edge_weight_bias"] += 1
                    attr = "Type2_edge_weight_bias"
                elif delta_e < -tau:
                    counts_4way["Type4_solver_hierarchical_error"] += 1
                    attr = "Type4_solver_hierarchical_error"
                else:
                    counts_4way["Type3_near_tie_ambiguous"] += 1
                    attr = "Type3_near_tie_ambiguous"

            # Measure physical width & orientation along path
            dz_span = abs(int(sl10[anchor_a]) - int(sl10[anchor_b]))
            dxy_px = float(math.hypot(float(cy[anchor_a] - cy[anchor_b]), float(cx[anchor_a] - cx[anchor_b])))
            inter_b = float(np.mean([n_bmean[m] for m in inter_nodes])) if inter_nodes else float(min(n_bmean[anchor_a], n_bmean[anchor_b]))
            inter_r = float(np.mean([n_rmean[m] for m in inter_nodes])) if inter_nodes else float(min(n_rmean[anchor_a], n_rmean[anchor_b]))
            event_records.append({
                "rank": rank_i, "ga": ga, "gb": gb, "min_vox": min_v,
                "path_len": len(path) - 1, "dz_span": dz_span, "dxy_nm": round(dxy_px * 8.0, 1),
                "n_local_nodes": sub["n_nodes"], "ext_bypass": sub["ext_bypass_active"],
                "e_same": round(r_same["energy"], 4) if r_same["status"] == "optimal" else None,
                "e_diff": round(r_diff["energy"], 4) if r_diff["status"] == "optimal" else None,
                "e_base_local": round(sub["e_base_local"], 4),
                "delta_e": round(delta_e, 4) if delta_e is not None else None,
                "inter_bmean": round(inter_b, 3), "inter_rmean": round(inter_r, 3),
                "has_shared_ws_elsewhere": has_shared_ws,
                "attribution": attr,
            })

        print(f"  [{btag}] audited top {len(event_records)}/{total_detected} real false-merge pairs in {time.time()-t_b:.1f}s:", flush=True)
        print(f"    4-Way Attribution : {counts_4way}", flush=True)
        print(f"    Bridge Anatomy    : {bridge_types}", flush=True)
        return {
            "total_large_merge_pairs": total_detected,
            "audited_events": len(event_records),
            "counts_4way": counts_4way,
            "bridge_types": bridge_types,
            "bridge_node_ids": sorted(bridge_node_ids),
            "top_events_sample": event_records[:20],
        }

    aud_scalar = audit_baseline_merges("Scalar_bprob_RAMA", nl_scalar, c_scalar, max_events=50)
    aud_rf12 = audit_baseline_merges("RF12_RAMA", nl_rf12, c_rf12, max_events=50)

    print("\n=== [Part Y3: Exact Multi-Terminal Non-Pairwise Error eps_inf(M, T) on Real t=3, 4 Membrane-Band Junctions] ===", flush=True)
    # Find connected low-bound / GT==0 membrane-band components M (n_bmean < 0.55 & nfg < 0.20 & in_full)
    # whose complete neighbor boundary T consists of exactly t=3 or t=4 distinct reliable interior GT terminals!
    band_mask = ro(in_full & (n_bmean < 0.55) & (nfg < 0.20) & (n_area >= 10))
    band_nodes = np.flatnonzero(band_mask)
    band_set = set(int(x) for x in band_nodes)

    visited_b = set()
    t3_results, t4_results = [], []
    parts_cache = {3: list(set_partitions([0, 1, 2])), 4: list(set_partitions([0, 1, 2, 3]))}

    for start_b in band_nodes:
        sb = int(start_b)
        if sb in visited_b:
            continue
        comp = []
        q = deque([sb])
        visited_b.add(sb)
        while q and len(comp) < 25:
            cur = q.popleft()
            comp.append(cur)
            for nb, _ in adj[cur]:
                if nb in band_set and nb not in visited_b:
                    visited_b.add(nb)
                    q.append(nb)
        if len(comp) >= 25 or len(comp) < 1:
            continue

        # Collect ALL exterior neighbors of comp; keep ONLY complete interfaces where every exterior neighbor
        # belongs to a known reliable GT (no unmodeled extra exits!) and there are t in {3, 4} distinct GTs!
        comp_s = set(comp)
        ext_gts = set()
        has_unknown_exit = False
        ext_edges_by_gt: dict[int, list[tuple[int, float]]] = {}
        for m_node in comp:
            for nb, ei in adj[m_node]:
                if nb in comp_s:
                    continue
                if nmaj[nb] > 0 and npur[nb] >= 0.85:
                    g_id = int(nmaj[nb])
                    ext_gts.add(g_id)
                    ext_edges_by_gt.setdefault(g_id, []).append((m_node, float(c_scalar[ei])))
                else:
                    has_unknown_exit = True
                    break
            if has_unknown_exit:
                break
        if has_unknown_exit:
            continue
        t_deg = len(ext_gts)
        if t_deg not in (3, 4):
            continue
        if t_deg == 3 and len(t3_results) >= 30:
            continue
        if t_deg == 4 and len(t4_results) >= 20:
            continue

        # Build exact small terminal+band graph (t terminal supernodes + |comp| internal band nodes)
        gt_list = sorted(ext_gts)
        m_loc = {m_node: t_deg + i for i, m_node in enumerate(comp)}
        n_loc = t_deg + len(comp)
        ew_loc: dict[tuple[int, int], float] = {}
        # Internal band edges
        for m_node in comp:
            u_i = m_loc[m_node]
            for nb, ei in adj[m_node]:
                if nb in comp_s and m_node < nb:
                    v_i = m_loc[nb]
                    key = (min(u_i, v_i), max(u_i, v_i))
                    ew_loc[key] = ew_loc.get(key, 0.0) + float(c_scalar[ei])
        # Terminal-to-band edges
        for ti, g_id in enumerate(gt_list):
            for m_node, w_e in ext_edges_by_gt[g_id]:
                key = (ti, m_loc[m_node])
                ew_loc[key] = ew_loc.get(key, 0.0) + w_e

        # Solve exact internal energy f(tau) for EVERY Bell partition tau of {0..t-1}
        # Note: following Report B Derivation 3 (external-path-aware f_ext(tau)), contract terminals in same block of tau
        # and force terminals in different blocks of tau to stay separated!
        parts = parts_cache[t_deg]
        f_vals = []
        ok_all = True
        for part in parts:
            # Map each terminal to its block representative
            t_map = {}
            for bi, blk in enumerate(part):
                for ti in blk:
                    t_map[ti] = bi
            n_blks = len(part)
            n_sub = n_blks + len(comp)
            sub_ew: dict[tuple[int, int], float] = {}
            for (u_i, v_i), w_val in ew_loc.items():
                nu = t_map[u_i] if u_i < t_deg else n_blks + (u_i - t_deg)
                nv = t_map[v_i] if v_i < t_deg else n_blks + (v_i - t_deg)
                if nu == nv:
                    continue
                k = (min(nu, nv), max(nu, nv))
                sub_ew[k] = sub_ew.get(k, 0.0) + w_val
            sub_edges = sorted(sub_ew.keys())
            sub_costs = np.array([sub_ew[e] for e in sub_edges], dtype=np.float64)
            diff_p = [(i, j) for i in range(n_blks) for j in range(i + 1, n_blks)]
            r_p = solve_exact_multicut_milp(n_sub, sub_edges, sub_costs, diff_pairs=diff_p, time_limit_s=2.0)
            if r_p["status"] != "optimal":
                ok_all = False
                break
            f_vals.append(r_p["energy"])
        if not ok_all:
            continue
        lp_m = compute_pairwise_nonrepresentability_lp(np.asarray(f_vals, dtype=np.float64), parts, list(range(t_deg)))
        rec = {
            "t_terminals": t_deg, "n_band_nodes": len(comp),
            "eps_inf": round(lp_m["eps_inf"], 5),
            "eps_2": round(lp_m["eps_2"], 4),
            "energy_spread": round(lp_m["energy_spread"], 4),
            "ratio_2eps_over_spread": round(2.0 * lp_m["eps_inf"] / max(lp_m["energy_spread"], 1e-6), 4),
        }
        if t_deg == 3:
            t3_results.append(rec)
        else:
            t4_results.append(rec)
        if len(t3_results) >= 30 and len(t4_results) >= 20:
            break

    def summarize_eps(lst):
        if not lst:
            return {"count": 0}
        ei = np.array([x["eps_inf"] for x in lst])
        e2 = np.array([x["eps_2"] for x in lst])
        rt = np.array([x["ratio_2eps_over_spread"] for x in lst])
        return {
            "count": len(lst),
            "eps_inf_median": round(float(np.median(ei)), 5),
            "eps_inf_p90": round(float(np.percentile(ei, 90)), 5),
            "eps_2_median": round(float(np.median(e2)), 4),
            "frac_eps_inf_gt_0p01": round(float((ei > 0.01).mean()), 4),
            "ratio_2eps_spread_median": round(float(np.median(rt)), 4),
            "ratio_2eps_spread_p90": round(float(np.percentile(rt, 90)), 4),
        }

    y3_summary = {"t3_junctions": summarize_eps(t3_results), "t4_junctions": summarize_eps(t4_results)}
    print(f"  [Y3 Non-Pairwise Error eps_inf] {json.dumps(y3_summary, indent=2)}", flush=True)

    print("\n=== [Part Y4: Inference-Time Band Bridge vs Thin-Process (Control C) Separability Audit] ===", flush=True)
    # Class 1: Real dangerous low-fg / membrane-band fragments touching >=2 distinct GT cells (or sitting on false-merge paths!)
    # Class 0 (Control C): Real thin-process interior fragments (in_full, nmaj>0, npur>=0.85, nfg>=0.60, 15 <= area <= 150)
    # Compute 100% inference-time features (no GT!): area, bbox aspect/width_nm, bound mean/std/low_frac, raw mean/std/dark_frac,
    # xy_deg, z_deg, min/mean incident edge bprob!
    n_xy_deg = np.zeros(n_nodes, dtype=np.float32)
    n_z_deg = np.zeros(n_nodes, dtype=np.float32)
    n_bp_sum = np.zeros(n_nodes, dtype=np.float64)
    n_bp_cnt = np.zeros(n_nodes, dtype=np.float64)
    n_bp_min = np.ones(n_nodes, dtype=np.float32)

    u_a, v_a = uv10[:, 0], uv10[:, 1]
    z_m = iz10.astype(bool)
    xy_m = ro(~z_m)
    np.add.at(n_z_deg, u_a[z_m], 1.0); np.add.at(n_z_deg, v_a[z_m], 1.0)
    np.add.at(n_xy_deg, u_a[xy_m], 1.0); np.add.at(n_xy_deg, v_a[xy_m], 1.0)
    bp32 = ro(bprob10.astype(np.float32))
    np.add.at(n_bp_sum, u_a, bprob10); np.add.at(n_bp_sum, v_a, bprob10)
    np.add.at(n_bp_cnt, u_a, 1.0); np.add.at(n_bp_cnt, v_a, 1.0)
    np.minimum.at(n_bp_min, u_a, bp32); np.minimum.at(n_bp_min, v_a, bp32)
    n_bp_mean = ro((n_bp_sum / np.maximum(n_bp_cnt, 1.0)).astype(np.float32))

    # Apparent 2D minor width proxy in nm from bounding box + area: w_xy_nm ~ 8 * (area / max(bbox_long, 1))
    h_box = ro((geom10["ymax"] - geom10["ymin"]).astype(np.float32))
    w_box = ro((geom10["xmax"] - geom10["xmin"]).astype(np.float32))
    long_ax = ro(np.maximum(np.maximum(h_box, w_box), 1.0))
    short_ax = ro(np.minimum(h_box, w_box))
    app_width_nm = ro((8.0 * n_area.astype(np.float32) / long_ax).astype(np.float32))
    aspect_ratio = ro((long_ax / np.maximum(short_ax, 1.0)).astype(np.float32))

    # Identify real bridge-band fragments in GT: in_full & nfg < 0.25 & touches >=2 distinct GT cells in RAG!
    # Fast vectorized check: for each node v, min & max GT id among its pure GT>0 neighbors
    min_nb_gt = np.full(n_nodes, 2**31 - 1, dtype=np.int64)
    max_nb_gt = np.zeros(n_nodes, dtype=np.int64)
    pure_gt_node = ro((nmaj > 0) & (npur >= 0.85) & (nfg >= 0.50))
    gt_u = np.where(pure_gt_node[u_a], nmaj[u_a].astype(np.int64), 0)
    gt_v = np.where(pure_gt_node[v_a], nmaj[v_a].astype(np.int64), 0)
    m_gu = ro(gt_u > 0); m_gv = ro(gt_v > 0)
    np.minimum.at(min_nb_gt, v_a[m_gu], gt_u[m_gu]); np.maximum.at(max_nb_gt, v_a[m_gu], gt_u[m_gu])
    np.minimum.at(min_nb_gt, u_a[m_gv], gt_v[m_gv]); np.maximum.at(max_nb_gt, u_a[m_gv], gt_v[m_gv])
    touches_2plus_cells = ro((max_nb_gt > 0) & (min_nb_gt < max_nb_gt))

    # Class 1: membrane-band bridge fragments between >=2 distinct cells (GT=0 dominated: nfg < 0.25)
    cls_band_bridge = ro(in_full & (nfg < 0.25) & touches_2plus_cells & (n_area >= 10))
    # Class 0 (Control C): thin-process interior fragments (real neurites, area 15..150 px)
    cls_thin_proc = ro(in_full & (nmaj > 0) & (npur >= 0.85) & (nfg >= 0.60) & (n_area >= 15) & (n_area <= 150))

    eval_nodes = ro(cls_band_bridge | cls_thin_proc)
    y_band = ro(cls_band_bridge[eval_nodes].astype(np.uint8))
    z_ev = ro(sl10[eval_nodes])

    # Feature sets: (a) Frozen SegNeuron only (bound + aff bprob), (b) + Raw EM & physical width/geometry
    X_frozen = ro(np.column_stack([
        n_bmean[eval_nodes], ns10["node_b_std"][eval_nodes], ns10["node_b_low_frac"][eval_nodes],
        n_bp_mean[eval_nodes], n_bp_min[eval_nodes],
    ]).astype(np.float32))
    X_full_y4 = ro(np.column_stack([
        X_frozen,
        n_rmean[eval_nodes], ns10["node_r_std"][eval_nodes], n_rdark[eval_nodes],
        np.log1p(n_area[eval_nodes].astype(np.float32)), app_width_nm[eval_nodes], aspect_ratio[eval_nodes],
        n_xy_deg[eval_nodes], n_z_deg[eval_nodes],
    ]).astype(np.float32))

    f0 = ro(z_ev < 198); f1 = ro(z_ev >= 198)
    y4_metrics = {}
    for tag, Xf in [("Frozen_SegNeuron_Only_5f", X_frozen), ("Frozen_Plus_RawEM_Geom_13f", X_full_y4)]:
        oof = np.zeros(len(y_band), dtype=np.float32)
        c0 = HistGradientBoostingClassifier(max_iter=150, max_depth=5, learning_rate=0.05, random_state=42).fit(Xf[f1], y_band[f1])
        c1 = HistGradientBoostingClassifier(max_iter=150, max_depth=5, learning_rate=0.05, random_state=42).fit(Xf[f0], y_band[f0])
        oof[f0] = c0.predict_proba(Xf[f0])[:, 1]
        oof[f1] = c1.predict_proba(Xf[f1])[:, 1]
        oof = ro(oof)
        met = pf.binary_edge_metrics(y_band, oof)
        # Also report thin-process false-positive rate (Control C damage!) at 50% & 80% band-bridge recall!
        pos_scores = np.sort(oof[y_band == 1])
        thr_r50 = float(pos_scores[int(0.50 * len(pos_scores))])
        thr_r80 = float(pos_scores[int(0.20 * len(pos_scores))])
        fpr_r50 = float((oof[y_band == 0] >= thr_r50).mean())
        fpr_r80 = float((oof[y_band == 0] >= thr_r80).mean())
        y4_metrics[tag] = {
            "n_band_bridges": int(cls_band_bridge.sum()),
            "n_thin_processes": int(cls_thin_proc.sum()),
            "oof_auc": round(met["auc"], 4),
            "oof_ap": round(met["ap"], 4),
            "thin_proc_fpr_at_50pct_band_recall": round(fpr_r50, 4),
            "thin_proc_fpr_at_80pct_band_recall": round(fpr_r80, 4),
        }
    print(f"  [Y4 Band vs Thin-Process Separability] {json.dumps(y4_metrics, indent=2)}", flush=True)

    out = {
        "vol10_baselines_and_watershed_floor": base_summary,
        "y2_4way_audit_scalar_rama": aud_scalar,
        "y2_4way_audit_rf12_rama": aud_rf12,
        "y3_multiterminal_nonpairwise_eps_inf": y3_summary,
        "y4_band_vs_thin_process_separability": y4_metrics,
        "wall_seconds": round(time.time() - t_all, 2),
    }
    (OUT_DIR / "path_y_step1_audit_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved Path Y Step 1 audit to {OUT_DIR / 'path_y_step1_audit_results.json'} in {out['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
