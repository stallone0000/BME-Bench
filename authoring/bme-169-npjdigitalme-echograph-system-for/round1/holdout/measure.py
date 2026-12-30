"""Forward probability model, independent of the decoder."""
from collections import Counter, defaultdict
import numpy as np
from reader import materialize
from utils import tokenize

def extract_facts_from_ann(ann):
    entities = ann["entities"]
    roots = {}
    for eid, ent in entities.items():
        if not ent["relations"]:
            roots[eid] = []
    for eid, ent in entities.items():
        if ent["relations"]:
            for kind, target_id in ent["relations"]:
                roots[target_id].append((ent["tokens"].lower(), ent["label"], kind))
    facts = Counter()
    for eid, deps in roots.items():
        ent = entities[eid]
        facts[((ent["tokens"].lower(), ent["label"]), tuple(sorted(deps)))] += 1
    return facts


def fact_weight(fact):
    (_, root_lbl), deps = fact
    if root_lbl == "MEAS":
        return 10
    for _, dep_lbl, _ in deps:
        if dep_lbl == "MEAS":
            return 10
    return 1


def reference_audit_counts(hyp_ann, ref_ann):
    hf = extract_facts_from_ann(hyp_ann)
    rf = extract_facts_from_ann(ref_ann)
    h_mass = sum(fact_weight(f) * c for f, c in hf.items())
    r_mass = sum(fact_weight(f) * c for f, c in rf.items())
    m_mass = sum(fact_weight(f) * min(c, rf[f]) for f, c in hf.items() if f in rf)
    return [int(m_mass), int(h_mass), int(r_mass)]


def _logsumexp_1d(arr):
    m = np.max(arr)
    if not np.isfinite(m):
        return -np.inf
    return float(m + np.log(np.sum(np.exp(arr - m))))


def _enumerate_legal_choices(sentence):
    groups = sentence["groups"]
    optional = sentence["optional"]
    ports = sentence["ports"]
    G = len(groups)
    legal = []
    cur = [0] * G
    used = set()

    def dfs(g):
        if g == G:
            legal.append(tuple(cur))
            return
        if optional[g]:
            cur[g] = -1
            dfs(g + 1)
        for k, alt in enumerate(groups[g]):
            key = (ports[g], alt[4])
            if key not in used:
                used.add(key)
                cur[g] = k
                dfs(g + 1)
                used.remove(key)

    dfs(0)
    return legal


def _facts_for_choice(tokens_hyp, roots, groups, choices):
    root_deps = [[], []]
    for g, k in enumerate(choices):
        if k == -1:
            continue
        a_s, a_e, a_lbl, a_kind, a_dest = groups[g][k][:5]
        dep_tok = " ".join(tokens_hyp[a_s: a_e + 1]).lower()
        root_deps[a_dest].append((dep_tok, a_lbl, a_kind))
    facts = Counter()
    for r_idx, (r_s, r_e, r_lbl) in enumerate(roots):
        rtok = " ".join(tokens_hyp[r_s: r_e + 1]).lower()
        facts[((rtok, r_lbl), tuple(sorted(root_deps[r_idx])))] += 1
    return facts


def tables(packet):
    sents = packet["sentences"]
    sent_data = []
    for i, s in enumerate(sents):
        tok_hyp = tokenize(s["text"])
        ref_ann = materialize(s)
        ref_facts = extract_facts_from_ann(ref_ann)
        B_i = sum(fact_weight(f) * c for f, c in ref_facts.items())
        roots = s["roots"]
        groups = s["groups"]
        G_i = len(groups)

        legal = _enumerate_legal_choices(s)
        L = len(legal)
        assert L > 0

        w = np.zeros((L, 3), dtype=np.float64)
        span_lists = []
        edge_lists = []
        fact_counters = []
        M_vals = np.zeros(L, dtype=np.int64)

        for idx, ch in enumerate(legal):
            s_keys = []
            e_keys = []
            w0 = w1 = w2 = 0.0
            for g, k in enumerate(ch):
                if k == -1:
                    continue
                alt = groups[g][k]
                a_s, a_e, a_lbl, a_kind, a_dest, node, edge = alt
                w0 += node[0] + edge[0]
                w1 += node[1] + edge[1]
                w2 += node[2] + edge[2]
                s_keys.append((a_s, a_e, a_lbl))
                e_keys.append((a_s, a_e, roots[a_dest][0], roots[a_dest][1], a_kind))
            w[idx, 0] = w0
            w[idx, 1] = w1
            w[idx, 2] = w2
            span_lists.append(s_keys)
            edge_lists.append(e_keys)
            fc = _facts_for_choice(tok_hyp, roots, groups, ch)
            fact_counters.append(fc)
            M_vals[idx] = sum(fact_weight(f) * min(c, ref_facts[f]) for f, c in fc.items() if f in ref_facts)

        cond_p = np.zeros((L, 3), dtype=np.float64)
        cond_M = np.zeros((3, 21), dtype=np.float64)
        for m in range(3):
            e_m = _logsumexp_1d(w[:, m])
            pm = np.exp(w[:, m] - e_m)
            cond_p[:, m] = pm
            for a_val in range(21):
                mask = (M_vals == a_val)
                if np.any(mask):
                    cond_M[m, a_val] = float(np.sum(pm[mask]))

        sent_data.append({
            "G": G_i,
            "B": B_i,
            "ref_ann": ref_ann,
            "ref_facts": ref_facts,
            "legal": legal,
            "legal_to_idx": {ch: idx for idx, ch in enumerate(legal)},
            "span_lists": span_lists,
            "edge_lists": edge_lists,
            "fact_counters": fact_counters,
            "M_vals": M_vals,
            "cond_p": cond_p,
            "cond_M": cond_M,
        })

    return sent_data


def update(q, h, u, score, capacity, mass, match):
    # Two work units per unmatched measurement, one per other unmatched fact.
    n_meas, n_other = divmod(mass - match, 10)
    backlog = max(0, q - capacity) + 2*n_meas + n_other
    diverted = max(0, backlog - 5)
    return [min(backlog, 5), 3 if diverted else max(0, h-1), u+diverted, score+match]


class Law:
    def __init__(self):
        # Keep two marginal distributions with the same latent state.
        # Neither accumulator influences any transition probabilities.
        self.alpha = {(0,0): np.array([[[1.,0.,0.]],[[1.,0.,0.]]])}
        self.mass = self.steps = 0

    def advance(self, doc, i, sd):
        self.mass += sd['B']
        self.steps += 1
        width = self.mass+1
        flow, diversion = np.zeros((6,4,21)), np.zeros((6,4*self.steps+1))
        nxt = defaultdict(lambda: np.zeros((2,width,3)))
        modes = np.zeros(3)
        for (q,h), state in self.alpha.items():
            if i:
                logits = np.array(doc['links'][i-1])
            else:
                logits = np.tile(doc['initial'], (3,1))
                if self.steps>1:
                    logits += doc['bridge']
            logits += np.array(doc['pressure'])*(q/5.) + np.array(doc['escalation'])*(h/3.)
            trans = np.exp(logits)
            trans /= trans.sum(1,keepdims=True)
            prior = state @ trans
            mix = prior[0].sum(0)
            modes += mix
            for m in np.unique(sd['M_vals']):
                m = int(m)
                a,b,d,_ = update(q,h,0,0,doc['service'][i],sd['B'],m)
                new = prior * sd['cond_M'][:,m]
                flow[q,h,m] += new[0].sum()
                nxt[a,b][0,m:m+state.shape[1]] += new[0]
                # U has support bounded by 4 per field and also by total mass.
                n = min(state.shape[1],width-d)
                nxt[a,b][1,d:d+n] += new[1,:n]
        self.alpha = nxt
        pmf = np.zeros(width)
        for (q,h), both in nxt.items():
            pmf += both[0].sum(1)
            u = both[1].sum(1)
            diversion[q,:len(u)] += u[:diversion.shape[1]]
        for arr in (pmf,diversion,flow,modes):
            assert abs(arr.sum()-1)<1e-10
        return sd['cond_p']@modes, flow, diversion, pmf


def evaluate(doc, data, answer, law, ledger):
    rows, audits = answer
    assert len(rows)==len(audits)==16
    assert all(len(r)==len(data) for r in rows+audits)
    loss = np.zeros(4)
    for i, sd in enumerate(data):
        probs, flow, divert, pmf = law.advance(doc,i,sd)
        diff = -probs
        for j,row in enumerate(rows):
            assert all(type(x) is int for x in row[i]+audits[j][i])
            v = sd['legal_to_idx'][tuple(row[i])]
            m = int(sd['M_vals'][v])
            B = sd['B']
            if audits[j][i] != [m,B,B]:
                raise ValueError('wrong audit counts')
            q,h,u,s = ledger[j]
            flow[q,h,m] -= 1/16
            ledger[j] = update(q,h,u,s,doc['service'][i],B,m)
            q,h,u,s = ledger[j]
            divert[q,u] -= 1/16
            diff[v] += 1/16
        node,edge,fact = (defaultdict(float) for _ in range(3))
        for v,d in enumerate(diff):
            for k in sd['span_lists'][v]:
                node[k] += d
            for k in sd['edge_lists'][v]:
                edge[k] += d
            for k,n in sd['fact_counters'][v].items():
                fact[k] += d*n
        loss[0] += sum(x*x for a in (node,edge) for x in a.values())/(2*sd['G'])
        loss[1] += sum(fact_weight(k)*x*x for k,x in fact.items())/sd['B']
        loss[2] += np.sum(flow**2)
        loss[3] += np.sum(divert**2)
    p = pmf.cumsum()[:-1]
    q = np.bincount([l[3] for l in ledger],minlength=len(pmf)).cumsum()[:-1]/16
    ratio = np.abs(p-q).mean()/(0.0005+np.abs(p-np.rint(16*p)/16).mean())
    split = np.zeros((2,len(pmf)))
    for (_,h),both in law.alpha.items():
        split[int(h>0)] += both[0].sum(1)
    observed = np.zeros_like(split)
    for _,h,_,s in ledger:
        observed[int(h>0),s] += 1/16
    p,q = split.cumsum(1), observed.cumsum(1)
    strata = np.abs(p-q).mean()/(0.0005+np.abs(p-np.rint(16*p)/16).mean())
    return np.r_[loss/len(data),ratio,strata]
