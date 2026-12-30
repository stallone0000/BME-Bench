"""Rolling inference with latent expression states and diploid uncertainty."""
from itertools import permutations
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import logsumexp, softmax


def inherited_anchor(count, total, freq, het, ambient, rho):
    """Infer one count source for the overlap, leaving new loci at their prior."""
    w = count.shape[1] // 2
    f = np.clip(freq, 1e-8, 1-1e-8)
    base = np.log(np.stack(((1-f)**2, 2*f*(1-f), f**2), axis=1))
    alt = count[:, :w, None]
    ref = total[:, :w, None] - alt

    def joint(heterozygote, background):
        expression = np.column_stack((np.zeros(w), heterozygote, np.ones(w)))
        p = .009 + .982*((1-background)*expression + background*ambient[:w, None])
        # Temper the effective counts to allow for uncertain donor assignments.
        return base[:w] + .83*(alt*np.log(p) + ref*np.log1p(-p))

    # Only discovery has a fixed expression state. Later transfers pool both
    # states. Compare genotype-marginal evidence over the whole shared block.
    discovery = joint(het[:w], rho)
    readout = joint(np.full(w, .5), rho + .04)
    anchor = np.broadcast_to(base, count.shape + (3,)).copy()
    anchor[:, :w] = max((readout, discovery), key=lambda x: logsumexp(x, axis=-1).sum())
    return anchor


def linked_readout(count, total, alt, ref, k, freq, het, ambient, rho, rate, burst, minor, prior):
    m, l = alt.shape
    row, col = np.nonzero(alt+ref)
    depth = np.repeat(np.arange(1,5), np.arange(2,6))
    a = np.concatenate([np.arange(i+1) for i in range(1,5)])
    r = depth-a
    d = (alt+ref)[row,col].astype(int)
    code = 14*col + d*(d+1)//2-1 + alt[row,col]
    features = csr_matrix((np.ones(len(row), 'f'), (row,code)), shape=(m,l*14))

    anchor = inherited_anchor(count, total, freq, het, ambient, rho)
    post = softmax(anchor,axis=-1).astype('f')
    b = rho+.04
    h = np.stack((het,1-het))
    expr = np.stack((0*h,h,1+0*h),axis=-1)
    p = .009+.982*((1-b)*expr+b*ambient[None,:,None])

    def kernel(q):
        # Shape (locus, category, ...genotypes). Binomial coefficient cancels.
        x = q[:,None]
        shape = (1,14)+(1,)*(q.ndim-1)
        i,j = a.reshape(shape),r.reshape(shape)
        return ((1-burst)*x**i*(1-x)**j+burst*((j==0)*x+(i==0)*(1-x))).astype('f')

    likelihood = np.stack([kernel(q).reshape(-1,3) for q in p])
    loglike = np.log(likelihood)
    offsets = features.indptr[:-1]
    cells = np.arange(m)
    chosen = np.zeros(m, int)
    message = np.zeros((len(row),3),'f')

    def exclude():
        z = post[chosen[row],col]*np.exp(-message)
        return z/z.sum(1,keepdims=True)

    def single_scores(cavity):
        scores = np.empty((m,2,k))
        for t in range(2):
            pred = np.einsum('lcg,klg->lck',likelihood[t].reshape(l,14,3),post)
            scores[:,t] = features @ np.log(pred.reshape(-1,k))
            own = np.einsum('ig,ig->i',cavity,likelihood[t,code])
            scores[cells,t,chosen] = np.bincount(row,np.log(own),minlength=m)
        return scores.reshape(m,-1)

    def update(weights, major_mass=None):
        nonlocal chosen, message, post
        weights = weights.reshape(m,2,k)
        mass = weights.sum(1)
        if major_mass is not None:
            mass += major_mass.sum(1)
        chosen = mass.argmax(1)
        # Only use a droplet's leading donor for panel adaptation.
        state = weights[cells,:,chosen].astype('f')
        message = sum(state[row,t,None]*loglike[t,code] for t in range(2))
        if major_mass is not None:
            # Doublets also inform the major donor's genotype. Approximate
            # the unknown minor contribution by its population mean here.
            background = .009 + .982*((1-b)*freq + b*ambient)
            state = major_mass[cells,:,chosen].astype('f')
            for t in range(2):
                mixed = (1-minor)*p[t] + minor*background[:,None]
                message += state[row,t,None]*np.log(kernel(mixed).reshape(-1,3)[code])
        index = chosen[row]*l+col
        evidence = np.stack([np.bincount(index,x,minlength=l*k).reshape(k,l)
                             for x in message.T],axis=-1)
        post = softmax(anchor+evidence,axis=-1).astype('f')

    for temp in (1.25,1.,1.):
        update(.80*softmax(single_scores(exclude())/temp,axis=1))

    i,j = np.triu_indices(k,1)
    n = len(i)
    kernels = [[kernel((1-minor)*x[:,:,None] + minor*y[:,None,:]).reshape(l,14*3,3)
                for y in p] for x in p]

    def classify():
        # Conditional on the major contributor, integrate over both possible
        # expression states and all genotypes of each minor partner.
        cavity = exclude()
        single = single_scores(cavity)
        pair = np.zeros((m,2,k,2,k))
        best = single.max(1)
        genotype = np.ascontiguousarray(post.transpose(1,2,0))
        for t in range(2):
            matrices = [(q @ genotype).reshape(-1,3,k) for q in kernels[t]]
            table = np.concatenate(matrices,axis=2)
            rr,major = np.nonzero(single[:,t*k:(t+1)*k] >= best[:,None]-10)
            for start in range(0,len(rr),128):
                rows = rr[start:start+128]
                dom = major[start:start+128]
                feat = features[rows]
                ix = np.repeat(np.arange(len(rows)), np.diff(feat.indptr))
                obs = offsets[rows[ix]]+np.arange(len(ix))-feat.indptr[ix]
                leading = dom[ix]
                q = post[leading,col[obs]]
                same = leading == chosen[row[obs]]
                q[same] = cavity[obs[same]]
                pred = np.einsum('ig,igk->ik',q,table[code[obs]])
                ll = np.add.reduceat(np.log(pred),feat.indptr[:-1],axis=0)
                pair[rows,t,dom] = np.exp(ll.astype(float)-best[rows,None]).reshape(-1,2,k)
        for donor in range(k):
            pair[:,:,donor,:,donor] = 0
        return np.exp(single-best[:,None]), pair.reshape(m,2*k,2*k)

    def link(single, pair, odds):
        # Assignment weights integrate a shared event across the two libraries.
        # Swapping the ordered state/donor axes makes the second view comparable.
        scale = np.sqrt(odds / (2*(k-1)))
        u = np.column_stack((single, pair.reshape(m,-1)*scale))
        u = u.reshape(-1,10,u.shape[-1])
        left = u[:,:5]
        right = u[:,5:].copy()
        right[:,:,2*k:] = right[:,:,2*k:].reshape(-1,5,2*k,2*k).swapaxes(2,3).reshape(len(u),5,-1)
        compat = np.maximum(left @ right.swapaxes(1,2), 1e-250)
        perms = np.array(list(permutations(range(5))))
        # Exact marginal of each edge over all perfect matchings.
        scores = np.log(compat)[:,np.arange(5),perms].sum(2)
        weight = softmax(scores,axis=1)
        edge = (weight @ np.eye(5)[perms].reshape(120,25)).reshape(-1,5,5)
        factor = edge/compat
        a = left * (factor @ right)
        b2 = right * (factor.swapaxes(1,2) @ left)
        b2[:,:,2*k:] = b2[:,:,2*k:].reshape(-1,5,2*k,2*k).swapaxes(2,3).reshape(len(u),5,-1)
        joint = np.concatenate((a,b2),axis=1).reshape(m,-1)
        joint /= np.maximum(joint.sum(1,keepdims=True), 1e-250)
        return joint[:,:2*k],joint[:,2*k:].reshape(m,2,k,2,k)

    odds = prior/(1-prior)
    sing,pairs = link(*classify(), odds)
    update(sing, pairs.sum((3,4)))
    sing,pairs = link(*classify(), np.sqrt(odds*.28/.72))
    oriented = pairs.sum((1,3))
    both = oriented[:,i,j]+oriented[:,j,i]
    prob = np.column_stack((sing.reshape(m,2,k).sum(1),both))
    prob = (prob+1e-7)/(prob.sum(1,keepdims=True)+prob.shape[1]*1e-7)
    return np.clip(post[:,:,1].astype(float)*.5+post[:,:,2],0,1),prob
"""Discovery component of the pooled allele engine."""
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.sparse.linalg import eigsh
from scipy.sparse import csr_matrix
from scipy.special import softmax, logsumexp


def observations(alt, ref):
    """Pack expressed loci in cell order. cell_data here is the REF fraction."""
    cells = len(alt)
    cell, locus = np.nonzero(alt + ref)
    size = np.bincount(cell, minlength=cells)
    max_loci = int(size.max()) if len(cell) else 1
    cell_data = np.zeros((cells, max_loci))
    cell_loci = np.zeros((cells, max_loci), dtype=int)
    weights = np.zeros((cells, max_loci))
    if len(cell):
        index = np.arange(len(cell)) - (np.cumsum(size) - size)[cell]
        ref_c, alt_c = ref[cell, locus], alt[cell, locus]
        cell_data[cell, index] = ref_c / (ref_c + alt_c)
        cell_loci[cell, index] = locus
        weights[cell, index] = 1.0
    return cell_data, cell_loci, weights


def initialize(alt, ref, k, freq, het, ambient, rho, rate):
    n_cells, n_loci = alt.shape
    if k <= 2 or n_cells < 4 * k:
        return np.full((k, n_loci), 0.5), np.ones(n_cells), np.zeros(k)

    d = alt.astype(np.float32) + ref
    mu = (alt.sum(0) + 1.0) / (d.sum(0) + 2.0)
    fractions, loci, observed = observations(alt, ref)
    rows, slot = np.nonzero(observed)
    col = loci[rows, slot]
    alt_nz = alt[rows, col].astype(np.float32)
    ref_nz = ref[rows, col].astype(np.float32)

    # Exact diploid observation model for discovery capture.
    pred = 0.009 + 0.982 * (
        (1.0 - rho) * np.stack((np.zeros_like(het), het, np.ones_like(het)))
        + rho * ambient
    )
    pred = np.clip(pred, 1.0e-6, 1.0 - 1.0e-6)
    pred_buf = np.clip(pred + 0.08 * rate * (ambient[None, :] - pred), 1.0e-6, 1.0 - 1.0e-6)
    log_pred = np.log(pred)
    log_1m_pred = np.log1p(-pred)
    log_pred_buf = np.log(pred_buf)
    log_1m_pred_buf = np.log1p(-pred_buf)
    hwe_log = np.log(
        np.stack(((1.0 - freq) ** 2, 2.0 * freq * (1.0 - freq), freq ** 2)).clip(1.0e-12)
    )

    a_sp = csr_matrix(alt, dtype=np.float64)
    r_sp = csr_matrix(ref, dtype=np.float64)

    def emp_center(w):
        at = a_sp.T.dot(w).T
        rt = r_sp.T.dot(w).T
        return np.clip((at + 2.0 * mu) / (at + rt + 2.0), 0.002, 0.998)

    def diploid_stats(a_cnt, r_cnt, buffered=True):
        lp_p = log_pred_buf if buffered else log_pred
        lp_q = log_1m_pred_buf if buffered else log_1m_pred
        lp = (
            hwe_log[:, None, :]
            + a_cnt[None, :, :] * lp_p[:, None, :]
            + r_cnt[None, :, :] * lp_q[:, None, :]
        )
        ev = logsumexp(lp, axis=0).sum(axis=1)
        post = softmax(lp, axis=0)
        c_dip = np.clip((post * pred[:, None, :]).sum(axis=0), 0.002, 0.998)
        dos = 0.5 * post[1] + post[2]
        return ev, c_dip, dos

    def diploid_ev_1d(a_cnt, r_cnt, buffered=True):
        lp_p = log_pred_buf if buffered else log_pred
        lp_q = log_1m_pred_buf if buffered else log_1m_pred
        lp = hwe_log + a_cnt[None, :] * lp_p + r_cnt[None, :] * lp_q
        peak = lp.max(axis=0)
        return float((peak + np.log(np.exp(lp - peak).sum(axis=0))).sum())

    def score(c):
        return a_sp.dot(np.log(c).T) + r_sp.dot(np.log1p(-c).T)

    def pair_analysis(c, ll, top_m=5):
        """Evaluate singlet vs top-candidate pair likelihoods for every droplet."""
        m = min(top_m, c.shape[0])
        order = np.argsort(-ll, axis=1)[:, :m]
        best_ll = ll[np.arange(n_cells), order[:, 0]]
        second_ll = ll[np.arange(n_cells), order[:, 1]]
        c32 = c.astype(np.float32)
        pair_with_0 = np.full(n_cells, -np.inf)
        pair_excl_0 = np.full(n_cells, -np.inf)
        all_pairs = []
        profiles = [c32[order[rows, p], col] for p in range(m)]
        for p, cp in enumerate(profiles):
            for q in range(p + 1, m):
                mix = 0.5 * (cp + profiles[q])
                pll = np.bincount(
                    rows,
                    weights=alt_nz * np.log(mix) + ref_nz * np.log1p(-mix),
                    minlength=n_cells,
                )
                all_pairs.append(pll)
                if p == 0:
                    pair_with_0 = np.maximum(pair_with_0, pll)
                else:
                    pair_excl_0 = np.maximum(pair_excl_0, pll)
        all_pairs = np.column_stack(all_pairs) if all_pairs else np.full((n_cells, 1), -np.inf)
        return order, best_ll, second_ll, pair_with_0, pair_excl_0, all_pairs

    def singlet_support(c, ll, top_m=5):
        """Unique singlet support per cluster against both other singlets and other pairs."""
        order, best_ll, second_ll, pair_with_0, pair_excl_0, all_pairs = pair_analysis(c, ll, top_m=top_m)
        label = order[:, 0]
        competitor = np.maximum(second_ll, pair_excl_0) if rate > 0.0 else second_ll
        sgap = best_ll - competitor
        support = np.bincount(label, weights=np.clip(sgap - 3.0, 0.0, 30.0), minlength=c.shape[0])
        ucount = np.bincount(label, weights=(sgap > 3.0).astype(np.float64), minlength=c.shape[0])
        return label, order, best_ll, pair_with_0, pair_excl_0, sgap, support, ucount, all_pairs

    def subset_unique_support(c_cand, idx_sub, other_c):
        """Count cells in idx_sub that uniquely prefer c_cand over all other_c singlets and pairs."""
        a_s = a_sp[idx_sub]
        r_s = r_sp[idx_sub]
        ll_self = a_s.dot(np.log(c_cand)) + r_s.dot(np.log1p(-c_cand))
        ll_oth = a_s.dot(np.log(other_c).T) + r_s.dot(np.log1p(-other_c).T)
        m = min(4, other_c.shape[0])
        ord_o = np.argsort(-ll_oth, axis=1)[:, :m]
        comp = ll_oth[np.arange(len(idx_sub)), ord_o[:, 0]]
        if rate > 0.0 and m >= 2:
            a_d = alt[idx_sub].astype(np.float32)
            r_d = ref[idx_sub].astype(np.float32)
            sr, sc = np.nonzero(a_d + r_d)
            anz, rnz = a_d[sr, sc], r_d[sr, sc]
            oc32 = other_c.astype(np.float32)
            for p in range(m):
                cp = oc32[ord_o[sr, p], sc]
                for q in range(p + 1, m):
                    mix = 0.5 * (cp + oc32[ord_o[sr, q], sc])
                    pll = np.bincount(
                        sr,
                        weights=anz * np.log(mix) + rnz * np.log1p(-mix),
                        minlength=len(idx_sub),
                    )
                    comp = np.maximum(comp, pll)
        sg = ll_self - comp
        return float((sg > 3.0).sum()), float(np.clip(sg - 3.0, 0.0, 30.0).sum())

    # Stage 1: Spectral overclustering + diploid-guarded fragment merging.
    x = np.zeros((n_cells, n_loci), dtype=np.float64)
    x[rows, col] = (1.0 - fractions[rows, slot] - mu[col]) * np.sqrt(
        d[rows, col] / (0.08 + mu[col] * (1.0 - mu[col]))
    )
    x = (x / np.linalg.norm(x, axis=1, keepdims=True).clip(0.001)).astype(np.float32)
    gram = x @ x.T
    np.fill_diagonal(gram, 0.0)
    affinity = np.maximum(gram, 0.0) ** 2
    scale = 1.0 / np.sqrt(affinity.sum(1).clip(0.001))
    affinity *= scale[:, None] * scale
    _, v = eigsh(affinity, k=k, which='LA', v0=np.ones(n_cells, dtype=np.float32), tol=1.0e-5)
    z = v[:, :-1]
    z = z / np.linalg.norm(z, axis=1, keepdims=True).clip(1.0e-4)

    m0 = min(10 * k, max(k, n_cells // 4))
    tree = linkage(z, method='ward')
    groups = fcluster(tree, m0, criterion='maxclust') - 1
    m = int(groups.max()) + 1

    # Merge micro-clusters ONLY when the exact diploid Bayes factor is positive.
    # This coalesces same-donor fragments while refusing to merge related donors
    # or absorb doublet micro-clusters into real donors.
    sz = np.bincount(groups, minlength=m)
    membership = csr_matrix((np.ones(n_cells, np.float32), (groups, np.arange(n_cells))),
                            shape=(m, n_cells))
    a_cls = (membership @ alt).astype(np.float64)
    r_cls = (membership @ ref).astype(np.float64)
    x_cls = membership @ x
    evs, _, _ = diploid_stats(a_cls, r_cls, buffered=True)
    gram_c = x_cls @ x_cls.T
    alive = np.ones(m, dtype=bool)
    rejected = np.zeros((m, m), dtype=bool)
    np.fill_diagonal(rejected, True)

    while alive.sum() > k:
        diag = np.maximum(gram_c.diagonal(), 1.0e-8)
        sc = 1.0 / np.sqrt(diag)
        corr = gram_c * sc[:, None] * sc
        corr[~alive, :] = -np.inf
        corr[:, ~alive] = -np.inf
        corr[rejected] = -np.inf
        idx_max = int(np.argmax(corr))
        i, j = divmod(idx_max, m)
        if corr[i, j] <= 0.05:
            break
        merged = diploid_ev_1d(a_cls[i] + a_cls[j], r_cls[i] + r_cls[j], buffered=True)
        gain = merged - evs[i] - evs[j]
        if gain > 0.0:
            a_cls[i] += a_cls[j]
            r_cls[i] += r_cls[j]
            sz[i] += sz[j]
            evs[i] = merged
            old = gram_c[i, i] + gram_c[j, j] + 2.0 * gram_c[i, j]
            gram_c[i] += gram_c[j]
            gram_c[:, i] = gram_c[i]
            gram_c[i, i] = old
            alive[j] = False
            rejected[i, :] = False
            rejected[:, i] = False
            rejected[i, i] = True
        else:
            rejected[i, j] = True
            rejected[j, i] = True

    act = np.flatnonzero(alive)
    top_k = act[np.argsort(-sz[act])[:k]]
    _, c, _ = diploid_stats(a_cls[top_k], r_cls[top_k], buffered=True)

    # Stage 2: Smooth annealed empirical EM to settle initial profiles cleanly.
    for temp in (1.5, 1.0, 1.0):
        ll = score(c)
        w = softmax(ll / temp, axis=1)
        c = emp_center(w)

    # Stage 3: Convergent duplicate/doublet-sink replacement + split & orphan-clique repair.
    def propose_split(h, idx, other_c):
        da = d[idx]
        delta = (alt[idx] - da * c[h]) / np.sqrt(da.clip(1.0))
        cov = delta @ delta.T
        np.fill_diagonal(cov, 0.0)
        pc = np.linalg.eigh(cov)[1][:, -1]
        a_sub = a_sp[idx]
        r_sub = r_sp[idx]
        base_ev = diploid_ev_1d(alt[idx].sum(0), ref[idx].sum(0), buffered=True)
        best = None
        for q_thresh, invert in ((0.75, False), (0.25, True), (0.50, False)):
            thr = np.quantile(pc, q_thresh)
            side = (pc < thr) if invert else (pc > thr)
            if side.sum() < 5 or (~side).sum() < 5:
                continue
            w2 = np.column_stack((side.astype(np.float64), (~side).astype(np.float64)))
            for temp2 in (1.5, 1.0, 1.0, 1.0):
                at2 = a_sub.T.dot(w2).T
                rt2 = r_sub.T.dot(w2).T
                c2 = np.clip((at2 + 2.0 * mu) / (at2 + rt2 + 2.0), 0.002, 0.998)
                ll2 = a_sub.dot(np.log(c2).T) + r_sub.dot(np.log1p(-c2).T)
                w2 = softmax(ll2 / temp2, axis=1)
            part = ll2.argmax(1)
            left = idx[part == 0]
            right = idx[part == 1]
            if len(left) < 10 or len(right) < 10:
                continue
            a_lr = np.vstack((alt[left].sum(0), alt[right].sum(0))).astype(np.float64)
            r_lr = np.vstack((ref[left].sum(0), ref[right].sum(0))).astype(np.float64)
            ev_lr, _, dos_lr = diploid_stats(a_lr, r_lr, buffered=True)
            gain = float(ev_lr.sum() - base_ev)
            if gain <= 30.0:
                continue
            if float(np.abs(dos_lr[0] - dos_lr[1]).mean()) < 0.08:
                continue
            c_left = np.clip((a_lr[0] + 2.0 * mu) / (a_lr[0] + r_lr[0] + 2.0), 0.002, 0.998)
            c_right = np.clip((a_lr[1] + 2.0 * mu) / (a_lr[1] + r_lr[1] + 2.0), 0.002, 0.998)
            u_l, s_l = subset_unique_support(c_left, left, np.vstack((other_c, c_right[None, :])))
            u_r, s_r = subset_unique_support(c_right, right, np.vstack((other_c, c_left[None, :])))
            min_u = min(u_l, u_r)
            min_s = min(s_l, s_r)
            if min_u < 10.0 or min_s < 120.0:
                continue
            score_prop = min_s + 0.25 * gain
            if best is None or score_prop > best[0]:
                best = (score_prop, gain, h, c_left, c_right, min_u, min_s)
        return best

    exp_het = float((2.0 * freq * (1.0 - freq)).mean())
    max_repair_steps = max(12, k)
    for _ in range(max_repair_steps):
        ll = score(c)
        label, order, best_ll, pair_w0, pair_e0, sgap, support, ucount, _ = singlet_support(c, ll, top_m=5)

        # Compute full-cluster diploid posteriors to detect universal doublet sinks (excess heterozygosity).
        a_all = np.zeros((k, n_loci), dtype=np.float64)
        r_all = np.zeros((k, n_loci), dtype=np.float64)
        a_cur = np.zeros((k, n_loci), dtype=np.float64)
        r_cur = np.zeros((k, n_loci), dtype=np.float64)
        for h in range(k):
            idx_a = np.flatnonzero(label == h)
            if len(idx_a):
                a_all[h] = alt[idx_a].sum(0)
                r_all[h] = ref[idx_a].sum(0)
            idx_u = np.flatnonzero((label == h) & (sgap > 0.0))
            if len(idx_u) < 6:
                idx_u = idx_a
            if len(idx_u):
                a_cur[h] = alt[idx_u].sum(0)
                r_cur[h] = ref[idx_u].sum(0)

        lp_exact = (
            hwe_log[:, None, :]
            + a_all[None, :, :] * log_pred[:, None, :]
            + r_all[None, :, :] * log_1m_pred[:, None, :]
        )
        het_excess = softmax(lp_exact, axis=0)[1].mean(axis=1) - exp_het
        ev_cur, _, dos_cur = diploid_stats(a_cur, r_cur, buffered=True)

        # Universal doublet sinks have massively inflated heterozygosity vs diploid HWE expectation
        # (typically +0.20..+0.35 vs <= +0.06 for real donors and <= +0.09 for 2-donor merges).
        sink_bad = {h for h in range(k) if het_excess[h] > 0.13}

        dup_bad = set()
        dup_keep = set()
        for u in range(k):
            if u in sink_bad:
                continue
            for v_id in range(u + 1, k):
                if v_id in sink_bad or u in dup_bad or v_id in dup_bad:
                    continue
                ddiff = float(np.abs(dos_cur[u] - dos_cur[v_id]).mean())
                is_dup = ddiff < 0.08
                if not is_dup and ddiff < 0.14:
                    mgain = diploid_ev_1d(a_cur[u] + a_cur[v_id], r_cur[u] + r_cur[v_id], buffered=True) - ev_cur[u] - ev_cur[v_id]
                    is_dup = mgain > 0.0
                if is_dup:
                    su = support[u] + 15.0 * ucount[u] + (label == u).sum()
                    sv = support[v_id] + 15.0 * ucount[v_id] + (label == v_id).sum()
                    if su >= sv:
                        dup_keep.add(u)
                        dup_bad.add(v_id)
                    else:
                        dup_keep.add(v_id)
                        dup_bad.add(u)

        confirmed_bad = dup_bad | sink_bad
        min_ucnt = max(12.0, 0.25 * n_cells / k)
        # Weak, doublet-contaminated clusters (low unique singlets + elevated heterozygosity)
        # must also be replaceable and excluded from blocking clean split proposals.
        weak_polluted = {h for h in range(k) if ucount[h] < min_ucnt and het_excess[h] > 0.06}
        replaceable_bad = confirmed_bad | weak_polluted
        bad_slots = []
        for h in range(k):
            if h in dup_keep:
                continue
            if (h in replaceable_bad) or (ucount[h] < min_ucnt) or (support[h] < max(150.0, 3.5 * n_cells / k)):
                bad_slots.append(h)
        if not bad_slots:
            break
        bad_slots.sort(
            key=lambda h: (
                0 if h in confirmed_bad else (1 if h in weak_polluted else 2),
                -het_excess[h] if h in replaceable_bad else 0.0,
                ucount[h] >= min_ucnt,
                support[h],
            )
        )

        proposals = []
        for h in range(k):
            if h in replaceable_bad:
                continue
            idx = np.flatnonzero(label == h)
            if len(idx) < 22:
                continue
            other_idx = [u for u in range(k) if u != h and u not in replaceable_bad]
            if not other_idx:
                other_idx = [u for u in range(k) if u != h]
            prop = propose_split(h, idx, c[other_idx])
            if prop is not None:
                proposals.append(prop)
        proposals.sort(key=lambda t: t[0], reverse=True)

        protected = {p[2] for p in proposals} | dup_keep
        avail_bad = [h for h in bad_slots if h not in protected]

        touched = []
        if proposals and avail_bad:
            max_batch = min(3, len(proposals), len(avail_bad))
            for (_, gain, h, c_left, c_right, min_u, min_s), bad in zip(proposals[:max_batch], avail_bad[:max_batch]):
                if (bad not in replaceable_bad) and (ucount[bad] >= min_ucnt) and (min_s <= support[bad] + 150.0):
                    continue
                c[h] = c_left
                c[bad] = c_right
                touched.extend([h, bad])

        # Orphan clique recovery for scattered missing relatives or doublet-sink replacements.
        if not touched and avail_bad:
            bad = avail_bad[0]
            if (bad in replaceable_bad) or (ucount[bad] < min_ucnt):
                pool_mask = np.isin(label, avail_bad) | (sgap < 3.0)
                if rate > 0.0:
                    pool_mask |= (np.maximum(pair_w0, pair_e0) > best_ll + 1.0)
                pool = np.flatnonzero(pool_mask)
                if len(pool) >= 16:
                    xp = x[pool]
                    aff_p = np.maximum(xp @ xp.T, 0.0) ** 2
                    np.fill_diagonal(aff_p, 0.0)
                    deg = aff_p.sum(1)
                    seed_order = np.argsort(-deg)
                    used_seeds = np.zeros(len(pool), dtype=bool)
                    other_idx = [u for u in range(k) if u != bad and u not in replaceable_bad]
                    if not other_idx:
                        other_idx = [u for u in range(k) if u != bad]
                    best_orphan = None
                    for s_pos in seed_order:
                        if used_seeds[s_pos]:
                            continue
                        nb_sz = min(22, max(12, len(pool) // 4))
                        nbrs = np.argsort(-aff_p[s_pos])[:nb_sz]
                        clique = np.unique(np.r_[s_pos, nbrs])
                        used_seeds[clique] = True
                        sub = pool[clique]
                        c_seed = np.clip((alt[sub].sum(0) + 2.0 * mu) / (d[sub].sum(0) + 2.0), 0.002, 0.998)
                        c_try = c.copy()
                        c_try[bad] = c_seed
                        for temp_t in (1.5, 1.0, 1.0):
                            ll_t = score(c_try)
                            w_t = softmax(ll_t / temp_t, axis=1)
                            c_upd = emp_center(w_t)
                            c_try[bad] = c_upd[bad]
                        ll_t = score(c_try)
                        lbl_t = ll_t.argmax(1)
                        idx_b = np.flatnonzero(lbl_t == bad)
                        if len(idx_b) < 12:
                            continue
                        u_b, s_b = subset_unique_support(c_try[bad], idx_b, c_try[other_idx])
                        if u_b >= 12.0 and ((bad in confirmed_bad) or s_b > support[bad] + 150.0):
                            if best_orphan is None or s_b > best_orphan[0]:
                                best_orphan = (s_b, u_b, c_try[bad].copy())
                        if used_seeds.sum() >= min(len(pool), 120):
                            break
                    if best_orphan is not None:
                        c[bad] = best_orphan[2]
                        touched.append(bad)

        if not touched:
            break

        good = [h for h in range(k) if h not in set(touched)]
        for temp in (2.0, 1.0):
            cand = emp_center(softmax(score(c) / temp, axis=1))
            cand[good] = c[good]
            c = cand
        for temp in (1.0, 1.0):
            c = emp_center(softmax(score(c) / temp, axis=1))

    # Stage 4: Final exact Bayes singlet reliability weights & clean diploid-buffered polish.
    def bayes_singlet_weight(c_now):
        ll_now = score(c_now)
        if rate <= 0.0:
            return ll_now, np.ones(n_cells, dtype=np.float64)
        order_now, _, _, _, _, all_pairs = pair_analysis(c_now, ll_now, top_m=6)
        top_sing = ll_now[np.arange(n_cells)[:, None], order_now]
        log_sing = logsumexp(top_sing, axis=1) + np.log((1.0 - rate) / k)
        n_pairs_total = k * (k - 1) / 2.0
        log_dub = logsumexp(all_pairs, axis=1) + np.log(rate / n_pairs_total)
        w_sing = 1.0 / (1.0 + np.exp(np.clip(log_dub - log_sing, -40.0, 40.0)))
        return ll_now, w_sing

    for _ in range(6):
        ll, weight = bayes_singlet_weight(c)
        w = softmax(ll, axis=1) * weight[:, None]
        at = a_sp.T.dot(w).T
        rt = r_sp.T.dot(w).T
        _, c_new, _ = diploid_stats(at, rt, buffered=True)
        diff_c = float(np.abs(c_new - c).max())
        c = c_new
        if diff_c < 1.0e-4:
            break

    ll, weight = bayes_singlet_weight(c)
    label = ll.argmax(1)
    # Lock the k//2 smallest/most-vulnerable clusters to protect rare and related donors
    # from high-temperature annealing drift inside the compiled Rust operator.
    eff_size = np.bincount(label, weights=weight, minlength=k)
    locks = np.zeros(k, dtype=np.float64)
    locks[np.argsort(eff_size)[: k // 2]] = 1.0
    return np.clip(c, 0.002, 0.998), weight, locks


def resolve(count, total, alt, ref, k, freq, het, ambient, rho, rate, burst, minor, prior):
    """Fit this capture independently, then align donors by shared loci."""
    from scipy.optimize import linear_sum_assignment
    # Average the two expression biases at initialization. Seed with the local
    # capture instead of importing discovery or committed singlet counts.
    b = rho+.04
    prof, rel, _ = initialize(alt,ref,k,freq,np.full_like(het,.5),ambient,b,prior)
    score = alt@np.log(prof.T)+ref@np.log1p(-prof.T)
    w = alt.shape[1]//2
    weights = (softmax(score,axis=1)*rel[:,None]).T
    dep = (alt+ref).astype(float)
    factor = 1/(1+burst*np.maximum(dep-1,0))
    local = weights@(alt*factor)
    size = weights@(dep*factor)
    local[:,w:] = 0
    size[:,w:] = 0
    g,p = linked_readout(local,size,alt,ref,k,freq,het,ambient,rho,rate,burst,minor,prior)
    target = softmax(inherited_anchor(count,total,freq,het,ambient,rho),axis=-1)
    dos = .5*target[...,1]+target[...,2]
    similarity = (dos[:,:w]-freq[:w])@(g[:,:w]-freq[:w]).T
    _, order = linear_sum_assignment(-similarity)
    ii,jj=np.triu_indices(k,1)
    columns = np.zeros((k,k),int)
    columns[ii,jj]=columns[jj,ii]=np.arange(len(ii))+k
    return g[order],p[:,np.r_[order,columns[order[ii],order[jj]]]]
