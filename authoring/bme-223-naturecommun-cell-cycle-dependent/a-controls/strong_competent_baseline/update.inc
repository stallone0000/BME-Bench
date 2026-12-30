// Two exact updates with a product-of-marginals approximation between them.
// Pass on the order posterior as well as all individual path beliefs.
Probabilities infer(const Genome& g) {
    Genome noisy=g;
    noisy.pools.clear();
    Assay windows(noisy);
    vector<int> fixed(g.paths.size(),-1);
    Posterior sequencing;
    double orderLogMass[2];
    for(int h:{0,1}) {
        auto branch=solveBranch(windows,h,fixed);
        branch.logZ+=h?log(g.swap_prior):log1p(-g.swap_prior);
        orderLogMass[h]=branch.logZ;
        sequencing.include(move(branch));
    }

    Genome markers=g;
    markers.windows.clear();
    markers.late.clear();
    Assay counts(markers);
    for(size_t v=0;v<g.paths.size();v++)
        for(size_t j=0;j<counts.states[v].size();j++)
            counts.states[v][j].logp=log(max(1e-300,sequencing.rows[v][j]));
    Posterior result;
    for(int h:{0,1}) {
        auto branch=solveBranch(counts,h,fixed);
        branch.logZ+=orderLogMass[h]-sequencing.logZ;
        result.include(move(branch));
    }
    for(size_t v=g.paths.size();v<result.rows.size();v++)
        result.rows[v]=move(sequencing.rows[v]);
    return move(result.rows);
}
