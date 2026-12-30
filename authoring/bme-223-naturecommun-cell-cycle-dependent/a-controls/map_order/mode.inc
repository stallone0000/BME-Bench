// Joint likelihood with all pools and both phase bits. Choose the
// maximum-posterior library order, marginalizing all other variables.
Probabilities infer(const Genome& g) {
    Assay data(g);
    vector<int> fixed(g.paths.size(),-1);
    Posterior best;
    for(int h:{0,1}) {
        auto branch=solveBranch(data,h,fixed);
        branch.logZ+=h?log(g.swap_prior):log1p(-g.swap_prior);
        if(branch.logZ>best.logZ) best=move(branch);
    }
    return move(best.rows);
}
