// Use a full sequencing posterior as the input to a second exact update
// on every marker panel. The two stages communicate marginal beliefs.
Probabilities infer(const Genome& g) {
    Problem sequencing(g,false);
    auto rows=calibrate(sequencing);
    Genome copy=g;
    copy.windows.clear();
    copy.late.clear();
    Problem joint(copy);
    for(int v=0;v<joint.n;v++){
        auto& weights=joint.factors[v].logw;
        for(int j=0;j<joint.dims[v];j++) {
            int k=v<(int)joint.original.size()?joint.original[v][j]:j;
            weights[j]=log(max(1e-300,rows[v][k]));
        }
    }
    auto out=calibrate(joint);
    out.pop_back();
    return out;
}
