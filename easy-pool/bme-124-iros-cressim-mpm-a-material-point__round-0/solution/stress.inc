namespace tissue {
M computeStress(const M& F, M& memory, float mu, float fraction, float retention) {
    M stress;
    computeNeoHookeanStress(F,3*mu,mu,stress);
    M elastic = mu*(F*F.transpose()-M::Identity());
    M result = stress - fraction*memory;
    memory = retention*memory + (1-retention)*elastic;
    return result;
}
}
