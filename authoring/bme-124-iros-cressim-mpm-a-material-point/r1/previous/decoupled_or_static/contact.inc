namespace tissue {
void resolveRigidCollision(const Pair& tools,const std::vector<Site>& sites,
                           std::vector<Impulses>& impulses) {
    // Full overlap response but prescribe the instrument velocities.
    for(size_t i=0;i<sites.size();i++){
        auto& s=sites[i];
        M A=M::Identity(), D[2];
        V rhs=s.v,drive[2];
        for(int j=0;j<2;j++){
            auto t=s.tangent[j];
            D[j]=s.resistance[j]*(M::Identity()-(1-s.drag[j])*t.outerProduct(t));
            drive[j]=computeVelocityAtRigidBody(tools[j].free.v,tools[j].free.w,s.arm[j]);
            A+=D[j];
            rhs+=D[j]*drive[j];
        }
        V u=A.inverse()*rhs;
        for(int j=0;j<2;j++) impulses[i][j]=(D[j]*(drive[j]-u))*s.mass;
    }
}
}
