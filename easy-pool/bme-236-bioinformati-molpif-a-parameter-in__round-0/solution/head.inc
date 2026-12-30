    def interdependency_modeling(self, case):
        from .exact import posterior
        m, b, self.p, self.w, self.f = posterior(case)
        return m,b

    def sample(self, case, contacts, mass, bonds):
        from .reduce import compress
        return compress(case, contacts, mass, bonds, self.p, self.w, self.f)
