        obs = np.ones(16)
        for j, node in enumerate(self.graph.lnls.values()):
            for scan, table in zip(findings,calibration):
                if scan[j] < 0:
                    continue
                cm = Modality(*table[j]).confusion_matrix
                for i, st in enumerate(self.graph.state_list):
                    node.state = st[j]
                    obs[i] *= node.comp_obs_prob(scan[j],cm)
        return obs
