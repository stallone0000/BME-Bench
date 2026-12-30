        c = case
        out = []
        for i, (x,y) in enumerate(c['couch']):
            for g in c['gates'][i]:
                for d, r in zip(c['delay'][i], c['ranges'][i]):
                    out.append(Point(x, y, r, t=g+d, section=i))
        return out
