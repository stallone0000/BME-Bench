    # Independent serialization, no calls into the upstream packer.
    ids,pos = [],[]
    for row, windows in zip(rows,spans):
        letters = [4+"LAGVSERTIDPKQNFYMHWCXBUZO".index(a) for a in row.upper() if a!="-"]
        body = [(0,0)]
        extra = []
        cursor = 0
        for i,(a,b) in enumerate(windows):
            body.extend((letters[j],j+1) for j in range(cursor,a))
            body.append((33+i,a+1))
            extra.append((33+i,a+1))
            extra.extend((letters[j],j+1) for j in range(a,b))
            cursor = b
        body.extend((letters[j],j+1) for j in range(cursor,len(letters)))
        for x,y in body + ([(2,0)] if extra else []) + extra:
            ids.append(x)
            pos.append(y)
    return np.array(ids),np.array(pos)
