    from .utils import tokenizer
    raw = tokenizer(rows).numpy()[0]
    starts = np.flatnonzero(raw == 0).tolist()
    stops = starts[1:] + [len(raw)]
    op = SpanBatch(add_position_ids=True)
    op.windows = {s: [(s+1+i, s+1+j) for i, j in intervals]
                  for s, intervals in zip(starts, spans)}
    t, p = op.apply(raw, zip(starts, stops))
    return np.array(t, np.int64), np.array(p, np.int64)
