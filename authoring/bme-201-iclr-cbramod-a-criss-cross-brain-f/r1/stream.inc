    def submit(model, snap, p):
        frame = p["frame"]
        public = bench.Frame(*(v.clone() if torch.is_tensor(v) else v for v in frame))
        inputs = [p[k].clone() for k in ("pilot","mask","readout","basis")]
        data = torch.from_numpy(p["Y"].copy())
        model.frame = public
        z,r = bench.measure(model,*inputs)
        reference = torch.from_numpy(p['response'])
        for t,ref,label in [(z,p['cot'],'pullback'),(r,reference,'transfer')]:
            error = _check_tensor(t,tuple(ref.shape),ref.dtype,label)
            if error:
                raise ValueError(error)
        trans = r.detach().clone()
        result = model.recover(trans,data,p['sigma'],len(p['ids']),len(p['bad']),len(p['X'])//3)
        if not isinstance(result,(list,tuple)) or len(result)!=2:
            raise ValueError("expected (Xhat,Uhat)")
        for t,ref,label in zip(result,[p['X'],p['U']],['X','U']):
            error = _check_tensor(t,ref.shape,torch.float64,label)
            if error:
                raise ValueError(error)
        pairs = list(zip(inputs,[p[k] for k in ("pilot","mask","readout","basis")]))
        pairs += [(trans,r),(data,torch.from_numpy(p["Y"]))]
        pairs += [(v,w) for v,w in zip(public,frame) if torch.is_tensor(w)]
        if model.frame is not public or any(not torch.equal(v,w) for v,w in pairs):
            raise ValueError("input mutation")
        errs = _verify_model_intact(model,snap)
        if errs or torch.get_num_threads()!=1:
            raise ValueError(errs or "thread change")
        return tuple(t.detach().clone() for t in (z,r,*result))

    # Generate the next epoch only after committing and scoring this one.
    ratios = []
    check_stream = []
    for family in REGIMES:
        family_rows = []
        for replica in range(2):
            cid = f'{family}_{replica}'
            hist = []
            try:
                for p in session(family,replica,bench):
                    if not hist:
                        model = bench.sensor(p["seed"])
                        snap = _snapshot_model(model)
                    hist.append(p)
                    z,r,x,u = submit(model,snap,p)
                    if family=="contact_dropout" and replica==0:
                        check_stream.append((z,r,x,u))
                    report = assess(hist,x.numpy(),u.numpy())
                    pb = _rel_frob_err(z,p["cot"])
                    tr = _rel_frob_err(r,torch.from_numpy(p["response"]))
                    report.update(pullback=pb,transfer=tr)
                    row = [report["ratios"][k] for k in READOUT_NAMES]
                    family_rows.append(row)
                    ok = (pb<=CALIB_TOL and tr<=CALIB_TOL and report['hard']
                          and np.all(np.asarray(row)<=INDIV_RATIO_MAX))
                    record_case(f'{cid}_e{len(hist)-1}',family,ok,report)
            except Exception as exc:
                record_case(cid+"_interrupted",family,False,dict(error=str(exc),
                            traceback=traceback.format_exc(limit=5)))
        if len(family_rows)==2*EPOCHS:
            worst = np.max(family_rows,axis=0)
            ratios.extend(family_rows)
            record_case(family+'_worst',family,np.all(worst<=INDIV_RATIO_MAX),
                        dict(worst=dict(zip(READOUT_NAMES,worst)),limit=INDIV_RATIO_MAX))
        else:
            record_case(family+'_worst',family,False,dict(error='incomplete stream'))
        print(family,len(family_rows),"frames",round(time.perf_counter()-t_start,2),flush=True)

    try:
        if len(check_stream)!=EPOCHS:
            raise ValueError("incomplete original")
        diffs = []
        for i,p in enumerate(session('contact_dropout',0,bench)):
            if i==0:
                model = bench.sensor(p['seed'])
                snap = _snapshot_model(model)
            current = submit(model,snap,p)
            diffs += [_rel_frob_err(a,b) for a,b in zip(current,check_stream[i])]
        record_case("determinism_rerun","calibration_adversarial",np.all(np.asarray(diffs)<=1e-6),
                    dict(max_relative_difference=max(diffs)))
    except Exception as exc:
        record_case("determinism_rerun","calibration_adversarial",False,dict(error=str(exc)))

    values = np.asarray(ratios) if len(ratios)==2*EPOCHS*len(REGIMES) else np.full((1,5),np.inf)
    agg_means = dict(zip(READOUT_NAMES,values.mean(axis=0)))
    agg_maxes = dict(zip(READOUT_NAMES,values.max(axis=0)))
    record_case("pooled_mean","aggregate_sla_and_resources",np.all(values.mean(axis=0)<=MEAN_RATIO_MAX),
                dict(means=agg_means,limit=MEAN_RATIO_MAX))

