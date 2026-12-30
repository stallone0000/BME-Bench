        # The candidate has no directory access to upcoming releases or answers.
        os.chmod(batch_dir,0o700)
        os.chmod(out_dir,0o700)
        def evaluate(steps):
            return run_stream(screen_bin,build_dir,steps,out_dir,auditor_bin,canonical_scores)
        for name,steps in workloads.edge_streams(batch_dir):
            try:
                _,digest,dt=evaluate(steps)
                record("exact_semantics_boundary",name,True,"exact",{"runtime_sec":dt})
                if len(steps)>1:
                    record(fam_sec,"unprivileged_determinism",digest==evaluate(steps)[1],"stream replay")
            except Exception as exc:
                record("exact_semantics_boundary",name,False,str(exc))

        per_trace=[]
        offset=int(os.getenv("TRACE_OFFSET","0"))
        for name,steps in workloads.generate_scored_batches(batch_dir, canonical_scores, offset):
            try:
                hist,digests,dt=evaluate(steps)
            except Exception as exc:
                record(name,"full_stream",False,str(exc))
                continue
            costs=trace_cost(hist)
            per_trace.append(costs)
            bad=[k for k,v in costs.items() if v>SINGLE_LIMITS[k]]
            record(name,"full_stream",not bad,", ".join(bad) or "exact and within limits",
                   {"metrics":{k:float(x) for k,x in costs.items()},"epochs":hist,
                    "digests":digests,"runtime_sec":dt})
        metrics_mean_out={}
        metrics_max_out={}
        if len(per_trace)!=6:
            record("pooled","streams_complete",False,f"audited {len(per_trace)}/6")
        else:
            for k in MEAN_LIMITS:
                values=[x[k] for x in per_trace]
                for table,limit,value in [(metrics_max_out,SINGLE_LIMITS[k],max(values)),
                                           (metrics_mean_out,MEAN_LIMITS[k],sum(values)/6)]:
                    table[k]=dict(value=float(value),limit=float(limit),
                                  headroom_pct=float(100*(1-value/limit)),passed=value<=limit)
                record("pooled",k,metrics_mean_out[k]["passed"],
                       f'mean {float(sum(values)/6):.6f} / {float(MEAN_LIMITS[k])}, max {float(max(values)):.6f} / {float(SINGLE_LIMITS[k])}')

