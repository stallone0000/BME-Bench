from pathlib import Path
import sys
root=Path(sys.argv[1])
p=root/'cohorts.py'
s=p.read_text().replace('import backbone','import backbone\nimport drift\n\nBASE_SEED = 3915302640')
s=s.replace('CELLS_PER_COHORT = 64','CELLS_PER_COHORT = 80').replace('cohort of 64','cohort of')
s=s.replace('    gA: float\n','''    gA: float
    measured: torch.Tensor
    history: torch.Tensor
    monitors: torch.Tensor
    sd: torch.Tensor
    truth: torch.Tensor
    noise: torch.Tensor
    steps: torch.Tensor
''',1)
s=s.replace('rng = np.random.default_rng(spec["seed"])','''rng = np.random.default_rng([BASE_SEED, spec["seed"]])
    controls = np.random.default_rng([BASE_SEED, spec["seed"], 1])''')
s=s.replace('        cells.append(','''        measured, history, monitors, sd, truth = drift.acquire(
            controls, cohort_idx, torch.stack((clean_r, clean_a)))
        cells.append(''').replace('                gA=gA,','''                gA=gA,
                measured=measured, history=history, monitors=monitors, sd=sd,
                truth=truth, noise=torch.stack((noise_r, noise_a)), steps=steps,''')
p.write_text(s)
p=root/'grade.py'
s=p.read_text().replace('import cohorts','import cohorts\nfrom drift import REGIMES')
s=s[:s.index('    "rna_response"')]+'''    "shared": {"pooled": .005, "worst": .007},
    "private": {"pooled": .006, "worst": .008},
    "response": {"pooled": .013, "worst": .017},
    "sensitivity": {"pooled": .039, "worst": .05},
'''+s[s.index('    "conditional_contrast"'):]
s=s.replace('def _evaluate_cohort_worker(','''def corrections(profile, inputs):
    args = tuple(x.clone() for x in inputs)
    if hasattr(profile, "calibrate"):
        pred = profile.calibrate(*args)
    else:
        pred = torch.zeros_like(args[1])
    if any(not torch.equal(x,y) for x,y in zip(inputs,args)):
        raise ValueError("modified technical controls")
    if not (isinstance(pred, torch.Tensor) and pred.dtype == torch.float64
            and pred.device.type == "cpu" and pred.shape == (2,2,24)
            and torch.isfinite(pred).all()):
        raise ValueError("invalid calibration")
    return pred.contiguous().clone()


def _evaluate_cohort_worker(''')
s=s.replace('            det_W =','            det_C = corrections(det_prof, det_cell_payload["controls"])\n            det_W =').replace('                det_W.contiguous()', '                det_C.numpy().tobytes() + det_W.contiguous()')
s=s.replace('                    rna_in = cell_case.rna.clone()\n                    atac_in = cell_case.atac.clone()', '''                    c = cell_case
                    estimate = corrections(prof, (c.history, c.monitors, c.sd))
                    error = (estimate-c.truth).square().mean((1,2)).sqrt()
                    clean = c.measured - estimate.sum(0)
                    diff = backbone.GaussianDiffusion()
                    paths = [cohorts._reference_path(diff, x, z, c.steps)
                             for x,z in zip(clean,c.noise)]
                    if not all(torch.isfinite(x).all() for x in paths):
                        raise ValueError("invalid base path")
                    rna_in, atac_in = (x.clone() for x in paths)''')
s=s.replace('rna_in, cell_case.rna','rna_in, paths[0]').replace('atac_in, cell_case.atac','atac_in, paths[1]')
s=s.replace('ref_blk, cell_case.rna, cell_case.atac, W=W','ref_blk, *paths, W=W')
s=s[:s.index('                    metrics["rna_response"]')]+'''                    metrics["shared"].append(error[0].item())
                    metrics["private"].append(error[1].item())
                    metrics["response"].append(math.hypot(rna_resp, atac_resp)/math.sqrt(2))
                    metrics["sensitivity"].append(math.hypot(rna_sens, atac_sens)/math.sqrt(2))
'''+s[s.index('                    metrics["conditional_contrast"]'):]
s=s.replace('        det_cell = cohorts.generate_cohort(0).cells[0]', '''        det_cell = cohorts.generate_cohort(0).cells[0]
        controls = (det_cell.history, det_cell.monitors, det_cell.sd)''')
s=s.replace('            W1 =','            C1 = corrections(diff_mod.Profile(), controls)\n            W1 =').replace('            W_mid =','            corrections(diff_mod.Profile(), (other_cell.history, other_cell.monitors, other_cell.sd))\n            W_mid =').replace('            W2 =','            C2 = corrections(diff_mod.Profile(), controls)\n            W2 =')
s=s.replace('exact_same = bool(', 'exact_same = torch.equal(C1,C2) and bool(').replace('                W1.contiguous()', '                C1.numpy().tobytes() + W1.contiguous()')
s=s.replace('        "block_state": det_cell.block_state,','        "controls": controls,\n        "block_state": det_cell.block_state,')
s=s.replace('all_768_cells','all_960_cells')
s=s.replace('if mkey in ("rna_response", "atac_response", "rna_sensitivity", "atac_sensitivity"):', '''if mkey in ("shared", "private"):
            fam = "technical_calibration"
        elif mkey in ("response", "sensitivity"):''')
s=s.replace('vals = [all_cohorts[i]["means"][mkey] for i in range(12)]','''vals = [float(np.mean([all_cohorts[i]["means"][mkey] for i in pair]))
                for _,pair,*_ in REGIMES]''')
s=s.replace('all_cohorts[worst_idx]["name"]','REGIMES[worst_idx][0]').replace('worst_cohort','worst_regime')
s=s.replace('"per_cohort": {all_cohorts[i]["name"]: vals[i] for i in range(12)},','"per_regime": {reg[0]: value for reg,value in zip(REGIMES,vals)},')
s=s.replace('def main() -> int:', '''def json_safe(item):
    if isinstance(item, float) and not math.isfinite(item):
        return None
    if isinstance(item, dict):
        return {k: json_safe(v) for k,v in item.items()}
    if isinstance(item, list):
        return [json_safe(v) for v in item]
    return item


def main() -> int:''').replace('json.dumps(report, indent=2','json.dumps(json_safe(report), allow_nan=False, indent=2')
p.write_text(s)
