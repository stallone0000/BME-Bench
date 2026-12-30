"""Shape, transport and import checks on a small calibration phantom."""
import json
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

from fedrad.runtime.experiment_runner import run_three_scenario_benchmark
from fedrad.runtime.respiratory import track_phase


def main():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        sites = ["A", "B"]
        manifest = dict(participating_sites=sites, heldout_sites=["H"],
                        regime_id="smoke", total_training_rounds=2,
                        epochs_per_round=1, local_epochs=2)
        (root / "manifest.json").write_text(json.dumps(manifest))
        shape = (12, 16, 16)
        spacing = (2., 1.5, 1.5)
        affine = np.diag((*spacing, 1.))
        label = np.zeros(shape, np.uint8)
        label[3:7, 3:7, 3:7] = 1
        label[6:10, 7:11, 9:13] = 2
        label[3:7, 10:13, 4:9] = 3
        hu = np.array([-780., -30., -400., 10.], np.float32)[label]
        hu[:, :2] = -1000
        hu[:, -2:] = 50
        info = {"seg_info": [dict(label_name=name, label_int=i)
                            for i,name in enumerate(["Clear Label","Cons","GGO","PE"])]}
        for name in sites + ["H"]:
            hospital = root / ("sites" if name in sites else "heldout") / name
            for path, arr in [("train_raw/tr/ct/image",hu), ("train_raw/tr/seg/mask",label),
                              ("test/imagesTs/te_0000",hu), ("test/labelsTs/te",label)]:
                out = hospital / (path+".nii.gz")
                out.parent.mkdir(parents=True,exist_ok=True)
                nib.save(nib.Nifti1Image(arr,affine),out)
            (hospital/"train_raw/tr/seg/mask.json").write_text(json.dumps(info))
        result = run_three_scenario_benchmark(str(root),str(root/"out"),seed=7)
        audit = result["backend_audit"]
        assert audit["all_transfers_encrypted"] and not audit["privacy_violations"]
        assert {-2,-1,0,1,2} <= set(audit["rounds_submitted"])
        file = root/"out/predictions/scenario2_gen_no_local/FL_leave_out/H/te.nii.gz"
        mask = np.asarray(nib.load(file).dataobj,dtype=np.uint8)
        assert mask.shape == shape
        xyz = np.random.default_rng(5).uniform(-6,6,(40,3))
        scan = np.full_like(hu,np.nan)
        scan[5] = hu[5]
        field,state = track_phase(hu,mask,spacing,scan,np.column_stack([xyz,xyz]).astype('f'),b'')
        assert field.shape == (3,*shape) and np.isfinite(field).all()
        assert isinstance(state,bytes) and len(state)<=4096
        print("SMOKE OK")


if __name__ == "__main__":
    main()
