"""Check public and private fields agree exactly on all four motion families."""
import numpy as np
import action_utils as public
import ref_ops as private
import suite_gen
for k in range(len(suite_gen.REGIME_NAMES)):
    for i in range(6):
        clip = suite_gen.generate_scored_clip(k,i)
        q,enc,f,b = [clip[key] for key in ("Q","enc","f","baseline")]
        x = enc[3:-3]
        for pose in (q,x):
            np.testing.assert_array_equal(public.stereo(pose,f,b),private.stereo(pose,f,b))
        for states in [(q,f),(x,f),(x,f,q)]:
            count = 0
            for (i1,s1,p1),(i2,s2,p2) in zip(public.fields(*states),private.fields(*states),strict=True):
                assert i1 == i2 == 1 + 5*count
                np.testing.assert_array_equal(s1,s2)
                assert len(p1)==len(p2)==6
                for a,z in zip(p1,p2):
                    np.testing.assert_array_equal(a,z)
                count += 1
            assert count == 15
        assert not any(private.score_clip(q,q,f))
print("24 clips, three field paths, all planes identical, zero self error")
