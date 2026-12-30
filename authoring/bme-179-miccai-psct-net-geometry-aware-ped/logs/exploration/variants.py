from pathlib import Path
a=Path(__file__).parent
s=(a/'branchcases.py').read_text().replace('52,210','52,350').replace('[-1.,0,1]','[-2.,-1.,0.,1.,2.]').replace('*.053','*.037').replace('42+14*rng.integers(3)','70+14*rng.integers(5)').replace('rng.uniform(.4,.66)','rng.uniform(.52,.76)').replace('    atlas,modes,truth,roi=phantom','    sigma *= .8\n    atlas,modes,truth,roi=phantom')
Path('tests/cases.py').write_text(s)
s=(a/'branchsolver.py').read_text().replace('block_diag(spans,spans,spans)','block_diag(*([spans]*5))').replace('arange(210','arange(350').replace('5,42','5,70').replace('eye(42','eye(70').replace('mu = .53','mu = .64').replace('logp -= 3.6','logp -= 4.2')
Path('solution/back_pro.py').write_text(s)
s=(a/'branchjoint.py').read_text().replace('arange(210','arange(350').replace('15,14','25,14').replace('5,3,14','5,5,14').replace('argmax(1),3','argmax(1),5').replace('.53*best','.64*best').replace('.4,.66','.52,.76').replace('0,.66','0,.76').replace('noise*.093/','noise*.067/')
(a/'a-controls/joint.py').write_text(s)
