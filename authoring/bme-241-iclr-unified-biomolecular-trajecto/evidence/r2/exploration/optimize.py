from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
p=t/'solution/method.py'
s=(a/'evidence/r2/pilot/method.py').read_text()
s=s.replace("""    shifts = np.einsum('isc,ticjd->tscjd', np.stack([states>0,states<0]).astype(float),delta)
    cent = shifts.mean(3)""","""    cent = np.einsum('isc,ticd->tscd',np.stack([states>0,states<0]).astype(float),delta.mean(3))""")
s=s.replace('    shift = pred.reshape(n+1,52,3)\n    shift -= shift.mean(1,keepdims=True)','    shift = pred.reshape(n+1,52,3)\n    shift = shift - shift.mean(1,keepdims=True)')
s=s.replace('    # Reconstruct the actual uncentered displacement before scaling.\n    pred = delta[:,0]*(states>0)[...,None,None]+delta[:,1]*(states<0)[...,None,None]\n','')
s=s.replace('range(18)','range(13)').replace('(1,4,8,13)','(1,5,10)').replace('(3,7,12,16)','(2,6,11)').replace('(0,1,3,5,8,11,14,16)','(0,1,3,5,8,11)')
p.write_text(s)
