from subprocess import check_output
with open('smoke.in') as f:
    row=check_output(['./caller'],stdin=f,text=True).split()
assert len(row)==78
assert all(len(s)==3 and set(s)<=set('01') for s in row[:4])
assert set(row[4:6])<=set(('0','1'))
probs=list(map(float,row[6:]))
assert all(0<=p<=1 for p in probs[:48])
assert all(abs(sum(probs[i:i+3])-1)<=1e-6 for i in range(0,36,3))
print("Interface OK")
