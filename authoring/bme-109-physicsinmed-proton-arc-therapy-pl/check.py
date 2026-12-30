import phantom
for i in range(12):
 c=phantom.make(i)
 print(i,c['wet'].min(),c['wet'].max(),[len(w) for w in c['windows']])
