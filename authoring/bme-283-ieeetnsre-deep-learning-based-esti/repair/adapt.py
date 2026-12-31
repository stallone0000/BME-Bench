from pathlib import Path
p=Path('report.py')
s=Path('prebalance/report.py').read_text()
s=s[:s.index('rep=load(')] + s[s.index('old=load('):]
s=s.replace("legacy=load('legacy')","legacy=load('new-legacy')").replace(",'replicate1','replicate2'","").replace("else rep if 'replicate' in n else dev","else dev").replace("==672","==688")
s=s[:s.index('repseed=')] + s[s.index("append(f'Fresh seed"):]
s=s.replace('336','344').replace(",('Replication',rep)","").replace('names[:6]','names[:4]').replace('dev,fresh,rep,combined','dev,fresh').replace(",'Replication','Margin','Both unseen','Margin'","").replace(",'Replication'","").replace(",fmt(rep['regimes'][r])","").replace("for d in [dev,fresh,rep]","for d in [dev,fresh]").replace("replication_seed=int(repseed),","").replace(",('replication',rep),('combined_unseen',combined)","")
s=s.replace("old=load('native-original')","old=load('native-original')")
p.write_text(s)
