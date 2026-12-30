from pathlib import Path
d=Path(__file__).resolve().parent
a=d.parent
t=a.parents[1]/'tasks'/a.name
p=Path('hibf_util.cpp')
orig=(a.parents[1]/'easy-pool'/(a.name+'__round-1')/'solution'/p).read_text()
s=orig[:orig.index('Layout HIBF::partition')] + (d/'partition').read_text()+orig[orig.index('void HIBF::multiIndexing'):]
s=s.replace('for(auto& bin:bins) avg+=bin.size()/double(bins.size());','''unsigned active=0;
    for(auto& bin:bins) if(bin.size()) {avg+=bin.size(); active++;}
    if(!active) return {};
    avg/=active;''')
baseline=a/'a-controls'/'strong_competent_baseline'
(baseline/p).write_text(s.replace('pack(move(spill),2)','pack(move(spill))'))
s=s[:s.index('// Balance')] + (d/'planner').read_text().replace('stripe(', 'pack(')+s[s.index('static Layout makeLayer'):]
(t/'solution'/p).write_text(s)
