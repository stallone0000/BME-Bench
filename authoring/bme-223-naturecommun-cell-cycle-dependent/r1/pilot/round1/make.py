from pathlib import Path
a=Path.cwd()
root=a.parents[1]
src=(root/'easy-pool'/(a.name+'__round-0')/'tests/verify_engine.cpp').read_text()
def replace(first,last,new):
 global src
 i=src.index(first)
 j=src.index(last,i+len(first))
 src=src[:i]+new+src[j:]
replace('constexpr int NUM','struct Rng', '''constexpr int NUM_PANELS = 6;
constexpr int CALLS_PER_PANEL = 2000;
constexpr int MODES[]={1,3,4,6,9,11};
constexpr double CEIL_POOLED[5]={1,1,1,1,1};
constexpr double CEIL_PANEL[5]={1,1,1,1,1};
const char* METRIC_NAMES[]={"foldback","fused","ring","phase_pair","lineage_dose"};
const char* PANEL_NAMES[]={"inversions","relay","cancellation","rings","multichromosome","mixed"};
const char* PANEL_FAMILIES[]={"F1_inversions","F2_relay","F3_cancellation","F4_rings","F5_scale","F6_mixed"};

''')
replace('struct PanelSpec','struct SegmentNode',Path('lineage.inc').read_text())
replace('// Track chain','static double clamp','')
replace('        call.path_dim.assign','        return call;\n    }',Path('panel.inc').read_text().rstrip()[:-len('return call;')])
src=src.replace('attempt < 100;', 'attempt < 1500;').replace('rng.randint(7, 10)','rng.randint(5, 7)').replace('rng.randint(4, 5)','rng.randint(3, 4)').replace('min(7, (160','min(5, (160')
src=src.replace('out << setprecision(12);','out << setprecision(17);').replace('    }\n}\n\nstruct PanelEval',r'''        out << g.q2 << ' ' << g.q3 << ' ' << g.phase_switch << ' ' << g.swap_prior << "\n";
        for(auto& pair:g.late) for(auto& w:pair)
            out<<w.total<<' '<<w.contrast<<' '<<w.st<<' '<<w.sc<<"\n";
    }
}

struct PanelEval''')
src=src.replace('call.path_dim[row_i] : 2','call.path_dim[row_i] : 4').replace("!endp || *endp != '\\0'",'endp!=tok.c_str()+tok.size()')
replace('        // Dosage MSE','    }\n\n    // Check for any trailing', '''        double err=0;
        for(int w=0;w<W;w++){
            Doses pred{};
            for(auto& term:call.terms[w]){
                auto& row=path_probs[term.pid];
                for(int k=0;k<(int)row.size();k++)
                    for(int t=0;t<6;t++) pred[t]+=row[k]*term.copies[k][t];
            }
            for(int t=0;t<6;t++){
                double delta=pred[t]-call.truth[w][t];
                err+=delta*delta;
            }
        }
        sum_call[4]+=err/(6*W);
''')
src=src.replace('generate_call(p,','generate_call(MODES[p],').replace('12 distinct','6 distinct').replace('F13_','F7_').replace('F14_','F8_').replace('12 panels','6 panels').replace('14 cases','8 cases').replace('inverted foldbacks','relay')
replace('        0x2545','    };','')
src=src.replace('Rng rng(PANEL_SEEDS[p]);','Rng rng(PANEL_SEEDS[p]^0x497bae27360aad38ULL);')
(root/'tasks'/a.name/'tests/verify_engine.cpp').write_text(src)
