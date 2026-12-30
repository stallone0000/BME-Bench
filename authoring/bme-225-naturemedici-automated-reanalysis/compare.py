import ast
from pathlib import Path
a=Path(__file__).resolve().parent
repo=a/'upstream-repo/src/talos'
workspace=a.parents[1]/'tasks'/a.name/'environment'
def body(base,source,func):
    text=(base/(source+'.py')).read_text().replace('clinvar_talos','pathogenic_flag')
    fn=next(f for f in ast.walk(ast.parse(text)) if isinstance(f,ast.FunctionDef) and f.name==func)
    if ast.get_docstring(fn): fn.body.pop(0)
    return ast.dump(fn)
for src,dst,names in [
('run_small_filtering','run_small_filtering','is_confident_benign clinvar_category_flags passes_population_rare passes_ac_filter consequences_for_gene category_alphamissense category_high_impact'),
('vcf_streaming','run_small_filtering','first_value is_pathogenic'),
('utils','utils','find_comp_hets'),
('moi_tests','utils','comp_het_explains_disease_in_family')]:
    for name in names.split():
        assert body(repo,src,name)==body(workspace,dst,name)
        print(src,name,'matches',dst)
