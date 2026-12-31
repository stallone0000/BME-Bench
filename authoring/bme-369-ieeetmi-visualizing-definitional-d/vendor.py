from pathlib import Path
a=Path(__file__).parent
s=a/'upstream-repo/src'
e=a.parents[1]/'tasks'/a.name/'environment'
for name in ['getGaussianDistrib','LearningTools/PCA','LearningTools/MML','LearningTools/diffusionMaps','LearningTools/Regression/interpolateMulti','LearningTools/Regression/MINEXACT_Bermanis_ACHA_2013_ALGO_03','divergenceNdesc']:
    text=(s/(name+'.m')).read_text()
    text='\n'.join(line.split('%')[0].rstrip() for line in text.splitlines() if line.split('%')[0].strip() and not line.strip().startswith(('disp(','fprintf(','clear ')))+'\n'
    stem=name.split('/')[-1]
    for old,new in [('MINEXACT_Bermanis_ACHA_2013_ALGO_03_clean','ridgeStep'),('MINEXACT_Bermanis_ACHA_2013_ALGO_03','ridgeStep'),('computePCA','PCA'),('MML','jointSpace')]:
        stem=stem.replace(old,new)
        text=text.replace(old,new)
    if stem=='getGaussianDistrib':
        text=text.replace("randn(N,IN.numDimMax)", "balanced(N,IN.numDimMax)")
        text+="""
function z = balanced(N,d)
    assert(d == 2 && N == 100);
    randn("state", 937);
    h = abs(randn(N/4,d));
    z = [h; -h; h.*[1 -1]; h.*[-1 1]];
    z = z ./ std(z);
end
"""
    if stem=='divergenceNdesc':
        text=text.replace('uncertaintyNdesc(IN,idx_highestDiff,matName)','divergenceNdesc(IN,idx_highestDiff)').replace('nDim = 90;', 'nDim = min(24,size(D{1},1)-1);')
        text=text.replace('    avgKi = mean(OUT.OUT{1}(1:end-1,:));','')

    if stem=='jointSpace':
        text=text.replace('Nfeat = length(IN.data);',"if isfield(IN,'echo')\n    OUT.motion = recover(IN.echo);\nelse\n    OUT.motion = IN.motion;\nend\nIN.data = strainViews(IN, OUT.motion);\nOUT.data = IN.data;\nNfeat = length(IN.data);")+'\n% EDIT BELOW\nfunction U = recover(path)\n    % Replace this single-view motion estimate.\n    a = load(path);\n    y = a.y(:,1,:);\n    y(isnan(y)) = 0;\n    U = reshape(y,rows(y),[],1).*reshape(a.beam(1,:,:),1,[],3);\nend\n'
    if stem=='ridgeStep':
        text=text.replace('tmp2 = pdist2(x_star,x_s);',"tmp2 = sqrt(max(0,sum(x_star.^2,2) + sum(x_s.^2,2)' - 2*x_star*x_s'));")
    assert (e/'core'/(stem+'.m')).read_text()==text, stem
    print(name, '->',stem, 'verified')
