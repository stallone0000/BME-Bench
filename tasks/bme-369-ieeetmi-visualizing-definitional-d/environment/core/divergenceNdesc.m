function descIncertitude = divergenceNdesc(IN,idx_highestDiff)
outjointSpace = IN.outjointSpace;
nbDesc = length(IN.data);
for k = 1:nbDesc
    C{k} = outjointSpace.coords{k};
    D{k} = IN.data{k};
end
gammaList = 1; newIN.gammaList = gammaList;
nDim = min(24,size(D{1},1)-1);
N = 100;
descIncertitude = NaN(size(D{1},1),size(IN.data{k},2));
for ki = idx_highestDiff
    newIN.yi = D{1}([1:ki-1,ki+1:end],:);
    newIN.xi = C{1}(1:nDim,[1:ki-1,ki+1:end])';
    cKi = [];
    for k = 1:nbDesc
        cKi = [cKi; C{k}(1:nDim,ki)'];
    end
    [newIN.x,~] = getGaussianDistrib(cKi',N);
    newIN.x = [newIN.x; C{1}(1:nDim,ki)'];
    OUT = interpolateMulti(newIN);

    descIncertitude(ki,:) = std( OUT.OUT{1}(1:end-1,:) , 0,1 );
end
end
