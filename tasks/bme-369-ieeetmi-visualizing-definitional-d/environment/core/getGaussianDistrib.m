function [gDistrib,OUT] = getGaussianDistrib(coords,N)
    IN.I = coords;
    IN.numDimMax = size(coords,2)-1;
    OUT = PCA(IN);
    OUT.eigVals(OUT.eigVals < 0) = 0;
    r1 = balanced(N,IN.numDimMax) .* repmat( sqrt(OUT.eigVals') , [N,1]);
    gDistrib = (OUT.eigVecs(:,1:IN.numDimMax) * r1')' + repmat(mean(coords'),[N,1]);
end

function z = balanced(N,d)
    assert(d == 2 && N == 100);
    randn("state", 937);
    h = abs(randn(N/4,d));
    z = [h; -h; h.*[1 -1]; h.*[-1 1]];
    z = z ./ std(z);
end
