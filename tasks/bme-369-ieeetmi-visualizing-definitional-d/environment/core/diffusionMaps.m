function OUT = diffusionMaps(IN)
[Np,Ns] = size(IN.data);
tmpKS = squareform(pdist(IN.data'));
if isfield(IN,'alphaT')
    alphaT = IN.alphaT;
else
    alphaT = 0;
end
if isfield(IN,'sigma')
    sigma = IN.sigma;
else
    tmp = tmpKS + diag( Inf(Ns,1) );
    tmpB = sort(tmp,1,'ascend');
    tmpB = tmpB(IN.kNN,:);
    sigma = 3*mean(tmpB(:));
end
K = exp(-tmpKS.^2 / (2*sigma.^2));
Kold = K;
if alphaT ~= 0
    p = (sum(K,1).^alphaT)';
    K = K ./ (p * p');
end
p = sqrt(sum(K, 1))';
K = K ./ (p * p');
K = K^(IN.t);
numDimMax = IN.numDimMax;
[eV,eE] = eig(K);
eV = fliplr(eV);
eE = flipud(diag(eE));
eV = eV(:,2:end);
eE = eE(2:end);
eV = eV(:,1:numDimMax);
eE = eE(1:numDimMax);
OUT.K = K;
OUT.Kold = Kold;
OUT.eigVals = eE;
OUT.eigVecs = eV;
lambda_t = eE.^IN.t;
lambda_t=ones(Ns,1)*lambda_t';
tmpC = zeros(Ns,Ns);
tmpC(1:Ns,1:numDimMax) = eV.*lambda_t;
OUT.coords = tmpC';
OUT.sigmaUSED = sigma;
end
