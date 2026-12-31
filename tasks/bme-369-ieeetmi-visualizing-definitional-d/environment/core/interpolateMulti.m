function OUT = interpolateMulti(IN)
data.x = IN.xi;
data.y = IN.yi;
data.numS = size(data.x,1);
data.dim  = size(data.y,2);
testData.x = IN.x;
testData.numS = size(testData.x,1);
if isfield(IN,'kNN')
    kNN = IN.kNN;
else
    kNN = 10;
end
if isfield(IN,'singleScale')
    useSingleScale = 1;
    data.T = IN.singleScale^2;
else
    useSingleScale = 0;
    data.T = NaN;
end
if isfield(IN,'densityFactor')
    densityFactor = IN.densityFactor;
else
    densityFactor = 1;
end
if isfield(IN,'startScale')
    startScale = IN.startScale;
else
    startScale = 0;
end
if isfield(IN,'gammaList')
    data.gammaList = IN.gammaList;
else
    data.gammaList = 10.^0;
end
if isfield(IN,'usePINV')
    usePINV = IN.usePINV;
else
    usePINV = 1;
end
if isfield(IN,'useNYSTROM')
    useNYSTROM = IN.useNYSTROM;
else
    useNYSTROM = 0;
end
if isfield(IN,'exactPoints')
    exactPoints = IN.exactPoints;
else
    exactPoints = [];
end
Dg = squareform(pdist(data.x));
data.diam = max(Dg(:));
tmp = Dg + diag( Inf(data.numS,1) );
tmpB = sort(tmp,1,'ascend');
tmpB = tmpB(1:min(kNN,data.numS-1),:);
tmpB = mean(tmpB,1);
data.density = mean(tmpB(:));
if(useSingleScale == 0)
    it_max = 20;
    data.T = data.diam^2;
end
x = data.x;
x_star = testData.x;
f = data.y;
OUT.OUT = cell(length(data.gammaList),1);
for gI = 1:length(data.gammaList)
    gammaI = data.gammaList(gI);
    gamma = gammaI;
    F_s_old = zeros(data.numS,data.dim);
    F_star_s_old = zeros(testData.numS,data.dim);
    s = startScale;
    if(useSingleScale == 1)
        e_s = data.T / 2^s;
        Ge_s = exp( -Dg.^2 / e_s );
        pointsInexact = 1:size(Ge_s,1);
        pointsInexact(exactPoints) = [];
        output_03 = ridgeStep( Ge_s , f - F_s_old , x , x_star , e_s , gamma , pointsInexact , useNYSTROM , usePINV);
        F_star_s_old = output_03.f_star_s;
    else
        while ( ( s <= it_max ) && ( sqrt(data.T/2^s) > (densityFactor*data.density) ) )
            e_s = data.T / 2^s;
            Ge_s = exp( -Dg.^2 / e_s );
            pointsInexact = 1:size(Ge_s,1);
            pointsInexact(exactPoints) = [];
            output_03 = ridgeStep( Ge_s , f - F_s_old , x , x_star , e_s , gamma , pointsInexact , useNYSTROM , usePINV);
            F_s = F_s_old + output_03.f_s;
            F_star_s = F_star_s_old + output_03.f_star_s;
            s = s+1;
            F_s_old = F_s;
            F_star_s_old = F_star_s;
        end
        OUT.finalT{gI} = [sqrt(data.T/2^(s-1)),s-1];
    end
    OUT.density = data.density;
    OUT.OUT{gI} = F_star_s_old;
end
OUT.diam = data.diam;
