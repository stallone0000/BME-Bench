function [U,S,D] = process(path, motion)
    warning("off","Octave:shadowed-function");
    pkg load statistics;
    IN = load(path,'xyz','faces','H');
    if nargin < 2
        IN.echo = path;
    else
        IN.motion = motion;
    end
    IN.mu = 1;
    IN.HAM = 0;
    IN.alphaT = 1;
    IN.kNN = 5;
    IN.t = 1;
    IN.numDimMax = 5;
    IN.outjointSpace = jointSpace(IN);
    U = IN.outjointSpace.motion;
    IN.data = IN.outjointSpace.data;
    S = cat(3,IN.data{:});
    D = divergenceNdesc(IN,1:rows(U));
end
