function data = strainViews(IN,U)
    % H holds barycentric derivatives along each reference tangent.
    f = IN.faces;
    n = size(U,1);
    X = U + reshape(IN.xyz,[1,rows(IN.xyz),3]);
    assert(isequal(size(U),[n,rows(IN.xyz),3]) && isreal(U) && all(isfinite(U(:))));
    for j=1:3
        V = zeros(n,rows(f),3);
        for k=1:3
            V += X(:,f(:,k),:) .* IN.H(:,k,j)';
        end
        data{j} = (sum(V.^2,3)-1)/2;
    end
end
