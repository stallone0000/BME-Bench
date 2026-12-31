function output_03 = ridgeStep( B_s , f , x_s , x_star , e_s , gamma , i_list , NYSTROM , usePINV )
[n,l] = size(B_s);
if( (n == l) && (l == length(i_list)) )
    EYE = eye(n,n);
else
    EYE = zeros(n,l);
    for j=1:length(i_list)
        EYE(i_list(j),j) = 1;
    end
end
Ktmp = ( B_s + 1/gamma * EYE );
if( usePINV == 1)
    if( n == l)
        B_s_cross = inv( Ktmp );
    else
        B_s_cross = pinv( Ktmp );
    end
    nD = size(f,2);
    c = (f' * B_s_cross)';
else
    nD = size(f,2);
    c = (f' / Ktmp)';
end
f_s = (c' * B_s)';
p = size(x_star,1);
tmp2 = sqrt(max(0,sum(x_star.^2,2) + sum(x_s.^2,2)' - 2*x_star*x_s'));
    if( NYSTROM == 0 )
        tmp2 = exp( -tmp2.^2 / e_s );
    else
        tmp2 = exp( -tmp2.^2 / (2*e_s.^2) );
    end
f_star_s = (c' * tmp2')';
output_03.f_s = f_s;
output_03.f_star_s = f_star_s;
end
