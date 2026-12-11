// Generated analytic log(C2) tangent.
template <bool active>
__device__ D1 dual_alpha(double log_r, const Physics& p) {
    if constexpr (active) {
        if (p.smooth_active) {
            const D1 log_q = 0.5*log(D1(p.scale_numerator,p.scale_numerator))-log_r;
            const D1 lambdas[3] = {p.lambda3,p.lambda4,p.lambda5};
            const D1 q2 = D1(p.scale_numerator,p.scale_numerator)*exp(-2*log_r);
            D1 branch[3];
            for (int i=0; i<3; ++i) {
                const D1 beta0 = (33-2*(3+i))/(12*M_PI);
                branch[i] = 1/(beta0*log(q2/(lambdas[i]*lambdas[i])+p.lambda0));
            }
            const D1 charm = 1/(1+exp(-(log_q-log(1.4))/0.25));
            const D1 bottom = 1/(1+exp(-(log_q-log(4.18))/0.25));
            const D1 light = (1-charm)*branch[0]+charm*branch[1];
            return (1-bottom)*light+bottom*branch[2];
        }
        D1 q2 = D1(p.scale_numerator,p.scale_numerator)*exp(-2*log_r);
        D1 nf = q2 < 1.3*1.3 ? 3 : (q2 < 4.5*4.5 ? 4 : 5);
        D1 lambda = nf == 3 ? 0.146159 : (nf == 4 ? 0.122944 : 0.0904389);
        D1 log_arg = q2/(lambda*lambda);
        D1 value = 4*M_PI/((11-2*nf/3)*log(log_arg));
        return log_arg < 1 || value > 1 ? 1.0 : value;
    } else {
        D1 right = 5*(log(D1(p.scale_numerator,p.scale_numerator)/p.lambda_squared)-2*log_r);
        D1 maximum = fmax(p.log_mu0,right);
        return 1.0/(p.b0*0.2*(maximum+log1p(exp(-fabs(p.log_mu0-right)))));
    }
}

