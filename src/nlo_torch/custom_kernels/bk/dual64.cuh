#pragma once
// One analytic tangent, used only for d/d log(C2), never for grid-node Jacobians.
struct D1 {
    double v, g;
    __device__ D1(double value=0, double tangent=0):v(value),g(tangent){}
    __device__ D1 operator-() const {return {-v,-g};}
};
__device__ D1 operator+(D1 a,D1 b){return {a.v+b.v,a.g+b.g};}
__device__ D1 operator-(D1 a,D1 b){return {a.v-b.v,a.g-b.g};}
__device__ D1 operator*(D1 a,D1 b){return {a.v*b.v,a.g*b.v+a.v*b.g};}
__device__ D1 operator/(D1 a,D1 b){return {a.v/b.v,(a.g-(a.v/b.v)*b.g)/b.v};}
__device__ bool operator<(D1 a,D1 b){return a.v<b.v;}
__device__ bool operator<=(D1 a,D1 b){return a.v<=b.v;}
__device__ bool operator>(D1 a,D1 b){return a.v>b.v;}
__device__ bool operator>=(D1 a,D1 b){return a.v>=b.v;}
__device__ bool operator==(D1 a,D1 b){return a.v==b.v;}
__device__ D1 exp(D1 a){double x=exp(a.v);return {x,x*a.g};}
__device__ D1 log(D1 a){return {log(a.v),a.g/a.v};}
__device__ D1 log1p(D1 a){return {log1p(a.v),a.g/(1+a.v)};}
__device__ D1 sqrt(D1 a){double x=sqrt(a.v);return {x,a.g==0?0:a.g/(2*x)};}
__device__ D1 sin(D1 a){return {sin(a.v),cos(a.v)*a.g};}
__device__ D1 cos(D1 a){return {cos(a.v),-sin(a.v)*a.g};}
__device__ D1 fabs(D1 a){return {fabs(a.v),a.v>0?a.g:(a.v<0?-a.g:0)};}
__device__ D1 fmax(D1 a,D1 b){return a.v==b.v?D1(a.v,(a.g+b.g)/2):(a.v>b.v?a:b);}
__device__ D1 fmin(D1 a,D1 b){return a.v<=b.v?a:b;}
__device__ bool isfinite(D1 a){return isfinite(a.v);}
