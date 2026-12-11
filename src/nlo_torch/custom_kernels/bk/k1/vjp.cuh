#include "../vjp_reduce64.cuh"
namespace {
__device__ void n_coefficient_vjp(double r, double seed, const K1Parameters64& p, double* grad) {
    if(r<p.r_grid[0] || r>p.r_grid[p.grid_points-1] || seed==0) return;
    double x=log(r);
    int lo=0, hi=p.grid_points;
    while(lo<hi){int m=(lo+hi)/2;if(x>=p.log_grid[m])lo=m+1;else hi=m;}
    int i=max(0,min(p.grid_points-2,lo-1)), n=p.grid_points-1;
    double dx=x-p.log_grid[i];
    double value=exp(p.a[i]+dx*(p.b[i]+dx*(p.c[i]+dx*p.d[i])));
    if(!isfinite(value) || value>1) return; // Exactly the production interpolation/clamp branch.
    double g=seed*value;
    for(int power=0;power<4;++power){coefficient_add64(grad,power*n+i,g);g*=dx;}
}

template <bool parent_lo,bool parent_resummation>
__global__ void k1_vjp_kernel(
    const double* parents,const double* upstream,K1Parameters64 p,
    const double* rn,const double* rw,const double* an,const double* aw,
    int nr,int na,double* gradient,double* logc,bool coupling_grad
) {
    extern __shared__ double shared[];
    int n=p.grid_points-1,lane=threadIdx.x;
    for(int i=lane;i<4*n;i+=blockDim.x)shared[i]=0;
    __syncthreads();
    double r=parents[blockIdx.x],gc=0,seed=upstream[blockIdx.x],parent_seed=0;
    double np=fmin(n_spline64(r,p),1.0);
    int count=n*nr*na;
    for(int sample=lane;sample<count;sample+=blockDim.x){
        int interval=sample/(nr*na),radial=sample/na%nr,angular=sample%na;
        double half=(p.log_grid[interval+1]-p.log_grid[interval])/2;
        double centre=(p.log_grid[interval+1]+p.log_grid[interval])/2;
        double z=exp(centre+half*rn[radial]),v=(an[angular]+1)/2,theta=M_PI*v*v;
        double weight=half*rw[radial]*aw[angular]*M_PI*v*(2*z*z)*seed;
        double sh=sin(theta/2),x2=(r-z)*(r-z)+4*r*z*sh*sh;
        if(x2<1e-40 || z<1e-20 || r<1e-20)continue;
        double x=sqrt(fmax(x2,0.0));
        double nx=fmin(n_spline64(x,p),1.0),ny=fmin(n_spline64(z,p),1.0);
        D1 kernel=coupling_grad ? dual_prefactor<parent_lo,parent_resummation>(r,z,theta,p) :
            D1(k1_prefactor64<parent_lo,parent_resummation>(r,z,theta,p));
        double scale=kernel.v*weight;
        n_coefficient_vjp(x,scale*(1-ny),p,shared);
        n_coefficient_vjp(z,scale*(1-nx),p,shared);
        parent_seed-=scale;
        gc+=kernel.g*(nx+ny-np-nx*ny)*weight;
    }
    n_coefficient_vjp(r,parent_seed,p,shared);
    __syncthreads();
    for(int i=lane;i<4*n;i+=blockDim.x)if(shared[i]!=0)atomicAdd(gradient+i,shared[i]);
    shared[4*n+lane]=gc;__syncthreads();
    for(int s=blockDim.x/2;s>0;s/=2){if(lane<s)shared[4*n+lane]+=shared[4*n+lane+s];__syncthreads();}
    if(lane==0 && coupling_grad)atomicAdd(logc,shared[4*n]);
}

std::vector<torch::Tensor> native_k1_vjp(
    torch::Tensor parents,torch::Tensor grid,torch::Tensor log_grid,
    torch::Tensor a,torch::Tensor b,torch::Tensor c,torch::Tensor d,
    torch::Tensor rn,torch::Tensor rw,torch::Tensor an,torch::Tensor aw,
    double nc,int64_t nf,double minr,double ksub,double b0,double lambda2,
    double scale,double logmu,bool active_nf,double lambda0,double lambda3,double lambda4,double lambda5,
    bool parent_lo,bool parent_resummation,torch::Tensor upstream,bool coupling_grad
) {
    TORCH_CHECK(upstream.sizes()==parents.sizes() && upstream.scalar_type()==torch::kFloat64 && upstream.is_cuda() && upstream.is_contiguous(),"invalid K1 upstream");
    K1Parameters64 p{grid.data_ptr<double>(),log_grid.data_ptr<double>(),a.data_ptr<double>(),b.data_ptr<double>(),c.data_ptr<double>(),d.data_ptr<double>(),static_cast<int>(grid.numel()),nc,static_cast<double>(nf),minr,ksub,b0,lambda2,scale,logmu,active_nf,lambda0,lambda3,lambda4,lambda5};
    auto grad=torch::zeros({4,a.numel()},a.options()),gc=torch::zeros({},a.options());
    int smem=(4*a.numel()+256)*sizeof(double);
    TORCH_CHECK(smem<=49152,"K1 VJP supports at most 1473 radial nodes with this shared-memory configuration");
    auto launch=[&](auto lo,auto re){
        k1_vjp_kernel<decltype(lo)::value,decltype(re)::value><<<parents.numel(),256,smem,at::cuda::getCurrentCUDAStream()>>>(
            parents.data_ptr<double>(),upstream.data_ptr<double>(),p,rn.data_ptr<double>(),rw.data_ptr<double>(),an.data_ptr<double>(),aw.data_ptr<double>(),rn.numel(),an.numel(),grad.data_ptr<double>(),gc.data_ptr<double>(),coupling_grad);
    };
    if(parent_lo){if(parent_resummation)launch(std::true_type{},std::true_type{});else launch(std::true_type{},std::false_type{});}
    else {if(parent_resummation)launch(std::false_type{},std::true_type{});else launch(std::false_type{},std::false_type{});}
    C10_CUDA_KERNEL_LAUNCH_CHECK();return {grad[0],grad[1],grad[2],grad[3],gc};
}
}
