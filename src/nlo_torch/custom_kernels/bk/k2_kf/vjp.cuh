#include "../vjp_reduce64.cuh"
namespace {
// Read-only diagnostic: exposes the exact original CUDA cut decisions and the
// uncut weighted terms. It is never called by the training forward or backward.
template <bool parent_coupling,bool active>
__global__ void cut_diagnostic_kernel(
    const double* parents,const double* prepared,const double* grid,
    const double* a,const double* b,const double* c,const double* d,
    bool* mask,double* uncut,int samples,int placements,int size,Physics p
){
    int sample=blockIdx.x*blockDim.x+threadIdx.x,row=blockIdx.y;
    if(sample>=samples)return;
    double lr=log(parents[row]);
    for(int place=0;place<placements;++place){
        const double* v=prepared+(int64_t(place)*samples+sample)*fields;
        double s[5];for(int i=0;i<5;++i)s[i]=log_spline(lr+v[i],grid,a,b,c,d,size);
        double dipole=exp(s[0])*exp_difference(s[1],s[4]+s[3]);
        double swap=exp(s[2])*exp_difference(s[3],s[4]+s[1]);
        int64_t index=((int64_t(row)*placements+place)*samples+sample)*2;
        mask[index]=fabs(v[10])/exp(4*lr)>1e10 && fabs(dipole)<1e-10;
        mask[index+1]=fabs(v[11])/exp(4*lr)>1e10 && fabs(swap)<1e-10;
        double coupling=alpha<active>(parent_coupling?lr:lr+v[5],p);
        double scale=(coupling*p.nc)*(coupling*p.nc)/(8*pow(M_PI,4.0))/(samples*double(placements));
        uncut[index]=v[6]*dipole*scale;
        uncut[index+1]=v[7]*swap*scale;
    }
}

std::vector<torch::Tensor> cut_diagnostics(
    torch::Tensor parents,torch::Tensor prepared,torch::Tensor grid,
    torch::Tensor a,torch::Tensor b,torch::Tensor c,torch::Tensor d,
    bool parent_coupling,bool return_weights,double nf,double nc,bool symmetrize,
    double b0,double lambda_squared,double scale_numerator,double log_mu0,
    bool smooth_active,double lambda0,double lambda3,double lambda4,double lambda5
){
    auto shape=std::vector<int64_t>{parents.numel(),prepared.size(0),prepared.size(1),2};
    auto mask=torch::empty(shape,parents.options().dtype(torch::kBool));
    auto uncut=torch::empty(shape,parents.options());
    Physics p{nc,nf,b0,lambda_squared,scale_numerator,log_mu0,symmetrize,smooth_active,lambda0,lambda3,lambda4,lambda5};
    auto launch=[&](auto par,auto act){
        cut_diagnostic_kernel<decltype(par)::value,decltype(act)::value><<<dim3((prepared.size(1)+127)/128,parents.numel()),128,0,at::cuda::getCurrentCUDAStream()>>>(parents.data_ptr<double>(),prepared.data_ptr<double>(),grid.data_ptr<double>(),a.data_ptr<double>(),b.data_ptr<double>(),c.data_ptr<double>(),d.data_ptr<double>(),mask.data_ptr<bool>(),uncut.data_ptr<double>(),prepared.size(1),prepared.size(0),grid.numel(),p);
    };
    if(parent_coupling){if(smooth_active || nf>3)launch(std::true_type{},std::true_type{});else launch(std::true_type{},std::false_type{});}
    else {if(smooth_active || nf>3)launch(std::false_type{},std::true_type{});else launch(std::false_type{},std::false_type{});}
    C10_CUDA_KERNEL_LAUNCH_CHECK();return {mask,uncut};
}

__device__ void s_coefficient_vjp(double x,double seed,const double* grid,int size,double* grad){
    if(x<grid[0] || x>grid[size-1] || seed==0)return;
    int lo=0,hi=size;
    while(lo<hi){int m=(lo+hi)/2;if(x>=grid[m])lo=m+1;else hi=m;}
    int i=min(max(lo-1,0),size-2),n=size-1;
    double dx=x-grid[i],g=seed;
    for(int power=0;power<4;++power){coefficient_add64(grad,power*n+i,g);g*=dx;}
}

template <bool parent_coupling,bool active>
__global__ void shared_vjp_kernel(
    const double* parents,const double* prepared,const double* grid,
    const double* a,const double* b,const double* c,const double* d,
    const double* upstream2,const double* upstreamf,double* gradient,double* logc,
    int samples,int placements,int size,Physics p,bool coupling_grad
){
    extern __shared__ double shared[];
    int n=size-1,lane=threadIdx.x,row=blockIdx.y;
    for(int i=lane;i<4*n;i+=blockDim.x)shared[i]=0;
    __syncthreads();
    double lr=log(parents[row]),r4=exp(4*lr),gc=0;
    double u2=upstream2[row]/(samples*double(placements));
    double uf=upstreamf[row]/(samples*double(placements));
    for(int sample=blockIdx.x*4096+lane;sample<min(samples,(int(blockIdx.x)+1)*4096);sample+=blockDim.x){
        // Match the per-sample nonfinite branches *after* placement summation.
        double total2=0,totalf=0;
        for(int placement=0;placement<placements;++placement){
            const double* v=prepared+(int64_t(placement)*samples+sample)*fields;
            double s[5];for(int i=0;i<5;++i)s[i]=log_spline(lr+v[i],grid,a,b,c,d,size);
            double dipole=exp(s[0])*exp_difference(s[1],s[4]+s[3]);
            double swap=exp(s[2])*exp_difference(s[3],s[4]+s[1]);
            bool cut=fabs(v[10])/r4>1e10 && fabs(dipole)<1e-10;
            bool cuts=fabs(v[11])/r4>1e10 && fabs(swap)<1e-10;
            double coupling=alpha<active>(parent_coupling?lr:lr+v[5],p);
            double scale=(coupling*p.nc)*(coupling*p.nc)/(8*pow(M_PI,4.0));
            double k2=cut?0:v[6]*dipole,k2s=cuts?0:v[7]*swap;
            double kf=-v[8]*exp(s[1])*exp_difference(s[2],s[0]);
            double kfs=-v[9]*exp(s[3])*exp_difference(s[0],s[2]);
            total2+=(p.symmetrize?0.5*(k2+k2s):k2)*scale/placements;
            totalf+=(p.symmetrize?0.5*(kf+kfs):kf)*scale/placements;
        }
        double seed2=isfinite(total2)?u2:0,seedf=isfinite(totalf)?uf:0;
        for(int placement=0;placement<placements;++placement){
            const double* v=prepared+(int64_t(placement)*samples+sample)*fields;
            double s[5],e[5],g[5]={0,0,0,0,0};
            for(int i=0;i<5;++i){s[i]=log_spline(lr+v[i],grid,a,b,c,d,size);e[i]=exp(s[i]);}
            double diff=exp_difference(s[1],s[4]+s[3]),diffs=exp_difference(s[3],s[4]+s[1]);
            double dipole=e[0]*diff,swap=e[2]*diffs;
            bool cut=fabs(v[10])/r4>1e10 && fabs(dipole)<1e-10;
            bool cuts=fabs(v[11])/r4>1e10 && fabs(swap)<1e-10;
            double lc=parent_coupling?lr:lr+v[5];
            double coupling=alpha<active>(lc,p);
            double scale=(coupling*p.nc)*(coupling*p.nc)/(8*pow(M_PI,4.0));
            double sym=p.symmetrize?0.5:1;
            double w2=seed2*scale*sym,wf=seedf*scale*sym;
            if(!cut){
                double w=w2*v[6],positive=w*e[0]*e[1],negative=w*e[0]*exp(s[4]+s[3]);
                g[0]+=w*dipole;g[1]+=positive;g[4]-=negative;g[3]-=negative;
            }
            if(p.symmetrize && !cuts){
                double w=w2*v[7],positive=w*e[2]*e[3],negative=w*e[2]*exp(s[4]+s[1]);
                g[2]+=w*swap;g[3]+=positive;g[4]-=negative;g[1]-=negative;
            }
            double kf=-v[8]*e[1]*exp_difference(s[2],s[0]);
            g[1]+=wf*kf;g[2]-=wf*v[8]*e[1]*e[2];g[0]+=wf*v[8]*e[1]*e[0];
            double kfs=-v[9]*e[3]*exp_difference(s[0],s[2]);
            if(p.symmetrize){g[3]+=wf*kfs;g[0]-=wf*v[9]*e[3]*e[0];g[2]+=wf*v[9]*e[3]*e[2];}
            for(int i=0;i<5;++i)s_coefficient_vjp(lr+v[i],g[i],grid,size,shared);
            if(coupling_grad){
                D1 ac=dual_alpha<active>(lc,p);
                double ds=2*scale*ac.g/coupling;
                double k2=cut?0:v[6]*dipole,k2s=cuts?0:v[7]*swap;
                gc+=ds*sym*(seed2*(k2+(p.symmetrize?k2s:0))+seedf*(kf+(p.symmetrize?kfs:0)));
            }
        }
    }
    __syncthreads();
    for(int i=lane;i<4*n;i+=blockDim.x)if(shared[i]!=0)atomicAdd(gradient+i,shared[i]);
    shared[4*n+lane]=gc;__syncthreads();
    for(int stride=blockDim.x/2;stride>0;stride/=2){if(lane<stride)shared[4*n+lane]+=shared[4*n+lane+stride];__syncthreads();}
    if(lane==0 && coupling_grad)atomicAdd(logc,shared[4*n]);
}

std::vector<torch::Tensor> shared_vjp(
    torch::Tensor parents,torch::Tensor prepared,torch::Tensor grid,
    torch::Tensor a,torch::Tensor b,torch::Tensor c,torch::Tensor d,
    bool parent_coupling,bool return_weights,double nf,double nc,bool symmetrize,
    double b0,double lambda_squared,double scale_numerator,double log_mu0,
    bool smooth_active,double lambda0,double lambda3,double lambda4,double lambda5,
    torch::Tensor upstream2,torch::Tensor upstreamf,bool coupling_grad
){
    check(upstream2);check(upstreamf);
    TORCH_CHECK(upstream2.sizes()==parents.sizes() && upstreamf.sizes()==parents.sizes(),"invalid shared BK upstream");
    auto grad=torch::zeros({4,a.numel()},a.options()),gc=torch::zeros({},a.options());
    Physics p{nc,nf,b0,lambda_squared,scale_numerator,log_mu0,symmetrize,smooth_active,lambda0,lambda3,lambda4,lambda5};
    int smem=(4*a.numel()+threads)*sizeof(double);
    TORCH_CHECK(smem<=49152,"shared VJP radial grid exceeds shared-memory capacity");
    auto launch=[&](auto parent,auto active){
        shared_vjp_kernel<decltype(parent)::value,decltype(active)::value><<<dim3((prepared.size(1)+4095)/4096,parents.numel()),threads,smem,at::cuda::getCurrentCUDAStream()>>>(
            parents.data_ptr<double>(),prepared.data_ptr<double>(),grid.data_ptr<double>(),a.data_ptr<double>(),b.data_ptr<double>(),c.data_ptr<double>(),d.data_ptr<double>(),upstream2.data_ptr<double>(),upstreamf.data_ptr<double>(),grad.data_ptr<double>(),gc.data_ptr<double>(),prepared.size(1),prepared.size(0),grid.numel(),p,coupling_grad);
    };
    if(parent_coupling){if(smooth_active || nf>3)launch(std::true_type{},std::true_type{});else launch(std::true_type{},std::false_type{});}
    else {if(smooth_active || nf>3)launch(std::false_type{},std::true_type{});else launch(std::false_type{},std::false_type{});}
    C10_CUDA_KERNEL_LAUNCH_CHECK();return {grad[0],grad[1],grad[2],grad[3],gc};
}
}
