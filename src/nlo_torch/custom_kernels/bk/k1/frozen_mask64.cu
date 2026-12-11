// Generated diagnostic only.
// Reuse the readable CUDA K1 expression and its double-precision quadrature nodes.
#include <type_traits>
#define NLO_K1_EMBEDDED
#include "kernel.cu"

namespace {
template <bool parent_lo, bool parent_resummation>
__global__ void native_k1_kernel(
    const double* parents,double* output,int rows,K1Parameters64 p,
    const double* radial_nodes,const double* radial_weights,
    const double* angular_nodes,const double* angular_weights,int radial_order,int angular_order
) {
    __shared__ double sums[256];
    int row=blockIdx.x, lane=threadIdx.x;
    double total=0;
    int count=(p.grid_points-1)*radial_order*angular_order;
    double r=parents[row];
    for(int sample=lane;sample<count;sample+=blockDim.x) {
        int interval=sample/(radial_order*angular_order);
        int radial=sample/angular_order%radial_order,angular=sample%angular_order;
        double half=(p.log_grid[interval+1]-p.log_grid[interval])/2;
        double centre=(p.log_grid[interval+1]+p.log_grid[interval])/2;
        double z=exp(centre+half*radial_nodes[radial]);
        double v=(angular_nodes[angular]+1)/2;
        double weight=half*radial_weights[radial]*angular_weights[angular]*M_PI*v;
        total+=k1_integrand64<parent_lo,parent_resummation>(r,z,M_PI*v*v,p)*(2*z*z)*weight;
    }
    sums[lane]=total;__syncthreads();
    for(int stride=128;stride>0;stride/=2) {
        if(lane<stride)sums[lane]+=sums[lane+stride];
        __syncthreads();
    }
    if(lane==0)output[row]=sums[0];
}

torch::Tensor native_k1(
    torch::Tensor parents,torch::Tensor grid,torch::Tensor log_grid,
    torch::Tensor a,torch::Tensor b,torch::Tensor c,torch::Tensor d,
    torch::Tensor radial_nodes,torch::Tensor radial_weights,
    torch::Tensor angular_nodes,torch::Tensor angular_weights,
    double nc,int64_t nf,double minr,double ksub,double b0,double lambda2,
    double scale,double logmu,bool active_nf,double lambda0,double lambda3,double lambda4,double lambda5,
    bool parent_lo,bool parent_resummation
) {
    for(const auto& t:{parents,grid,log_grid,a,b,c,d,radial_nodes,radial_weights,angular_nodes,angular_weights}) {
        TORCH_CHECK(t.is_cuda() && t.scalar_type()==torch::kFloat64 && t.is_contiguous(),"native K1 requires contiguous CUDA float64 tensors");
        TORCH_CHECK(t.device()==parents.device(),"native K1 tensors must use one device");
    }
    TORCH_CHECK(parents.dim()==1 && parents.numel()>0,"parents must be a nonempty vector");
    TORCH_CHECK(grid.dim()==1 && grid.numel()>=3 && log_grid.sizes()==grid.sizes(),"invalid K1 grid");
    TORCH_CHECK(a.numel()==grid.numel()-1 && b.sizes()==a.sizes() && c.sizes()==a.sizes() && d.sizes()==a.sizes(),"invalid K1 spline");
    K1Parameters64 p{grid.data_ptr<double>(),log_grid.data_ptr<double>(),a.data_ptr<double>(),b.data_ptr<double>(),c.data_ptr<double>(),d.data_ptr<double>(),static_cast<int>(grid.numel()),nc,static_cast<double>(nf),minr,ksub,b0,lambda2,scale,logmu,active_nf,lambda0,lambda3,lambda4,lambda5};
    auto out=torch::empty_like(parents);
    // Choose a compiled specialization once per launch, not for every geometry.
    auto launch = [&](auto lo, auto resum) {
        native_k1_kernel<decltype(lo)::value,decltype(resum)::value>
            <<<parents.numel(),256,0,at::cuda::getCurrentCUDAStream()>>>(
                parents.data_ptr<double>(),out.data_ptr<double>(),parents.numel(),p,
                radial_nodes.data_ptr<double>(),radial_weights.data_ptr<double>(),
                angular_nodes.data_ptr<double>(),angular_weights.data_ptr<double>(),
                radial_nodes.numel(),angular_nodes.numel());
    };
    if (parent_lo) {
        if (parent_resummation) launch(std::true_type{},std::true_type{});
        else launch(std::true_type{},std::false_type{});
    } else {
        if (parent_resummation) launch(std::false_type{},std::true_type{});
        else launch(std::false_type{},std::false_type{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();return out;
}
}


template <bool parent_lo = false, bool parent_resummation = false>
__device__ double frozen_integrand64(
    double r,
    double z,
    double theta,
    const K1Parameters64& parameters, const K1Parameters64& baseline
) {
    const double sin_half = sin(theta / 2.0);
    const double x_squared =
        (r - z) * (r - z) + 4.0 * r * z * sin_half * sin_half;
    const bool invalid = x_squared < 1e-40 || z < 1e-20 || r < 1e-20;
    const double x_distance = sqrt(fmax(x_squared, 0.0));
    const double safe_x = invalid ? 1.0 : x_distance;
    const double safe_y = invalid ? 1.0 : z;
    const double n_x = (n_spline64(safe_x, baseline)>1.0 ? 1.0 : n_spline64(safe_x, parameters));
    const double n_y = (n_spline64(safe_y, baseline)>1.0 ? 1.0 : n_spline64(safe_y, parameters));
    const double n_r = (n_spline64(r, baseline)>1.0 ? 1.0 : n_spline64(r, parameters));
    const double dipole = n_x + n_y - n_r - n_x * n_y;

    const double alpha_r = smooth_alpha_s64(r, parameters);
    double alpha_x = 0.0, alpha_y = 0.0;
    if constexpr (!parent_lo || !parent_resummation) {
        alpha_x = smooth_alpha_s64(safe_x, parameters);
        alpha_y = smooth_alpha_s64(safe_y, parameters);
    }
    double resummation_alpha;
    if constexpr (parent_resummation) {
        resummation_alpha = alpha_r;
    } else {
        const double alpha_xy_smallest = safe_x <= safe_y ? alpha_x : alpha_y;
        resummation_alpha = fmin(safe_x, safe_y) <= r ? alpha_xy_smallest : alpha_r;
    }
    const double first = r * r / (safe_x * safe_x * safe_y * safe_y);
    double lo_kernel;
    if constexpr (parent_lo) {
        const double ratio_xy = r / (safe_x * safe_y);
        lo_kernel = parameters.nc * alpha_r / (2.0 * M_PI * M_PI) * ratio_xy * ratio_xy;
    } else {
        const double second = (alpha_y / alpha_x - 1.0) / (safe_y * safe_y);
        const double third = (alpha_x / alpha_y - 1.0) / (safe_x * safe_x);
        lo_kernel = parameters.nc / (2.0 * M_PI * M_PI) * alpha_r *
            (first + second + third);
    }
    lo_kernel = isfinite(lo_kernel) && !invalid ? lo_kernel : 0.0;

    const double double_log_argument =
        4.0 * log(safe_x / r) * log(safe_y / r);
    const double as_x = sqrt(
        resummation_alpha * parameters.nc / M_PI * fabs(double_log_argument)
    );
    const double bessel = double_log_argument >= 0.0
        ? pytorch_bessel_j1(2.0 * as_x)
        : pytorch_bessel_i1(2.0 * as_x);
    double doublelog = as_x == 0.0 ? 1.0 : bessel / as_x;
    doublelog = r > 1.01 * parameters.minimum_r ? doublelog : 1.0;
    const bool valid_resummation = isfinite(doublelog);

    const double min_xy = fmin(safe_x, safe_y);
    const double alphabar = resummation_alpha * parameters.nc / M_PI;
    const double ratio = r / min_xy;
    const double singlelog_exponent =
        -alphabar * (11.0 / 12.0) * fabs(log(parameters.ksub * ratio * ratio));
    const double singlelog = exp(singlelog_exponent);
    const double expansion_log = log(sqrt(parameters.ksub) * r / min_xy);
    const double singlelog_expansion =
        -alphabar * (11.0 / 12.0) * fabs(2.0 * expansion_log);
    const double ratio_xy = r / (safe_x * safe_y);
    const double lo_kernel_single_as =
        alpha_r * parameters.nc / (2.0 * M_PI * M_PI) * ratio_xy * ratio_xy;
    const double subtract = lo_kernel_single_as * singlelog_expansion;
    const double finite_constant =
        67.0 / 9.0 - M_PI * M_PI / 3.0 - 10.0 / 9.0 * parameters.nf / parameters.nc;
    const double k1fin =
        lo_kernel_single_as * alpha_r * parameters.nc / (4.0 * M_PI) * finite_constant;
    const double result = (doublelog * singlelog * lo_kernel - subtract + k1fin) * dipole;
    return invalid || !valid_resummation ? 0.0 : result;
}

namespace {
template <bool parent_lo, bool parent_resummation>
__global__ void frozen_k1_kernel(
    const double* parents,double* output,int rows,K1Parameters64 p,K1Parameters64 baseline,
    const double* radial_nodes,const double* radial_weights,
    const double* angular_nodes,const double* angular_weights,int radial_order,int angular_order
) {
    __shared__ double sums[256];
    int row=blockIdx.x, lane=threadIdx.x;
    double total=0;
    int count=(p.grid_points-1)*radial_order*angular_order;
    double r=parents[row];
    for(int sample=lane;sample<count;sample+=blockDim.x) {
        int interval=sample/(radial_order*angular_order);
        int radial=sample/angular_order%radial_order,angular=sample%angular_order;
        double half=(p.log_grid[interval+1]-p.log_grid[interval])/2;
        double centre=(p.log_grid[interval+1]+p.log_grid[interval])/2;
        double z=exp(centre+half*radial_nodes[radial]);
        double v=(angular_nodes[angular]+1)/2;
        double weight=half*radial_weights[radial]*angular_weights[angular]*M_PI*v;
        total+=frozen_integrand64<parent_lo,parent_resummation>(r,z,M_PI*v*v,p,baseline)*(2*z*z)*weight;
    }
    sums[lane]=total;__syncthreads();
    for(int stride=128;stride>0;stride/=2) {
        if(lane<stride)sums[lane]+=sums[lane+stride];
        __syncthreads();
    }
    if(lane==0)output[row]=sums[0];
}

torch::Tensor frozen_k1(
    torch::Tensor parents,torch::Tensor grid,torch::Tensor log_grid,
    torch::Tensor a,torch::Tensor b,torch::Tensor c,torch::Tensor d,
    torch::Tensor radial_nodes,torch::Tensor radial_weights,
    torch::Tensor angular_nodes,torch::Tensor angular_weights,
    double nc,int64_t nf,double minr,double ksub,double b0,double lambda2,
    double scale,double logmu,bool active_nf,double lambda0,double lambda3,double lambda4,double lambda5,
    bool parent_lo,bool parent_resummation, torch::Tensor ba,torch::Tensor bb,torch::Tensor bc,torch::Tensor bd
) {
    for(const auto& t:{parents,grid,log_grid,a,b,c,d,radial_nodes,radial_weights,angular_nodes,angular_weights}) {
        TORCH_CHECK(t.is_cuda() && t.scalar_type()==torch::kFloat64 && t.is_contiguous(),"native K1 requires contiguous CUDA float64 tensors");
        TORCH_CHECK(t.device()==parents.device(),"native K1 tensors must use one device");
    }
    TORCH_CHECK(parents.dim()==1 && parents.numel()>0,"parents must be a nonempty vector");
    TORCH_CHECK(grid.dim()==1 && grid.numel()>=3 && log_grid.sizes()==grid.sizes(),"invalid K1 grid");
    TORCH_CHECK(a.numel()==grid.numel()-1 && b.sizes()==a.sizes() && c.sizes()==a.sizes() && d.sizes()==a.sizes(),"invalid K1 spline");
    K1Parameters64 p{grid.data_ptr<double>(),log_grid.data_ptr<double>(),a.data_ptr<double>(),b.data_ptr<double>(),c.data_ptr<double>(),d.data_ptr<double>(),static_cast<int>(grid.numel()),nc,static_cast<double>(nf),minr,ksub,b0,lambda2,scale,logmu,active_nf,lambda0,lambda3,lambda4,lambda5};
    K1Parameters64 baseline=p;baseline.a=ba.data_ptr<double>();baseline.b=bb.data_ptr<double>();baseline.c=bc.data_ptr<double>();baseline.d=bd.data_ptr<double>();
    auto out=torch::empty_like(parents);
    // Choose a compiled specialization once per launch, not for every geometry.
    auto launch = [&](auto lo, auto resum) {
        frozen_k1_kernel<decltype(lo)::value,decltype(resum)::value>
            <<<parents.numel(),256,0,at::cuda::getCurrentCUDAStream()>>>(
                parents.data_ptr<double>(),out.data_ptr<double>(),parents.numel(),p,baseline,
                radial_nodes.data_ptr<double>(),radial_weights.data_ptr<double>(),
                angular_nodes.data_ptr<double>(),angular_weights.data_ptr<double>(),
                radial_nodes.numel(),angular_nodes.numel());
    };
    if (parent_lo) {
        if (parent_resummation) launch(std::true_type{},std::true_type{});
        else launch(std::true_type{},std::false_type{});
    } else {
        if (parent_resummation) launch(std::false_type{},std::true_type{});
        else launch(std::false_type{},std::false_type{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();return out;
}
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("integrals",&frozen_k1);}
