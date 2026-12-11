"""Generate diagnostic-only clones; production CUDA sources remain unchanged."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]/'src/nlo_torch/custom_kernels/bk'
def generate():
    shared=(ROOT/'k2_kf/shared.cu').read_text()
    prefix=shared[:shared.index('PYBIND11_MODULE')]
    kernel=shared[shared.index('template <bool parent_coupling, bool active>\n__global__ void estimate_kernel'):shared.index('__global__ void totals_kernel')]
    kernel=kernel.replace('estimate_kernel','frozen_estimate_kernel').replace('int blocks, Physics p','int blocks, Physics p, const bool* masks')
    kernel=kernel.replace('bool cut=fabs(v[10])/r4>1e10 && fabs(dipole)<1e-10;', 'int64_t mi=((int64_t(row)*placements+placement)*samples+sample)*2;\n            bool cut=masks[mi];')
    kernel=kernel.replace('bool cut_swap=fabs(v[11])/r4>1e10 && fabs(swap)<1e-10;', 'bool cut_swap=masks[mi+1];')
    host=shared[shared.index('std::vector<torch::Tensor> estimate('):shared.index('} // namespace')]
    host=host.replace('estimate(','frozen_estimate(').replace('double lambda5\n)', 'double lambda5, torch::Tensor masks\n)')
    host=host.replace('    for (auto&', '    TORCH_CHECK(masks.is_cuda() && masks.scalar_type()==torch::kBool && masks.is_contiguous() && masks.device()==parents.device(),"invalid frozen UV masks");\n    TORCH_CHECK(masks.sizes()==torch::IntArrayRef({parents.numel(),prepared.size(0),prepared.size(1),2}),"frozen UV mask shape mismatch");\n    for (auto&',1)
    host=host.replace('estimate_kernel<','frozen_estimate_kernel<').replace('offset,count,blocks,p\n','offset,count,blocks,p,masks.data_ptr<bool>()\n')
    (ROOT/'k2_kf/frozen_mask64.cu').write_text('// Generated diagnostic only. Do not use for physical acceptance.\n'+prefix+'\nnamespace {\n'+kernel+host+'\n}\nPYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("estimate",&frozen_estimate);}\n')
    native=(ROOT/'k1/native64.cu').read_text().split('PYBIND11_MODULE')[0]
    physics=(ROOT/'k1/kernel.cu').read_text()
    start=physics.index('template <bool parent_lo = false, bool parent_resummation = false>\n__device__ double k1_integrand64(')
    body=physics[start:physics.index('\nstruct K1SliceConstants',start)]
    body=body.replace('k1_integrand64(', 'frozen_integrand64(').replace('const K1Parameters64& parameters\n)', 'const K1Parameters64& parameters, const K1Parameters64& baseline\n)')
    for name in ('safe_x','safe_y','r'):
        body=body.replace(f'fmin(n_spline64({name}, parameters), 1.0)',f'(n_spline64({name}, baseline)>1.0 ? 1.0 : n_spline64({name}, parameters))')
    clone=native[native.index('namespace {'):]
    clone=clone.replace('native_k1_kernel','frozen_k1_kernel').replace('torch::Tensor native_k1(', 'torch::Tensor frozen_k1(')
    clone=clone.replace('int rows,K1Parameters64 p,','int rows,K1Parameters64 p,K1Parameters64 baseline,')
    clone=clone.replace('k1_integrand64<parent_lo,parent_resummation>(r,z,M_PI*v*v,p)', 'frozen_integrand64<parent_lo,parent_resummation>(r,z,M_PI*v*v,p,baseline)')
    clone=clone.replace('bool parent_lo,bool parent_resummation\n)', 'bool parent_lo,bool parent_resummation, torch::Tensor ba,torch::Tensor bb,torch::Tensor bc,torch::Tensor bd\n)')
    clone=clone.replace('    auto out=torch::empty_like(parents);','    K1Parameters64 baseline=p;baseline.a=ba.data_ptr<double>();baseline.b=bb.data_ptr<double>();baseline.c=bc.data_ptr<double>();baseline.d=bd.data_ptr<double>();\n    auto out=torch::empty_like(parents);')
    clone=clone.replace('parents.numel(),p,','parents.numel(),p,baseline,')
    (ROOT/'k1/frozen_mask64.cu').write_text('// Generated diagnostic only.\n'+native+'\n'+body+'\n'+clone+'\nPYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("integrals",&frozen_k1);}\n')
if __name__=='__main__':generate()
