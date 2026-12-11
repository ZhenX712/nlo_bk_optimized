#pragma once
// Reduce identical spline destinations within a warp before shared FP64 atomics.
// This changes only VJP reduction scheduling, never a production forward.
__device__ __forceinline__ void coefficient_add64(double* gradient,int index,double value){
#if __CUDA_ARCH__ >= 700
    unsigned active=__activemask();
    unsigned group=__match_any_sync(active,index);
    int lane=threadIdx.x&31,leader=__ffs(group)-1;
    double sum=value;
    if(group==0xffffffffu){
        for(int offset=16;offset>0;offset/=2)sum+=__shfl_down_sync(group,sum,offset);
    }else{
        sum=0;
        unsigned remaining=group;
        while(remaining){int source=__ffs(remaining)-1;sum+=__shfl_sync(group,value,source);remaining&=remaining-1;}
    }
    if(lane==leader)atomicAdd(gradient+index,sum);
#else
    atomicAdd(gradient+index,value);
#endif
}
