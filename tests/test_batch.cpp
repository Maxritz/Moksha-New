// Parity + speed: batched (token-tiled) Q8_0 GEMM vs per-token matvec.
#include <cstdio>
#include <vector>
#include <cmath>
#include "kernels/kernels.h"
using namespace moksha;
struct Lcg { u64 s=88172645463325252ull; u64 next(){s^=s<<13;s^=s>>7;s^=s<<17;return s;} f32 sym(f32 sc){f32 u=f32((next()>>40)&0xFFFFFFu)/16777215.0f;return (u*2-1)*sc;} };
int main(){
    const u32 rows=512, cols=512, nt=16, nb=cols/QK;
    std::vector<f32> x(nt*cols); Lcg rng; for(auto&v:x)v=rng.sym(0.5f);
    std::vector<block_q8_0> w(rows*nb);
    for(u32 r=0;r<rows;++r)for(u32 b=0;b<nb;++b){w[r*nb+b].d=float_to_half(0.02f);for(u32 j=0;j<QK;++j)w[r*nb+b].qs[j]=i8(int(rng.next()%255)-127);}
    std::vector<f32> ref(nt*rows), got(nt*rows);
    for(u32 t=0;t<nt;++t) kern::matvec_scalar(TensorType::Q8_0,w.data(),x.data()+t*cols,ref.data()+t*rows,rows,cols);
    kern::box::matmul_q8_0_batch(w.data(),x.data(),got.data(),rows,cols,nt);
    f32 md=0; for(size_t i=0;i<ref.size();++i) md=fmax(md,fabs(ref[i]-got[i]));
    f32 tol=2e-3f; for(f32 v:ref) tol=fmax(tol,2e-3f*(1+fabs(v)));
    std::printf("batch q8_0 max|diff| %.4g (tol ~%.4g) -> %s\n", md, tol, md<=tol?"ok":"FAIL");
    // speed: batched (token-tiled) vs per-token, best of 3 by cycle count.
    auto bench=[&](bool batch){ std::vector<f32> y(nt*rows); double best=1e9;
        for(int r=0;r<3;++r){ auto t0=__builtin_ia32_rdtsc();
            if(batch) kern::box::matmul_q8_0_batch(w.data(),x.data(),y.data(),rows,cols,nt);
            else for(u32 t=0;t<nt;++t) kern::matvec(TensorType::Q8_0,w.data(),x.data()+t*cols,y.data()+t*rows,rows,cols);
            auto t1=__builtin_ia32_rdtsc(); double cyc(double(t1-t0)); if(cyc<best)best=cyc; }
        return best; };
    double tb=bench(true), tp=bench(false);
    std::printf("batched %.0f cyc  vs per-token %.0f cyc  speedup %.2fx\n", tb, tp, tp/tb);
    std::printf(md<=tol ? "test_batch: PASSED\n" : "test_batch: FAILED\n");
    return md<=tol ? 0 : 1;
}