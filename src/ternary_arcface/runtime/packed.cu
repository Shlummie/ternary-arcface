// Original packed-weight kernels. Global weights stay base-3/FP16.
// Decode only bounded shared-memory tiles; never allocate a dense weight tensor.
#include <mma.h>
#include <cuda_fp16.h>
using namespace nvcuda;

__device__ __forceinline__ __half weight_at(const unsigned char* codes,
 const __half* scales, const __half* dense, int row, int k, int K, int G, int ternary) {
 if (!ternary) return dense[row * K + k];
 int index=row*K+k;
 unsigned int byte=codes[index/5], digit=index%5;
 // Constant divisors compile to integer multiply/shift rather than device division.
 unsigned int trit=(digit==0?byte:digit==1?byte/3:digit==2?byte/9:digit==3?byte/27:byte/81);
 int q=trit%3-1;
 unsigned short alpha=__half_as_ushort(scales[row*((K+G-1)/G)+k/G]);
 return __ushort_as_half(q==0?0:alpha^(q<0?0x8000:0));
}

template<bool SPLIT>
__device__ __forceinline__ void convolution(const float* X,const unsigned char* codes,
 const __half* scales,const __half* dense,float* Y,
 int N,int C,int H,int W,int M,int KH,int KW,int SH,int SW,int PH,int PW,int OH,int OW,int G,int ternary) {
 const int K=C*KH*KW, P=N*OH*OW, spatial=OH*OW;
 const int tid=threadIdx.x, warp=tid/32, wr=warp/4, wc=warp%4;
 const int m0=blockIdx.y*32,p0=blockIdx.x*64;
 __shared__ __align__(32) __half A[32][40];
 __shared__ __align__(32) __half Bhi[64][40];
 __shared__ __align__(32) __half Blo[64][40];
 __shared__ __align__(32) float D[32][64];
 wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> a;
 wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::col_major> b;
 wmma::fragment<wmma::accumulator,16,16,16,float> hi,lo;
 wmma::fill_fragment(hi,0.0f);
 if(SPLIT) wmma::fill_fragment(lo,0.0f);
 for(int k0=0;k0<K;k0+=32) {
   for(int i=tid;i<32*32;i+=256) {
     int r=i/32,k=i%32;
     A[r][k]=(m0+r<M && k0+k<K)?weight_at(codes,scales,dense,m0+r,k0+k,K,G,ternary):__float2half_rn(0.0f);
   }
   for(int i=tid;i<32*64;i+=256) {
     int k=i/64,j=i%64,p=p0+j,kk=k0+k;
     float v=0.0f;
     if(p<P && kk<K) {
       int batch=p/spatial,pos=p%spatial,chan=kk/(KH*KW),tap=kk%(KH*KW);
       int ih=(pos/OW)*SH-PH+tap/KW,iw=(pos%OW)*SW-PW+tap%KW;
       if(ih>=0 && ih<H && iw>=0 && iw<W) v=X[((batch*C+chan)*H+ih)*W+iw];
     }
     __half h=__float2half_rn(v);
     Bhi[j][k]=h;
     if(SPLIT) Blo[j][k]=__float2half_rn(v-__half2float(h));
   }
   __syncthreads();
   #pragma unroll
   for(int t=0;t<32;t+=16) {
     wmma::load_matrix_sync(a,&A[wr*16][t],40);
     wmma::load_matrix_sync(b,&Bhi[wc*16][t],40);
     wmma::mma_sync(hi,a,b,hi);
     if(SPLIT) {
       wmma::load_matrix_sync(b,&Blo[wc*16][t],40);
       wmma::mma_sync(lo,a,b,lo);
     }
   }
   __syncthreads();
 }
 if(SPLIT) {
   #pragma unroll
   for(int i=0;i<hi.num_elements;i++) hi.x[i]+=lo.x[i];
 }
 wmma::store_matrix_sync(&D[wr*16][wc*16],hi,64,wmma::mem_row_major);
 __syncthreads();
 for(int i=tid;i<32*64;i+=256) {
   int r=i/64,j=i%64,p=p0+j;
   if(m0+r<M && p<P) Y[(p/spatial*M+m0+r)*spatial+p%spatial]=D[r][j];
 }
}

#define CONV_ARGS const float* X,const unsigned char* q,const __half* s,const __half* w,float* Y,int N,int C,int H,int W,int M,int KH,int KW,int SH,int SW,int PH,int PW,int OH,int OW,int G,int ternary
#define CONV_PASS X,q,s,w,Y,N,C,H,W,M,KH,KW,SH,SW,PH,PW,OH,OW,G,ternary
extern "C" __global__ void packed_conv_split(CONV_ARGS) { convolution<true>(CONV_PASS); }
extern "C" __global__ void packed_conv_half(CONV_ARGS) { convolution<false>(CONV_PASS); }

// The fast backend decodes one temporary FP16 layer directly into OHWI
// storage for cuDNN. Persistent model storage remains base-3 and FP16 scales.
extern "C" __global__ void decode_channels_last(const unsigned char* q,const __half* s,
 __half* out,int M,int C,int KH,int KW,int G) {
 int i=blockIdx.x*blockDim.x+threadIdx.x,K=C*KH*KW;
 if(i>=M*K)return;
 int row=i/K,local=i%K,k=(local%C)*(KH*KW)+local/C;
 out[i]=weight_at(q,s,nullptr,row,k,K,G,1);
}

extern "C" __global__ void dense_linear(const float* X,const __half* W,const float* bias,
 float* Y,int N,int K,int M,int has_bias) {
 int row=blockIdx.x,batch=blockIdx.y,tid=threadIdx.x;
 float sum=0.0f;
 for(int k=tid;k<K;k+=256) sum=fmaf(__half2float(W[row*K+k]),X[batch*K+k],sum);
 for(int delta=16;delta>0;delta/=2) sum+=__shfl_down_sync(0xffffffff,sum,delta);
 __shared__ float partial[8];
 if(tid%32==0) partial[tid/32]=sum;
 __syncthreads();
 if(tid<32) {
   sum=tid<8?partial[tid]:0.0f;
   for(int delta=16;delta>0;delta/=2) sum+=__shfl_down_sync(0xffffffff,sum,delta);
   if(tid==0) Y[batch*M+row]=sum+(has_bias?bias[row]:0.0f);
 }
}
