// rvt_ops.cpp
//
// ONNX Runtime custom operators (domain "rvt", version 1) for the token-sparse RVT (a token is processed only when it is active).
// Built as a shared library and loaded with SessionOptions.register_custom_ops_library(). It does not link against
// libonnxruntime: the API table is taken from the OrtApiBase that ONNX Runtime passes to RegisterCustomOps.
//
//   rvt.ActiveMasks     x (B, Cin, H, W) float32 -> m1 .. m4 uint8 (B, H/f, W/f), (B, H/2f, W/2f), ...
//                       stage 1: a token is active if the sum of |x| over its f x f pixels and all channels is at
//                       least thr (attribute, 1.0). Stages 2 to 4: active if one of the 2 x 2 tokens it covers is.
//                       all_active = 1 gives masks of ones (control: every token through the same operators).
//   rvt.RaggedBlock     x (B, H, W, C), mask (B, H, W) uint8, 14 weight tensors -> y (B, H, W, C) [, stats int64 (4)]
//                       one MaxViT attention block (window or grid layer) for the kept tokens only, every partition
//                       with its own number of kept tokens K_p, no padding; empty partitions are skipped.
//                       mode 1: MLP on the kept tokens; 2: MLP on all tokens; 3: attention half only (no MLP).
//   rvt.RaggedIndex     mask (B, H, W) uint8 -> pos int64 (n), off int64 (B * nP + 1): flat positions of the kept
//                       tokens partition after partition, and the offset of every partition in that list.
//   rvt.RaggedAttention qkv (n, 3C) float32, off int64 (nparts + 1) -> att (n, C): softmax(q k^T / sqrt(dh)) v of
//                       every head inside every partition over its own kept tokens (the core of RaggedBlock).
//   rvt.SparseLSTM      x (B, H, W, C) (the stage features, channels last), h, c (B, C, H, W), mask (B, H, W) uint8,
//                       w_t (2C, 4C), b (4C) -> h_out, c_out (B, C, H, W): the per-token LSTM of RVT (1 x 1
//                       convolution of [x, h], gates f, i, o, cell input g) for the active tokens only; the other
//                       tokens hold their h and c ("hold"). A mask of ones gives the dense LSTM.
//   rvt.SparseDown      x (B, Cin, H, W), mask (B, Ho, Wo) uint8, w_t (Cin k k, Cout), ln_w, ln_b (Cout)
//                       -> y (B, Ho, Wo, Cout): the downsampling convolution of a stage (kernel k, stride, padding,
//                       no bias) and its LayerNorm, computed only at the active output tokens; 0 elsewhere. Exact
//                       only where nothing reads the features of the inactive tokens (attention, sparse MLP and
//                       sparse LSTM of that stage all skip them).
//
// The stage-1 rule and the rules of stages 2 to 4:
//   rvt.SparseDown      attribute fill_bias = 1: the tokens that are not computed get the LayerNorm bias instead of 0.
//   rvt.StageMasks      x (B, Cin, H, W) -> m1 .. m4 uint8 (stages 1 to 4), w1 uint8 (B, H/4, W/4): stage masks of
//                       the rule (attribute rule 0 'any', 1 'frac' with share num/den, 2 'top' with share num/den) and
//                       the flag W (at least 1 event in the 7 x 7 window of the stage-1 convolution).
//   rvt.RestLSTM        x (B, H, W, C), h, c (B, C, H, W), E, W uint8 (B, H, W), h*, c* (C), w_t (2C, 4C), b (4C)
//                       -> h_out, c_out [, upd uint8, dist float (B, H, W)]: the stage-1 LSTM under the stage-1 rule:
//                       tokens with E, W or mean_c |h - h*| > eps are updated, every other token gets (h*, c*).
//   rvt.EventConv       x (B, Cin, H, W), w_t (Cin 7 7, Cout), ln_w, ln_b -> y (B, H/4, W/4, Cout), m1 .. m4, w1:
//                       the stage-1 convolution (kernel 7, stride 4, padding 3) driven by the non-zero input entries,
//                       its LayerNorm at the tokens with W (the bias elsewhere) and the masks of StageMasks.
//
// The stage convolution in the "gather" form:
//   rvt.PatchGather     x (B, Cin, H, W) float32, mask (B, Ho, Wo) uint8 -> rows (n, Cin k k) float32, pos int64 (n):
//                       the k x k input patches (kernel k, stride, padding; zeros outside the map) of the n active
//                       output tokens, one row per token in row-major order (b, y, x), the columns in the order
//                       (channel, kernel row, kernel column) of the reshaped convolution weights; pos = the flat
//                       position b Ho Wo + y Wo + x of each row. Only copies: the matrix product, the LayerNorm and
//                       the scatter back are ordinary ONNX operators (the product runs in the runtime's library).
//
// The arithmetic of RaggedBlock follows models/layers/maxvit/maxvit.py in eval mode:
//   n  = LayerNorm1(x) (identity when has_ln1 = 0), qkv = n Wqkv^T + b (head h: columns [3 dh h, 3 dh h + dh) = q,
//   then k, then v), o_h = softmax(q_h k_h^T dh^-0.5) v_h over the K_p kept tokens of the partition,
//   x1 = x + g1 (concat_h(o_h) Wproj^T + bproj), x2 = x1 + g2 (GELU(LayerNorm2(x1) W1^T + b1) W2^T + b2).
//   Tokens not kept: unchanged (modes 1 and 3) or x + g2 MLP(LayerNorm2(x)) (mode 2).
//
// Threads. Every parallel phase is one call over "slots"; a slot takes work items from shared atomic counters, so
// the result of a token does not depend on the number of threads. Backend (session config entry "rvt.backend"):
//   ort    (default) KernelContext_ParallelFor: the intra-op thread pool of ONNX Runtime itself, no second pool;
//   omp    an OpenMP parallel region per phase (a second thread pool next to the runtime's);
//   serial everything on the calling thread.
// Slots: session config entry "rvt.threads" (default 4). Phase timers: "rvt.profile" = 1 (rvt_profile_dump()).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#undef ORT_API_MANUAL_INIT

#if defined(__AVX2__)
#define RK_VL 8
#else
#define RK_VL 4
#endif

namespace {

constexpr int VL = RK_VL;
typedef float vf __attribute__((vector_size(VL * 4)));
typedef float vfu __attribute__((vector_size(VL * 4), aligned(4)));
typedef int32_t vi __attribute__((vector_size(VL * 4)));
typedef float v4 __attribute__((vector_size(16)));
typedef float v4u __attribute__((vector_size(16), aligned(4)));
typedef int32_t v4i __attribute__((vector_size(16)));

inline vf ld(const float* p) { return *reinterpret_cast<const vfu*>(p); }
inline void st(float* p, vf v) { *reinterpret_cast<vfu*>(p) = v; }
inline vf bc(float s) { vf v = {}; return v + s; }
inline vi as_i(vf v) { vi r; std::memcpy(&r, &v, sizeof r); return r; }
inline vf as_f(vi v) { vf r; std::memcpy(&r, &v, sizeof r); return r; }
inline float hsum(vf v) { float s = 0.f; for (int i = 0; i < VL; ++i) s += v[i]; return s; }
inline float hmax(vf v) { float s = v[0]; for (int i = 1; i < VL; ++i) s = v[i] > s ? v[i] : s; return s; }

// exp for x <= 88 (Cephes expf polynomial, about 1 ulp); inputs below -88.37 give 0. (as ragged_attn.cpp)
inline vf vexp(vf x) {
  const vf hi = bc(88.0f), lo = bc(-88.3762626647949f);
  x = x > hi ? hi : x;
  x = x < lo ? lo : x;
  const vf fx = x * bc(1.44269504088896341f) + bc(0.5f);
  vf tf = __builtin_convertvector(__builtin_convertvector(fx, vi), vf);
  tf = tf > fx ? tf - bc(1.0f) : tf;  // floor
  x = x - tf * bc(0.693359375f) - tf * bc(-2.12194440e-4f);
  const vf z = x * x;
  vf y = bc(1.9875691500E-4f);
  y = y * x + bc(1.3981999507E-3f);
  y = y * x + bc(8.3334519073E-3f);
  y = y * x + bc(4.1665795894E-2f);
  y = y * x + bc(1.6666665459E-1f);
  y = y * x + bc(5.0000001201E-1f);
  y = y * z + x + bc(1.0f);
  const vi e = (__builtin_convertvector(tf, vi) + 127) << 23;
  return y * as_f(e);
}

// erf, Abramowitz and Stegun 7.1.26 (absolute error below 1.5e-7). (as ragged_attn.cpp)
inline vf verf(vf x) {
  const vi sgn = as_i(x) & std::numeric_limits<int32_t>::min();
  const vf a = as_f(as_i(x) & 0x7fffffff);
  const vf t = bc(1.0f) / (bc(0.3275911f) * a + bc(1.0f));
  vf r = bc(1.061405429f);
  r = r * t + bc(-1.453152027f);
  r = r * t + bc(1.421413741f);
  r = r * t + bc(-0.284496736f);
  r = r * t + bc(0.254829592f);
  const vf y = bc(1.0f) - r * t * vexp(-(a * a));
  return as_f(as_i(y) | sgn);
}

inline void gelu_row(float* h, int n) {  // exact GELU: 0.5 x (1 + erf(x / sqrt(2)))
  for (int i = 0; i < n; i += VL) {
    const vf x = ld(h + i);
    st(h + i, bc(0.5f) * x * (bc(1.0f) + verf(x * bc(0.70710678118654752f))));
  }
}

inline vf vsigmoid(vf x) { return bc(1.0f) / (bc(1.0f) + vexp(-x)); }
inline vf vtanh(vf x) { return bc(1.0f) - bc(2.0f) / (vexp(x + x) + bc(1.0f)); }

inline void layernorm_row(const float* x, float* y, int C, const float* w, const float* b, float eps) {
  vf s = {};
  for (int c = 0; c < C; c += VL) s += ld(x + c);
  const vf vm = bc(hsum(s) / (float)C);
  vf q = {};
  for (int c = 0; c < C; c += VL) { const vf d = ld(x + c) - vm; q += d * d; }
  const vf vr = bc(1.0f / std::sqrt(hsum(q) / (float)C + eps));
  for (int c = 0; c < C; c += VL) st(y + c, (ld(x + c) - vm) * vr * ld(w + c) + ld(b + c));
}

// softmax of s[0..n) after scaling; n is a multiple of 8, entries to ignore hold -inf.
inline void softmax_row(float* s, int n, float scale) {
  const vf vs = bc(scale);
  vf m = bc(-INFINITY);
  for (int j = 0; j < n; j += VL) { const vf v = ld(s + j) * vs; st(s + j, v); m = v > m ? v : m; }
  const vf vmax = bc(hmax(m));
  vf sum = {};
  for (int j = 0; j < n; j += VL) { const vf e = vexp(ld(s + j) - vmax); st(s + j, e); sum += e; }
  const vf inv = bc(1.0f / hsum(sum));
  for (int j = 0; j < n; j += VL) st(s + j, ld(s + j) * inv);
}

// Register-blocked micro kernel: C[MR x NV*VL] = A[MR x K] B[K x NV*VL] (+ bias). Sums over k in order with FMA.
template <int MR, int NV>
inline void mk(int K, const float* __restrict A, int lda, const float* __restrict B, int ldb,
               float* __restrict C, int ldc, const float* __restrict bias) {
#if defined(__aarch64__)
  // NEON: four values of a row of A in one register, multiplied by lane (fmla by element): per k one load of B per
  // vector of 4 columns and no broadcast load of A. Same order of the sums as the generic version.
  static_assert(VL == 4, "NEON path expects 4 floats per vector");
  float32x4_t acc[MR][NV];
#pragma GCC unroll 8
  for (int i = 0; i < MR; ++i)
#pragma GCC unroll 8
    for (int v = 0; v < NV; ++v) acc[i][v] = bias ? vld1q_f32(bias + v * 4) : vdupq_n_f32(0.f);
  int k = 0;
  for (; k + 4 <= K; k += 4) {
    float32x4_t a[MR];
#pragma GCC unroll 8
    for (int i = 0; i < MR; ++i) a[i] = vld1q_f32(A + (size_t)i * lda + k);
#define RK_STEP(KK)                                                                    \
  {                                                                                    \
    float32x4_t b[NV];                                                                 \
    const float* bp = B + (size_t)(k + KK) * ldb;                                      \
    _Pragma("GCC unroll 8") for (int v = 0; v < NV; ++v) b[v] = vld1q_f32(bp + v * 4); \
    _Pragma("GCC unroll 8") for (int i = 0; i < MR; ++i)                               \
    _Pragma("GCC unroll 8") for (int v = 0; v < NV; ++v)                               \
      acc[i][v] = vfmaq_laneq_f32(acc[i][v], b[v], a[i], KK);                          \
  }
    RK_STEP(0) RK_STEP(1) RK_STEP(2) RK_STEP(3)
#undef RK_STEP
  }
  for (; k < K; ++k) {
    float32x4_t b[NV];
    const float* bp = B + (size_t)k * ldb;
#pragma GCC unroll 8
    for (int v = 0; v < NV; ++v) b[v] = vld1q_f32(bp + v * 4);
#pragma GCC unroll 8
    for (int i = 0; i < MR; ++i) {
      const float32x4_t a = vdupq_n_f32(A[(size_t)i * lda + k]);
#pragma GCC unroll 8
      for (int v = 0; v < NV; ++v) acc[i][v] = vfmaq_f32(acc[i][v], a, b[v]);
    }
  }
#pragma GCC unroll 8
  for (int i = 0; i < MR; ++i)
#pragma GCC unroll 8
    for (int v = 0; v < NV; ++v) vst1q_f32(C + (size_t)i * ldc + v * 4, acc[i][v]);
#else
  vf acc[MR][NV];
#pragma GCC unroll 8
  for (int i = 0; i < MR; ++i)
#pragma GCC unroll 8
    for (int v = 0; v < NV; ++v) acc[i][v] = bias ? ld(bias + v * VL) : vf{};
  for (int k = 0; k < K; ++k) {
    vf bv[NV];
    const float* b = B + (size_t)k * ldb;
#pragma GCC unroll 8
    for (int v = 0; v < NV; ++v) bv[v] = ld(b + v * VL);
#pragma GCC unroll 8
    for (int i = 0; i < MR; ++i) {
      const vf a = bc(A[(size_t)i * lda + k]);
#pragma GCC unroll 8
      for (int v = 0; v < NV; ++v) acc[i][v] += a * bv[v];
    }
  }
#pragma GCC unroll 8
  for (int i = 0; i < MR; ++i)
#pragma GCC unroll 8
    for (int v = 0; v < NV; ++v) st(C + (size_t)i * ldc + v * VL, acc[i][v]);
#endif
}

template <int NV>
inline void gemm_cols(int M, int K, const float* A, int lda, const float* B, int ldb, float* C, int ldc,
                      const float* bias) {
  int m = 0;
  for (; m + 4 <= M; m += 4) mk<4, NV>(K, A + (size_t)m * lda, lda, B, ldb, C + (size_t)m * ldc, ldc, bias);
  switch (M - m) {
    case 3: mk<3, NV>(K, A + (size_t)m * lda, lda, B, ldb, C + (size_t)m * ldc, ldc, bias); break;
    case 2: mk<2, NV>(K, A + (size_t)m * lda, lda, B, ldb, C + (size_t)m * ldc, ldc, bias); break;
    case 1: mk<1, NV>(K, A + (size_t)m * lda, lda, B, ldb, C + (size_t)m * ldc, ldc, bias); break;
    default: break;
  }
}

// C[M x N] = A[M x K] B[K x N] (+ bias[N]); N must be a multiple of 8. Columns in panels of 16, every panel over all
// M rows (the panel of B stays in the L1 cache).
void gemm(int M, int N, int K, const float* A, int lda, const float* B, int ldb, float* C, int ldc,
          const float* bias) {
  int n = 0;
  for (; n + 16 <= N; n += 16) gemm_cols<16 / VL>(M, K, A, lda, B + n, ldb, C + n, ldc, bias ? bias + n : nullptr);
  if (n < N) gemm_cols<8 / VL>(M, K, A, lda, B + n, ldb, C + n, ldc, bias ? bias + n : nullptr);
}

// ------------------------------------------------------------------------------------------------ threads -------

enum Backend { BK_ORT = 0, BK_OMP = 1, BK_SERIAL = 2 };

struct Pool {
  const OrtKernelContext* ctx = nullptr;
  int backend = BK_ORT;
  int nslots = 1;
  // f(slot) for every slot in [0, nslots); returns when all are done (the barrier between phases).
  template <class F>
  void run(F& f) const {
    if (nslots <= 1 || backend == BK_SERIAL) {
      for (int s = 0; s < std::max(nslots, 1); ++s) f(s);
      return;
    }
#ifdef _OPENMP
    if (backend == BK_OMP) {
#pragma omp parallel num_threads(nslots)
      f(omp_get_thread_num());
      return;
    }
#endif
    auto tramp = [](void* p, size_t i) { (*static_cast<F*>(p))(static_cast<int>(i)); };
    OrtStatus* s = Ort::GetApi().KernelContext_ParallelFor(ctx, tramp, (size_t)nslots, 0, (void*)&f);
    if (s) {
      std::string msg = Ort::GetApi().GetErrorMessage(s);
      Ort::GetApi().ReleaseStatus(s);
      throw std::runtime_error("KernelContext_ParallelFor: " + msg);
    }
  }
};

// ------------------------------------------------------------------------------------------------ profile -------

std::mutex g_prof_mu;
std::map<std::string, std::vector<double>> g_prof;  // node name -> seconds per phase (summed), last entry = calls

struct PhaseTimer {
  bool on;
  std::vector<double> t;
  std::chrono::steady_clock::time_point last;
  explicit PhaseTimer(bool on_) : on(on_) { if (on) last = std::chrono::steady_clock::now(); }
  void mark(size_t phase) {
    if (!on) return;
    const auto now = std::chrono::steady_clock::now();
    if (t.size() <= phase) t.resize(phase + 1, 0.0);
    t[phase] += std::chrono::duration<double>(now - last).count();
    last = now;
  }
  void commit(const std::string& name) {
    if (!on) return;
    std::lock_guard<std::mutex> lk(g_prof_mu);
    auto& v = g_prof[name];
    if (v.size() < t.size() + 1) v.resize(t.size() + 1, 0.0);
    for (size_t i = 0; i < t.size(); ++i) v[i] += t[i];
    v.back() += 1.0;
  }
};

// ------------------------------------------------------------------------------------------------ the block -----

struct LayerW {
  int C, heads, dh, hidden;
  int window, ph, pw;
  const float* ln1_w; const float* ln1_b; float ln1_eps;   // ln1_w == NULL: identity
  const float* wqkv_t; const float* bqkv;                   // (C, 3C), (3C)
  const float* wproj_t; const float* bproj;                 // (C, C), (C)
  const float* g1;                                          // (C) or NULL
  const float* ln2_w; const float* ln2_b; float ln2_eps;
  const float* w1_t; const float* b1;                       // (C, hidden), (hidden)
  const float* w2_t; const float* b2;                       // (hidden, C), (C)
  const float* g2;                                          // (C) or NULL
};

struct Item { int32_t part, head, i0, i1; int64_t cost; };

struct Workspace {
  std::vector<int32_t> pos, off;
  std::vector<Item> items;
  std::vector<float> qkv, att;
  std::vector<std::vector<float>> tls;
};

// Kept tokens of every partition, partition after partition. Returns the number of kept tokens.
int build_lists(const uint8_t* mask, int B, int H, int W, int window, int ph, int pw, std::vector<int32_t>& pos,
                std::vector<int32_t>& off, int64_t* stats) {
  const int nPh = H / ph, nPw = W / pw, nP = nPh * nPw, T = ph * pw;
  const int64_t HW = (int64_t)H * W;
  const int nparts = B * nP;
  off.resize((size_t)nparts + 1);
  pos.resize((size_t)B * HW);
  int nk = 0;
  int64_t pairs = 0, kmax = 0, nonempty = 0;
  for (int b = 0; b < B; ++b)
    for (int p = 0; p < nP; ++p) {
      const int start = nk;
      off[(size_t)b * nP + p] = nk;
      const int pi = p / nPw, pj = p % nPw;
      for (int t = 0; t < T; ++t) {
        const int ti = t / pw, tj = t % pw;
        const int h = window ? pi * ph + ti : ti * nPh + pi;
        const int w = window ? pj * pw + tj : tj * nPw + pj;
        const int64_t idx = (int64_t)b * HW + (int64_t)h * W + w;
        if (!mask || mask[idx]) pos[nk++] = (int32_t)idx;
      }
      const int64_t kp = nk - start;
      pairs += kp * kp;
      kmax = std::max(kmax, kp);
      nonempty += kp > 0;
    }
  off[(size_t)nparts] = nk;
  if (stats) { stats[0] = nk; stats[1] = pairs; stats[2] = kmax; stats[3] = nonempty; }
  return nk;
}

// Attention work items: (partition, head, block of queries), largest first when several threads share them.
void build_items(const int32_t* off, int nparts, int heads, int T, int nt, std::vector<Item>& items) {
  int nonempty = 0;
  for (int q = 0; q < nparts; ++q) nonempty += off[q + 1] > off[q];
  const int QB = (nonempty * heads >= 4 * nt) ? T : 16;
  items.clear();
  for (int q = 0; q < nparts; ++q) {
    const int kp = off[q + 1] - off[q];
    for (int h = 0; h < heads && kp > 0; ++h)
      for (int i0 = 0; i0 < kp; i0 += QB) {
        const int i1 = std::min(kp, i0 + QB);
        items.push_back({q, h, i0, i1, (int64_t)(i1 - i0) * kp});
      }
  }
  if (nt > 1)
    std::stable_sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.cost > b.cost; });
}

// One attention item: rows [base + i0, base + i1) of att = softmax(q k^T * scale) v for one head of one partition.
// qkv rows: C3 floats, head h at columns [3 dh h, 3 dh h + 3 dh) = q, k, v. skt: dh x KPMAX, ss: T x KPMAX scratch.
inline void attention_item(const Item& I, const int32_t* off, const float* qkv, int C3, int dh, float* att, int C,
                           float scale, float* skt, float* ss) {
  const int base = off[I.part], kp = off[I.part + 1] - base, kpad = (kp + 7) & ~7, m = I.i1 - I.i0;
  const int hq = I.head * 3 * dh;
  for (int j = 0; j < kp; ++j) {  // K^T of this head and partition
    const float* src = qkv + (size_t)(base + j) * C3 + hq + dh;
    for (int d = 0; d < dh; ++d) skt[(size_t)d * kpad + j] = src[d];
  }
  for (int d = 0; d < dh; ++d)
    for (int j = kp; j < kpad; ++j) skt[(size_t)d * kpad + j] = 0.f;
  gemm(m, kpad, dh, qkv + (size_t)(base + I.i0) * C3 + hq, C3, skt, kpad, ss, kpad, nullptr);
  for (int i = 0; i < m; ++i) {
    float* srow = ss + (size_t)i * kpad;
    for (int j = kp; j < kpad; ++j) srow[j] = -INFINITY;
    softmax_row(srow, kpad, scale);
  }
  gemm(m, dh, kp, ss, kpad, qkv + (size_t)base * C3 + hq + 2 * dh, C3, att + (size_t)(base + I.i0) * C + (size_t)I.head * dh,
       C, nullptr);
}

// x, out: (B, H, W, C) float32 maps; mask: (B, H, W) bytes 0/1 (NULL = all kept).
// mode 1: MLP on the kept tokens; 2: MLP on all tokens; 3: attention half only (no MLP).
void block_forward(const LayerW& L, const float* x, float* out, const uint8_t* mask, int B, int H, int W, int mode,
                   const Pool& pool, Workspace& ws, int64_t* stats, PhaseTimer& tm) {
  const int C = L.C, heads = L.heads, dh = L.dh, hid = L.hidden, ph = L.ph, pw = L.pw;
  if (C % 16 || dh % 16 || hid % 16 || heads * dh != C || H % ph || W % pw || mode < 1 || mode > 3)
    throw std::runtime_error("RaggedBlock: unsupported shape or mode");
  const int C3 = 3 * C, nP = (H / ph) * (W / pw), T = ph * pw;
  const int64_t NT = (int64_t)B * H * W;
  const int nparts = B * nP;
  const int nt = std::max(1, pool.nslots);

  const int nk = build_lists(mask, B, H, W, L.window, ph, pw, ws.pos, ws.off, stats);
  build_items(ws.off.data(), nparts, heads, T, nt, ws.items);
  const int nitems = (int)ws.items.size();
  tm.mark(0);

  // Rows per chunk of the token-wise parts. Narrow layers: about 4 chunks per thread, 4 to 32 rows (as the kernel).
  // Wide layers (C >= 128): one chunk per thread (the weights are streamed once per chunk), at most 32 rows.
  int64_t rc;
  if (C >= 128) rc = (nk + nt - 1) / nt;
  else rc = (nk + 4LL * nt - 1) / (4LL * nt);
  rc = std::max<int64_t>(4, std::min<int64_t>(32, (rc + 3) / 4 * 4));
  const int RC = (int)rc, RD = 32, RMAX = 32;
  const int nchA = (nk + RC - 1) / RC;
  const int64_t nchD = mode == 2 ? (NT + RD - 1) / RD : 0;
  const int64_t nchO = (NT + 63) / 64;
  const int KPMAX = (T + 7) / 8 * 8;
  ws.qkv.resize((size_t)std::max(nk, 1) * C3);
  ws.att.resize((size_t)std::max(nk, 1) * C);
  const size_t tls_size = (size_t)RMAX * (3 * C + hid) + (size_t)dh * KPMAX + (size_t)T * KPMAX;
  if ((int)ws.tls.size() < nt) ws.tls.resize(nt);
  for (int t = 0; t < nt; ++t)
    if (ws.tls[t].size() < tls_size) ws.tls[t].resize(tls_size);

  std::atomic<int64_t> cnt[5];
  for (auto& c : cnt) c.store(0);
  float* qkv = ws.qkv.data();
  float* att = ws.att.data();
  const int32_t* pos = ws.pos.data();
  const int32_t* off = ws.off.data();
  const Item* items = ws.items.data();
  const float scale = 1.0f / std::sqrt((float)dh);
  std::vector<float*> tbuf(nt);
  for (int t = 0; t < nt; ++t) tbuf[t] = ws.tls[t].data();

  // 1. Output map = copy of the input; kept tokens: gather, LayerNorm1, QKV projection.
  auto ph1 = [&](int slot) {
    float* sa = tbuf[slot];
    for (int64_t c; (c = cnt[0].fetch_add(1)) < nchO;) {
      const int64_t r0 = c * 64, r1 = std::min(NT, r0 + 64);
      std::memcpy(out + r0 * C, x + r0 * C, sizeof(float) * (size_t)((r1 - r0) * C));
    }
    for (int64_t c; (c = cnt[1].fetch_add(1)) < nchA;) {
      const int r0 = (int)c * RC, r1 = std::min(nk, r0 + RC);
      for (int r = r0; r < r1; ++r) {
        const float* src = x + (int64_t)pos[r] * C;
        float* dst = sa + (size_t)(r - r0) * C;
        if (L.ln1_w) layernorm_row(src, dst, C, L.ln1_w, L.ln1_b, L.ln1_eps);
        else std::memcpy(dst, src, sizeof(float) * C);
      }
      gemm(r1 - r0, C3, C, sa, C, L.wqkv_t, C3, qkv + (size_t)r0 * C3, C3, L.bqkv);
    }
  };
  pool.run(ph1);
  tm.mark(1);
  // 2. Attention inside every partition with its own K_p.
  auto ph2 = [&](int slot) {
    float* sa = tbuf[slot];
    float* skt = sa + (size_t)RMAX * (3 * C + hid);
    float* ss = skt + (size_t)dh * KPMAX;
    for (int64_t it; (it = cnt[2].fetch_add(1)) < nitems;)
      attention_item(items[it], off, qkv, C3, dh, att, C, scale, skt, ss);
  };
  if (nitems) pool.run(ph2);
  tm.mark(2);
  // 3. Kept tokens: output projection, layer scale and residual, then (mode 1) the MLP half of the block.
  auto ph3 = [&](int slot) {
    float* sa = tbuf[slot];
    float* sb = sa + (size_t)RMAX * C;
    float* sc = sb + (size_t)RMAX * C;
    float* sd = sc + (size_t)RMAX * C;
    for (int64_t c; (c = cnt[3].fetch_add(1)) < nchA;) {
      const int r0 = (int)c * RC, r1 = std::min(nk, r0 + RC), n = r1 - r0;
      gemm(n, C, C, att + (size_t)r0 * C, C, L.wproj_t, C, sa, C, L.bproj);
      for (int r = r0; r < r1; ++r) {
        const float* xr = x + (int64_t)pos[r] * C;
        const float* y = sa + (size_t)(r - r0) * C;
        float* x1 = sb + (size_t)(r - r0) * C;
        for (int k = 0; k < C; k += VL) st(x1 + k, ld(xr + k) + (L.g1 ? ld(L.g1 + k) * ld(y + k) : ld(y + k)));
      }
      if (mode == 1) {
        for (int i = 0; i < n; ++i) layernorm_row(sb + (size_t)i * C, sc + (size_t)i * C, C, L.ln2_w, L.ln2_b, L.ln2_eps);
        gemm(n, hid, C, sc, C, L.w1_t, hid, sd, hid, L.b1);
        for (int i = 0; i < n; ++i) gelu_row(sd + (size_t)i * hid, hid);
        gemm(n, C, hid, sd, hid, L.w2_t, C, sa, C, L.b2);
        for (int r = r0; r < r1; ++r) {
          const float* x1 = sb + (size_t)(r - r0) * C;
          const float* mo = sa + (size_t)(r - r0) * C;
          float* o = out + (int64_t)pos[r] * C;
          for (int k = 0; k < C; k += VL) st(o + k, ld(x1 + k) + (L.g2 ? ld(L.g2 + k) * ld(mo + k) : ld(mo + k)));
        }
      } else {
        for (int r = r0; r < r1; ++r) std::memcpy(out + (int64_t)pos[r] * C, sb + (size_t)(r - r0) * C, sizeof(float) * C);
      }
    }
  };
  if (nk) pool.run(ph3);
  tm.mark(3);
  if (mode == 2) {
    // 4. Dense MLP over all tokens of the map.
    auto ph4 = [&](int slot) {
      float* sa = tbuf[slot];
      float* sc = sa + (size_t)2 * RMAX * C;
      float* sd = sa + (size_t)3 * RMAX * C;
      for (int64_t c; (c = cnt[4].fetch_add(1)) < nchD;) {
        const int64_t r0 = c * RD, r1 = std::min(NT, r0 + RD);
        const int n = (int)(r1 - r0);
        float* o = out + r0 * C;
        for (int i = 0; i < n; ++i) layernorm_row(o + (size_t)i * C, sc + (size_t)i * C, C, L.ln2_w, L.ln2_b, L.ln2_eps);
        gemm(n, hid, C, sc, C, L.w1_t, hid, sd, hid, L.b1);
        for (int i = 0; i < n; ++i) gelu_row(sd + (size_t)i * hid, hid);
        gemm(n, C, hid, sd, hid, L.w2_t, C, sa, C, L.b2);
        for (int i = 0; i < n; ++i) {
          float* orow = o + (size_t)i * C;
          const float* mo = sa + (size_t)i * C;
          for (int k = 0; k < C; k += VL) st(orow + k, ld(orow + k) + (L.g2 ? ld(L.g2 + k) * ld(mo + k) : ld(mo + k)));
        }
      }
    };
    pool.run(ph4);
    tm.mark(4);
  }
}

// The core alone: att (n x C) from qkv (n x 3C) and the partition offsets.
void attention_forward(const float* qkv, const int32_t* off, int nparts, int n, int C, int heads, int T,
                       float* att, const Pool& pool, Workspace& ws) {
  const int dh = C / heads, C3 = 3 * C;
  const int nt = std::max(1, pool.nslots);
  build_items(off, nparts, heads, T, nt, ws.items);
  const int nitems = (int)ws.items.size();
  if (!nitems) return;
  const int KPMAX = (T + 7) / 8 * 8;
  const size_t tls_size = (size_t)dh * KPMAX + (size_t)T * KPMAX;
  if ((int)ws.tls.size() < nt) ws.tls.resize(nt);
  for (int t = 0; t < nt; ++t)
    if (ws.tls[t].size() < tls_size) ws.tls[t].resize(tls_size);
  std::atomic<int64_t> cnt{0};
  const Item* items = ws.items.data();
  const float scale = 1.0f / std::sqrt((float)dh);
  std::vector<float*> tbuf(nt);
  for (int t = 0; t < nt; ++t) tbuf[t] = ws.tls[t].data();
  auto f = [&](int slot) {
    float* skt = tbuf[slot];
    float* ss = skt + (size_t)dh * KPMAX;
    for (int64_t it; (it = cnt.fetch_add(1)) < nitems;)
      attention_item(items[it], off, qkv, C3, dh, att, C, scale, skt, ss);
  };
  pool.run(f);
  (void)n;
}

// Stage-1 mask: sum of |x| over the f x f pixels of a token and all Cin channels >= thr. Rows of tokens in parallel.
void active_mask_s1(const float* x, int B, int Cin, int H, int W, int f, float thr, uint8_t* out, const Pool& pool) {
  const int Ht = H / f, Wt = W / f;
  std::atomic<int64_t> cnt{0};
  const int64_t nrows = (int64_t)B * Ht;
  auto run = [&](int) {
    std::vector<float> acc((size_t)Wt * 4);
    for (int64_t bt; (bt = cnt.fetch_add(1)) < nrows;) {
      const int b = (int)(bt / Ht), ti = (int)(bt % Ht);
      uint8_t* o = out + (size_t)bt * Wt;
      if (f == 4) {
        v4* a = reinterpret_cast<v4*>(acc.data());
        for (int tj = 0; tj < Wt; ++tj) a[tj] = v4{0.f, 0.f, 0.f, 0.f};
        for (int c = 0; c < Cin; ++c)
          for (int dy = 0; dy < 4; ++dy) {
            const float* row = x + (((size_t)b * Cin + c) * H + (size_t)ti * 4 + dy) * W;
            for (int tj = 0; tj < Wt; ++tj) {
              v4 v = *reinterpret_cast<const v4u*>(row + 4 * tj);
              v4i bits;
              std::memcpy(&bits, &v, sizeof bits);
              bits &= 0x7fffffff;  // |x|
              std::memcpy(&v, &bits, sizeof v);
              a[tj] += v;
            }
          }
        for (int tj = 0; tj < Wt; ++tj) {
          const v4 s = a[tj];
          o[tj] = (uint8_t)(((s[0] + s[1]) + (s[2] + s[3])) >= thr);
        }
      } else {
        for (int tj = 0; tj < Wt; ++tj) acc[tj] = 0.f;
        for (int c = 0; c < Cin; ++c)
          for (int dy = 0; dy < f; ++dy) {
            const float* row = x + (((size_t)b * Cin + c) * H + (size_t)ti * f + dy) * W;
            for (int tj = 0; tj < Wt; ++tj)
              for (int dx = 0; dx < f; ++dx) acc[tj] += std::fabs(row[tj * f + dx]);
          }
        for (int tj = 0; tj < Wt; ++tj) o[tj] = (uint8_t)(acc[tj] >= thr);
      }
    }
  };
  pool.run(run);
}

// The per-token LSTM for the active tokens. x: (B, H, W, C) channels last; h, c, h_out, c_out: (B, C, H, W).
// h_out, c_out = copies of h, c; then for every active token: mix = [x, h] w_t + b (4C), f, i, o = sigmoid of the
// first three C, g = tanh of the last C, c' = f c + i g, h' = o tanh(c'), written at the token.
struct LstmWs {
  std::vector<int32_t> pos;
  std::vector<std::vector<float>> tls;
};

void lstm_forward(const float* x, const float* h, const float* c, const uint8_t* mask, int B, int H, int W, int C,
                  const float* w_t, const float* bias, float* h_out, float* c_out, const Pool& pool, LstmWs& ws) {
  if (C % 16) throw std::runtime_error("SparseLSTM: C must be a multiple of 16");
  const int64_t HW = (int64_t)H * W, NT = (int64_t)B * HW, MAP = NT * C;
  ws.pos.resize((size_t)NT);
  int nk = 0;
  for (int64_t i = 0; i < NT; ++i)
    if (!mask || mask[i]) ws.pos[nk++] = (int32_t)i;
  const int nt = std::max(1, pool.nslots);
  // rows per chunk as in block_forward: wide layers (C >= 128) one chunk per thread (the weights are streamed once
  // per chunk), narrow layers about 4 chunks per thread; 4 to 32 rows
  int64_t rc = C >= 128 ? (nk + nt - 1) / nt : (nk + 4LL * nt - 1) / (4LL * nt);
  rc = std::max<int64_t>(4, std::min<int64_t>(32, (rc + 3) / 4 * 4));
  const int RC = (int)rc, RMAX = 32;
  const int nch = (nk + RC - 1) / RC;
  const int64_t CH = 16384;  // floats per copy chunk
  const int64_t ncopy = (MAP + CH - 1) / CH;
  const size_t tls_size = (size_t)RMAX * (2 * C + 4 * C + C);
  if ((int)ws.tls.size() < nt) ws.tls.resize(nt);
  for (int t = 0; t < nt; ++t)
    if (ws.tls[t].size() < tls_size) ws.tls[t].resize(tls_size);
  std::vector<float*> tbuf(nt);
  for (int t = 0; t < nt; ++t) tbuf[t] = ws.tls[t].data();
  std::atomic<int64_t> cnt[2];
  cnt[0].store(0);
  cnt[1].store(0);
  const int32_t* pos = ws.pos.data();
  auto run = [&](int slot) {
    for (int64_t k; (k = cnt[0].fetch_add(1)) < 2 * ncopy;) {
      const bool is_c = k >= ncopy;
      const int64_t r0 = (is_c ? k - ncopy : k) * CH, r1 = std::min(MAP, r0 + CH);
      std::memcpy((is_c ? c_out : h_out) + r0, (is_c ? c : h) + r0, sizeof(float) * (size_t)(r1 - r0));
    }
  };
  pool.run(run);
  auto run2 = [&](int slot) {
    float* xh = tbuf[slot];                       // RMAX x 2C
    float* mix = xh + (size_t)RMAX * 2 * C;       // RMAX x 4C
    float* cp = mix + (size_t)RMAX * 4 * C;       // RMAX x C (previous c of the rows)
    for (int64_t k; (k = cnt[1].fetch_add(1)) < nch;) {
      const int r0 = (int)k * RC, r1 = std::min(nk, r0 + RC), n = r1 - r0;
      for (int r = r0; r < r1; ++r) {
        const int64_t t = pos[r], b = t / HW, p = t % HW;
        float* row = xh + (size_t)(r - r0) * 2 * C;
        std::memcpy(row, x + t * C, sizeof(float) * C);
        const float* hb = h + (b * C) * HW + p;
        const float* cb = c + (b * C) * HW + p;
        float* cr = cp + (size_t)(r - r0) * C;
        for (int ch = 0; ch < C; ++ch) {
          row[C + ch] = hb[(int64_t)ch * HW];
          cr[ch] = cb[(int64_t)ch * HW];
        }
      }
      gemm(n, 4 * C, 2 * C, xh, 2 * C, w_t, 4 * C, mix, 4 * C, bias);
      for (int r = r0; r < r1; ++r) {
        const int64_t t = pos[r], b = t / HW, p = t % HW;
        float* m = mix + (size_t)(r - r0) * 4 * C;
        float* cr = cp + (size_t)(r - r0) * C;
        for (int k2 = 0; k2 < C; k2 += VL) {
          const vf f = vsigmoid(ld(m + k2)), i = vsigmoid(ld(m + C + k2)), o = vsigmoid(ld(m + 2 * C + k2));
          const vf g = vtanh(ld(m + 3 * C + k2));
          const vf cn = f * ld(cr + k2) + i * g;
          st(cr + k2, cn);
          st(m + k2, o * vtanh(cn));  // h' into the first C of the row
        }
        float* ho = h_out + (b * C) * HW + p;
        float* co = c_out + (b * C) * HW + p;
        for (int ch = 0; ch < C; ++ch) {
          ho[(int64_t)ch * HW] = m[ch];
          co[(int64_t)ch * HW] = cr[ch];
        }
      }
    }
  };
  if (nk) pool.run(run2);
}

// The downsampling convolution at the active output tokens only (im2col of each active token, one matrix product per
// chunk of tokens, LayerNorm of the row); y = 0 at the other tokens.
struct DownWs {
  std::vector<int32_t> pos;
  std::vector<std::vector<float>> tls;
};

void down_forward(const float* x, int B, int Cin, int H, int W, const uint8_t* mask, int Ho, int Wo, int k, int stride,
                  int pad, const float* w_t, int Cout, const float* lnw, const float* lnb, float eps, float* y,
                  const Pool& pool, DownWs& ws, int fill_bias = 0) {
  if (Cout % 16) throw std::runtime_error("SparseDown: Cout must be a multiple of 16");
  const int K = Cin * k * k;
  const int64_t HWo = (int64_t)Ho * Wo, NT = (int64_t)B * HWo;
  ws.pos.resize((size_t)NT);
  int nk = 0;
  for (int64_t i = 0; i < NT; ++i)
    if (!mask || mask[i]) ws.pos[nk++] = (int32_t)i;
  const int nt = std::max(1, pool.nslots);
  int64_t rc = Cout >= 128 ? (nk + nt - 1) / nt : (nk + 4LL * nt - 1) / (4LL * nt);
  rc = std::max<int64_t>(4, std::min<int64_t>(32, (rc + 3) / 4 * 4));
  const int RC = (int)rc, RMAX = 32;
  const int nch = (nk + RC - 1) / RC;
  const int64_t MAP = NT * Cout, CH = 16384;
  const int64_t nzero = (MAP + CH - 1) / CH;
  const size_t tls_size = (size_t)RMAX * (K + Cout);
  if ((int)ws.tls.size() < nt) ws.tls.resize(nt);
  for (int t = 0; t < nt; ++t)
    if (ws.tls[t].size() < tls_size) ws.tls[t].resize(tls_size);
  std::vector<float*> tbuf(nt);
  for (int t = 0; t < nt; ++t) tbuf[t] = ws.tls[t].data();
  std::atomic<int64_t> cnt[2];
  cnt[0].store(0);
  cnt[1].store(0);
  const int32_t* pos = ws.pos.data();
  auto run = [&](int slot) {
    float* col = tbuf[slot];                 // RMAX x K
    float* o = col + (size_t)RMAX * K;       // RMAX x Cout
    for (int64_t c; (c = cnt[1].fetch_add(1)) < nch;) {
      const int r0 = (int)c * RC, r1 = std::min(nk, r0 + RC), n = r1 - r0;
      for (int r = r0; r < r1; ++r) {
        const int64_t t = pos[r], b = t / HWo, p = t % HWo;
        const int oy = (int)(p / Wo), ox = (int)(p % Wo);
        float* row = col + (size_t)(r - r0) * K;
        for (int ci = 0; ci < Cin; ++ci) {
          const float* xc = x + ((int64_t)b * Cin + ci) * H * W;
          for (int ky = 0; ky < k; ++ky) {
            const int iy = oy * stride - pad + ky;
            float* dst = row + ((size_t)ci * k + ky) * k;
            if (iy < 0 || iy >= H) {
              for (int kx = 0; kx < k; ++kx) dst[kx] = 0.f;
              continue;
            }
            const float* src = xc + (int64_t)iy * W;
            for (int kx = 0; kx < k; ++kx) {
              const int ix = ox * stride - pad + kx;
              dst[kx] = (ix >= 0 && ix < W) ? src[ix] : 0.f;
            }
          }
        }
      }
      gemm(n, Cout, K, col, K, w_t, Cout, o, Cout, nullptr);
      for (int r = r0; r < r1; ++r)
        layernorm_row(o + (size_t)(r - r0) * Cout, y + (int64_t)pos[r] * Cout, Cout, lnw, lnb, eps);
    }
  };
  // two phases: the zero fill of the whole map first, then the active rows
  auto run_fill = [&](int slot) {
    for (int64_t c; (c = cnt[0].fetch_add(1)) < nzero;) {
      const int64_t r0 = c * CH, r1 = std::min(MAP, r0 + CH);
      std::memset(y + r0, 0, sizeof(float) * (size_t)(r1 - r0));
    }
  };
  // fill_bias = 1 writes the LayerNorm bias (the LayerNorm of a zero convolution output, i.e. the
  // value of a token without events in its window when the convolution has no bias) at every token instead of 0;
  // the active tokens are then overwritten. Rows of Cout floats, so the fill goes token by token.
  auto run_fill_bias = [&](int slot) {
    for (int64_t c; (c = cnt[0].fetch_add(1)) < (NT + 255) / 256;) {
      const int64_t t0 = c * 256, t1 = std::min(NT, t0 + 256);
      for (int64_t t = t0; t < t1; ++t) std::memcpy(y + t * Cout, lnb, sizeof(float) * (size_t)Cout);
    }
  };
  if (fill_bias) pool.run(run_fill_bias);
  else pool.run(run_fill);
  if (nk) pool.run(run);
}

// ----------------------------------------------------------------------------------------------------------------
// Stage-1 flags, stage masks of the rules 'any', 'frac' and 'top', the stage-1 LSTM with the rest state, and the
// event-driven stage-1 convolution. Stage-1 geometry: tokens of 4 x 4 pixels, convolution
// kernel 7, stride 4, padding 3 (the window of token (i, j) is pixels 4i-3 .. 4i+3 and 4j-3 .. 4j+3, clipped).

// Per stage-1 token: sums of |x| over all channels of its own 4 x 4 pixels (full), of its last 3 columns (lc), of
// its last 3 rows (lr) and of its last 3 rows x last 3 columns (cor). The 7 x 7 window of token (i, j) is
// full(i, j) + lr(i-1, j) + lc(i, j-1) + cor(i-1, j-1). Sums of the integer event counts: exact in any order.
struct S1Sums {
  std::vector<float> full, lr, lc, cor;
  void reset(size_t n) {
    full.assign(n, 0.f);
    lr.assign(n, 0.f);
    lc.assign(n, 0.f);
    cor.assign(n, 0.f);
  }
};

// One pass over the dense input: rows of tokens in parallel (each token row = 4 pixel rows x all channels).
void s1_sums_dense(const float* x, int B, int Cin, int H, int W, S1Sums& S, const Pool& pool) {
  if (H % 4 || W % 4) throw std::runtime_error("stage-1 sums: H and W must be multiples of 4");
  const int Ht = H / 4, Wt = W / 4;
  S.reset((size_t)B * Ht * Wt);
  std::atomic<int64_t> cnt{0};
  const int64_t nrows = (int64_t)B * Ht;
  auto run = [&](int) {
    std::vector<float> racc((size_t)W + 4);
    for (int64_t bt; (bt = cnt.fetch_add(1)) < nrows;) {
      const int b = (int)(bt / Ht), ti = (int)(bt % Ht);
      float* full = S.full.data() + bt * Wt;
      float* lr = S.lr.data() + bt * Wt;
      float* lc = S.lc.data() + bt * Wt;
      float* cor = S.cor.data() + bt * Wt;
      for (int dy = 0; dy < 4; ++dy) {
        v4* a = reinterpret_cast<v4*>(racc.data());
        for (int q = 0; q < W / 4; ++q) a[q] = v4{0.f, 0.f, 0.f, 0.f};
        for (int c = 0; c < Cin; ++c) {
          const float* row = x + (((size_t)b * Cin + c) * H + (size_t)ti * 4 + dy) * W;
          for (int q = 0; q < W / 4; ++q) {
            v4 v = *reinterpret_cast<const v4u*>(row + 4 * q);
            v4i bits;
            std::memcpy(&bits, &v, sizeof bits);
            bits &= 0x7fffffff;  // |x|
            std::memcpy(&v, &bits, sizeof v);
            a[q] += v;
          }
        }
        for (int tj = 0; tj < Wt; ++tj) {
          const float* r = racc.data() + 4 * tj;
          const float l3 = (r[1] + r[2]) + r[3];
          const float f4 = r[0] + l3;
          full[tj] += f4;
          lc[tj] += l3;
          if (dy >= 1) {
            lr[tj] += f4;
            cor[tj] += l3;
          }
        }
      }
    }
  };
  pool.run(run);
}

// Masks m[0..3] (stages 1 to 4) and the window flag w1 (stage 1) from the stage-1 sums.
// rule 0 'any': stage 1 full >= thr; stages 2 to 4 active if one of the 2 x 2 tokens of the previous stage is.
// rule 1 'frac': stage 1 as 'any'; a token of stage l (l = 1, 2, 3; it covers b x b stage-1 tokens, b = 2^l) is
//   active if at least ceil(num / den * b * b) of them are active (counted on the stage-1 map).
// rule 2 'top': every stage on its own: count = events in its pixel area (sum of the stage-1 counts it covers),
//   K = ceil(num / den * N), kept if count >= max(thr, the K-th largest count of the stage) (ties at the cut kept).
// w1: the 7 x 7 window sum >= thr. all_active: masks and w1 of ones.
void compute_masks(const S1Sums& S, int B, int Ht, int Wt, int rule, int64_t num, int64_t den, float thr,
                   int all_active, uint8_t* const m[4], uint8_t* w1) {
  const int64_t HW = (int64_t)Ht * Wt;
  if (all_active) {
    int h = Ht, w = Wt;
    for (int l = 0; l < 4; ++l) {
      if (m[l]) std::memset(m[l], 1, (size_t)B * h * w);
      h /= 2;
      w /= 2;
    }
    if (w1) std::memset(w1, 1, (size_t)B * HW);
    return;
  }
  if (w1)
    for (int b = 0; b < B; ++b)
      for (int i = 0; i < Ht; ++i)
        for (int j = 0; j < Wt; ++j) {
          const int64_t t = b * HW + (int64_t)i * Wt + j;
          float s = S.full[t];
          if (i > 0) s += S.lr[t - Wt];
          if (j > 0) s += S.lc[t - 1];
          if (i > 0 && j > 0) s += S.cor[t - Wt - 1];
          w1[t] = (uint8_t)(s >= thr);
        }
  if (rule == 2) {
    std::vector<float> cnt(S.full.begin(), S.full.begin() + B * HW), nxt, tmp;
    int h = Ht, w = Wt;
    for (int l = 0; l < 4; ++l) {
      if (l > 0) {
        const int h2 = h / 2, w2 = w / 2;
        nxt.assign((size_t)B * h2 * w2, 0.f);
        for (int b = 0; b < B; ++b)
          for (int i = 0; i < h2; ++i)
            for (int j = 0; j < w2; ++j) {
              const float* p = cnt.data() + ((size_t)b * h + 2 * i) * w + 2 * j;
              nxt[((size_t)b * h2 + i) * w2 + j] = (p[0] + p[1]) + (p[w] + p[w + 1]);
            }
        cnt.swap(nxt);
        h = h2;
        w = w2;
      }
      const int64_t N = (int64_t)h * w;
      const int64_t K = (num * N + den - 1) / den;
      for (int b = 0; b < B; ++b) {
        const float* cb = cnt.data() + b * N;
        tmp.assign(cb, cb + N);
        std::nth_element(tmp.begin(), tmp.begin() + (K - 1), tmp.end(), std::greater<float>());
        const float cut = std::max(tmp[(size_t)(K - 1)], thr);
        for (int64_t t = 0; t < N; ++t) m[l][b * N + t] = (uint8_t)(cb[t] >= cut);
      }
    }
    return;
  }
  for (int64_t t = 0; t < B * HW; ++t) m[0][t] = (uint8_t)(S.full[t] >= thr);
  int h = Ht, w = Wt;
  for (int l = 1; l < 4; ++l) {
    const int h2 = h / 2, w2 = w / 2, bs = 1 << l;
    if (rule == 0) {
      const uint8_t* prev = m[l - 1];
      for (int b = 0; b < B; ++b)
        for (int i = 0; i < h2; ++i)
          for (int j = 0; j < w2; ++j) {
            const uint8_t* p = prev + ((size_t)b * h + 2 * i) * w + 2 * j;
            m[l][((size_t)b * h2 + i) * w2 + j] = (uint8_t)((p[0] | p[1] | p[w] | p[w + 1]) != 0);
          }
    } else {
      const int64_t need = (num * bs * bs + den - 1) / den;
      for (int b = 0; b < B; ++b)
        for (int i = 0; i < h2; ++i)
          for (int j = 0; j < w2; ++j) {
            int64_t n = 0;
            for (int di = 0; di < bs; ++di)
              for (int dj = 0; dj < bs; ++dj) n += m[0][b * HW + (int64_t)(i * bs + di) * Wt + j * bs + dj];
            m[l][((size_t)b * h2 + i) * w2 + j] = (uint8_t)(n >= need);
          }
    }
    h = h2;
    w = w2;
  }
}

// The stage-1 LSTM under the stage-1 rule. x: (B, H, W, C) channels last (the stage features); h, c, h_out, c_out:
// (B, C, H, W); e, w: flags E and W (uint8, B H W); hr, cr: the rest state (C). Per token: dist = mean over the
// channels of |h - hr|, R = dist > eps; tokens with E, W or R: the per-token LSTM of RVT from their own h, c and x;
// every other token: h_out, c_out = hr, cr. upd_out, dist_out (optional): the update flag and dist of every token.
struct RestWs {
  std::vector<int32_t> pos;
  std::vector<uint8_t> upd;
  std::vector<float> dist;
  std::vector<std::vector<float>> tls;
};

void rest_lstm_forward(const float* x, const float* h, const float* c, const uint8_t* e, const uint8_t* wm,
                       const float* hr, const float* cr, float eps, int B, int H, int W, int C, const float* w_t,
                       const float* bias, float* h_out, float* c_out, uint8_t* upd_out, float* dist_out,
                       const Pool& pool, RestWs& ws) {
  if (C % 16) throw std::runtime_error("RestLSTM: C must be a multiple of 16");
  const int64_t HW = (int64_t)H * W, NT = (int64_t)B * HW;
  ws.upd.resize((size_t)NT);
  ws.dist.resize((size_t)NT);
  const int nt = std::max(1, pool.nslots);
  const int64_t TB = 256;
  const int64_t ncb = (HW + TB - 1) / TB, nchunk1 = (int64_t)B * ncb;
  std::atomic<int64_t> cnt[2];
  cnt[0].store(0);
  cnt[1].store(0);
  const float invC = 1.0f / (float)C;
  // 1. distance to rest, flags, and the rest state written at every token (overwritten below for updated tokens)
  auto run1 = [&](int) {
    float acc[256];
    for (int64_t k; (k = cnt[0].fetch_add(1)) < nchunk1;) {
      const int64_t b = k / ncb, p0 = (k % ncb) * TB, p1 = std::min(HW, p0 + TB), n = p1 - p0;
      for (int64_t q = 0; q < n; ++q) acc[q] = 0.f;
      for (int ch = 0; ch < C; ++ch) {
        const float* hp = h + (b * C + ch) * HW + p0;
        float* ho = h_out + (b * C + ch) * HW + p0;
        float* co = c_out + (b * C + ch) * HW + p0;
        const float r = hr[ch], rc = cr[ch];
        for (int64_t q = 0; q < n; ++q) {
          acc[q] += std::fabs(hp[q] - r);
          ho[q] = r;
          co[q] = rc;
        }
      }
      for (int64_t q = 0; q < n; ++q) {
        const int64_t t = b * HW + p0 + q;
        const float d = acc[q] * invC;
        ws.dist[t] = d;
        ws.upd[t] = (uint8_t)((e[t] != 0) | (wm[t] != 0) | (d > eps));
      }
    }
  };
  pool.run(run1);
  ws.pos.resize((size_t)NT);
  int nk = 0;
  for (int64_t i = 0; i < NT; ++i)
    if (ws.upd[i]) ws.pos[nk++] = (int32_t)i;
  int64_t rc = (nk + 4LL * nt - 1) / (4LL * nt);
  rc = std::max<int64_t>(4, std::min<int64_t>(32, (rc + 3) / 4 * 4));
  const int RC = (int)rc, RMAX = 32;
  const int nch = (nk + RC - 1) / RC;
  const size_t tls_size = (size_t)RMAX * (2 * C + 4 * C + C);
  if ((int)ws.tls.size() < nt) ws.tls.resize(nt);
  for (int t = 0; t < nt; ++t)
    if (ws.tls[t].size() < tls_size) ws.tls[t].resize(tls_size);
  std::vector<float*> tbuf(nt);
  for (int t = 0; t < nt; ++t) tbuf[t] = ws.tls[t].data();
  const int32_t* pos = ws.pos.data();
  // 2. the LSTM of the updated tokens (as lstm_forward)
  auto run2 = [&](int slot) {
    float* xh = tbuf[slot];                       // RMAX x 2C
    float* mix = xh + (size_t)RMAX * 2 * C;       // RMAX x 4C
    float* cp = mix + (size_t)RMAX * 4 * C;       // RMAX x C (previous c of the rows)
    for (int64_t k; (k = cnt[1].fetch_add(1)) < nch;) {
      const int r0 = (int)k * RC, r1 = std::min(nk, r0 + RC), n = r1 - r0;
      for (int r = r0; r < r1; ++r) {
        const int64_t t = pos[r], b = t / HW, p = t % HW;
        float* row = xh + (size_t)(r - r0) * 2 * C;
        std::memcpy(row, x + t * C, sizeof(float) * C);
        const float* hb = h + (b * C) * HW + p;
        const float* cb = c + (b * C) * HW + p;
        float* crow = cp + (size_t)(r - r0) * C;
        for (int ch = 0; ch < C; ++ch) {
          row[C + ch] = hb[(int64_t)ch * HW];
          crow[ch] = cb[(int64_t)ch * HW];
        }
      }
      gemm(n, 4 * C, 2 * C, xh, 2 * C, w_t, 4 * C, mix, 4 * C, bias);
      for (int r = r0; r < r1; ++r) {
        const int64_t t = pos[r], b = t / HW, p = t % HW;
        float* m = mix + (size_t)(r - r0) * 4 * C;
        float* crow = cp + (size_t)(r - r0) * C;
        for (int k2 = 0; k2 < C; k2 += VL) {
          const vf f = vsigmoid(ld(m + k2)), i = vsigmoid(ld(m + C + k2)), o = vsigmoid(ld(m + 2 * C + k2));
          const vf g = vtanh(ld(m + 3 * C + k2));
          const vf cn = f * ld(crow + k2) + i * g;
          st(crow + k2, cn);
          st(m + k2, o * vtanh(cn));
        }
        float* ho = h_out + (b * C) * HW + p;
        float* co = c_out + (b * C) * HW + p;
        for (int ch = 0; ch < C; ++ch) {
          ho[(int64_t)ch * HW] = m[ch];
          co[(int64_t)ch * HW] = crow[ch];
        }
      }
    }
  };
  if (nk) pool.run(run2);
  if (upd_out) std::memcpy(upd_out, ws.upd.data(), (size_t)NT);
  if (dist_out) std::memcpy(dist_out, ws.dist.data(), sizeof(float) * (size_t)NT);
}

// Event-driven stage-1 convolution: one pass over the input frame collects the non-zero entries
// (pixel, channel, count) of every band of 4 pixel rows (one band = the own pixels of one row of tokens) and the
// stage-1 sums (flags E, W and the counts of every rule); then every row of tokens adds count x weight column
// (Cout values) of each entry in its 7 x 7 window: the entries of its own band (kernel rows 3 to 6) and of the last
// 3 rows of the band above (kernel rows 0 to 2); an entry reaches the token of its column and, unless it is the
// first column of a token, the token to its right. Then the LayerNorm at the tokens with W; every other token gets
// the LayerNorm bias (= the LayerNorm of a zero convolution output). The entries are added in a fixed order (band
// above, then own band; channel, row, column), so the result does not depend on the number of threads; the order
// differs from the dense convolution (sums rounded differently). Needs k = 7, stride = 4, padding = 3.
struct EvEntry {
  int32_t x;
  int16_t dy, c;
  float v;
};
struct EventWs {
  std::vector<std::vector<EvEntry>> bands;
  std::vector<std::vector<float>> tls;
};

void event_conv_forward(const float* x, int B, int Cin, int H, int W, const float* w_t, int Cout, const float* lnw,
                        const float* lnb, float eps, float thr, float* y, uint8_t* w1, S1Sums& S, EventWs& ws,
                        const Pool& pool, int64_t* n_entries) {
  if (H % 4 || W % 4 || Cout % 16) throw std::runtime_error("EventConv: unsupported shape");
  const int Ht = H / 4, Wt = W / 4, K = 7;
  const int64_t nb = (int64_t)B * Ht;
  S.reset((size_t)nb * Wt);
  if ((int64_t)ws.bands.size() < nb) ws.bands.resize((size_t)nb);
  std::atomic<int64_t> cnt[2];
  cnt[0].store(0);
  cnt[1].store(0);
  // 1. scan: entries and sums, one band per work item
  auto run1 = [&](int) {
    for (int64_t bt; (bt = cnt[0].fetch_add(1)) < nb;) {
      const int b = (int)(bt / Ht), ti = (int)(bt % Ht);
      std::vector<EvEntry>& ent = ws.bands[(size_t)bt];
      ent.clear();
      float* full = S.full.data() + bt * Wt;
      float* lr = S.lr.data() + bt * Wt;
      float* lc = S.lc.data() + bt * Wt;
      float* cor = S.cor.data() + bt * Wt;
      for (int c = 0; c < Cin; ++c)
        for (int dy = 0; dy < 4; ++dy) {
          const float* row = x + (((size_t)b * Cin + c) * H + (size_t)ti * 4 + dy) * W;
          for (int q = 0; q < W / 4; ++q) {
            v4i bits;
            std::memcpy(&bits, row + 4 * q, sizeof bits);
            bits &= 0x7fffffff;
            if ((bits[0] | bits[1] | bits[2] | bits[3]) == 0) continue;
            for (int r = 0; r < 4; ++r) {
              const float v = row[4 * q + r];
              if (v == 0.f) continue;
              const float a = std::fabs(v);
              ent.push_back(EvEntry{4 * q + r, (int16_t)dy, (int16_t)c, v});
              full[q] += a;
              if (r >= 1) lc[q] += a;
              if (dy >= 1) {
                lr[q] += a;
                if (r >= 1) cor[q] += a;
              }
            }
          }
        }
    }
  };
  pool.run(run1);
  // 2. flag W (needed by the LayerNorm step)
  for (int b = 0; b < B; ++b)
    for (int i = 0; i < Ht; ++i)
      for (int j = 0; j < Wt; ++j) {
        const int64_t t = ((int64_t)b * Ht + i) * Wt + j;
        float s = S.full[t];
        if (i > 0) s += S.lr[t - Wt];
        if (j > 0) s += S.lc[t - 1];
        if (i > 0 && j > 0) s += S.cor[t - Wt - 1];
        w1[t] = (uint8_t)(s >= thr);
      }
  if (n_entries) {
    int64_t n = 0;
    for (int64_t bt = 0; bt < nb; ++bt) n += (int64_t)ws.bands[(size_t)bt].size();
    *n_entries = n;
  }
  // 3. accumulate per row of tokens, LayerNorm at W
  const int nt = std::max(1, pool.nslots);
  if ((int)ws.tls.size() < nt) ws.tls.resize(nt);
  for (int t = 0; t < nt; ++t)
    if (ws.tls[t].size() < (size_t)Wt * Cout) ws.tls[t].resize((size_t)Wt * Cout);
  auto run3 = [&](int slot) {
    float* acc = ws.tls[slot].data();
    for (int64_t bt; (bt = cnt[1].fetch_add(1)) < nb;) {
      const int ti = (int)(bt % Ht);
      std::memset(acc, 0, sizeof(float) * (size_t)Wt * Cout);
      auto add = [&](const EvEntry& en, int ky) {
        const int tj = en.x >> 2, rx = en.x & 3;
        const vf vv = bc(en.v);
        {
          const float* wr = w_t + ((size_t)(en.c * K + ky) * K + (rx + 3)) * Cout;
          float* a = acc + (size_t)tj * Cout;
          for (int o = 0; o < Cout; o += VL) st(a + o, ld(a + o) + vv * ld(wr + o));
        }
        if (rx >= 1 && tj + 1 < Wt) {
          const float* wr = w_t + ((size_t)(en.c * K + ky) * K + (rx - 1)) * Cout;
          float* a = acc + (size_t)(tj + 1) * Cout;
          for (int o = 0; o < Cout; o += VL) st(a + o, ld(a + o) + vv * ld(wr + o));
        }
      };
      if (ti > 0)
        for (const EvEntry& en : ws.bands[(size_t)bt - 1])
          if (en.dy >= 1) add(en, en.dy - 1);
      for (const EvEntry& en : ws.bands[(size_t)bt]) add(en, en.dy + 3);
      for (int tj = 0; tj < Wt; ++tj) {
        float* out = y + ((size_t)bt * Wt + tj) * Cout;
        if (w1[bt * Wt + tj]) layernorm_row(acc + (size_t)tj * Cout, out, Cout, lnw, lnb, eps);
        else std::memcpy(out, lnb, sizeof(float) * (size_t)Cout);
      }
    }
  };
  pool.run(run3);
}

// ------------------------------------------------------------------------------------------------ ORT glue ------

const char* kDomain = "rvt";

struct Config {
  int backend = BK_ORT;
  int nslots = 4;
  bool prof = false;
};

Config read_config(const OrtKernelInfo* info) {
  Config c;
  OrtKeyValuePairs* kv = nullptr;
  OrtStatus* s = Ort::GetApi().KernelInfo_GetConfigEntries(info, &kv);
  if (s) { Ort::GetApi().ReleaseStatus(s); return c; }
  if (!kv) return c;
  const char* v = Ort::GetApi().GetKeyValue(kv, "rvt.backend");
  if (v) {
    std::string b(v);
    if (b == "omp") c.backend = BK_OMP;
    else if (b == "serial") c.backend = BK_SERIAL;
    else c.backend = BK_ORT;
  }
  v = Ort::GetApi().GetKeyValue(kv, "rvt.threads");
  if (v) c.nslots = std::max(1, atoi(v));
  v = Ort::GetApi().GetKeyValue(kv, "rvt.profile");
  if (v) c.prof = atoi(v) != 0;
  Ort::GetApi().ReleaseKeyValuePairs(kv);
  return c;
}

std::string node_name(const OrtKernelInfo* info) {
  try {
    return Ort::ConstKernelInfo(info).GetNodeName();
  } catch (...) {
    return "?";
  }
}

OrtStatusPtr make_error(const char* msg) { return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION, msg); }

int64_t attr_i(const OrtKernelInfo* info, const char* name, int64_t def) {
  int64_t v = def;
  OrtStatus* s = Ort::GetApi().KernelInfoGetAttribute_int64(info, name, &v);
  if (s) { Ort::GetApi().ReleaseStatus(s); return def; }
  return v;
}
float attr_f(const OrtKernelInfo* info, const char* name, float def) {
  float v = def;
  OrtStatus* s = Ort::GetApi().KernelInfoGetAttribute_float(info, name, &v);
  if (s) { Ort::GetApi().ReleaseStatus(s); return def; }
  return v;
}

const float* fptr(Ort::KernelContext& ctx, size_t i) { return ctx.GetInput(i).GetTensorData<float>(); }

// ---- ActiveMasks
struct ActiveMasksKernel {
  int f, levels, all_active;
  float thr;
  Config cfg;
  std::string name;
  ActiveMasksKernel(const OrtKernelInfo* info) {
    f = (int)attr_i(info, "f", 4);
    levels = (int)attr_i(info, "levels", 4);
    all_active = (int)attr_i(info, "all_active", 0);
    thr = attr_f(info, "thr", 1.0f);
    cfg = read_config(info);
    name = node_name(info);
  }
  OrtStatusPtr ComputeV2(OrtKernelContext* context) {
    try {
      Ort::KernelContext ctx(context);
      PhaseTimer tm(cfg.prof);
      auto xin = ctx.GetInput(0);
      const auto shp = xin.GetTensorTypeAndShapeInfo().GetShape();
      if (shp.size() != 4) return make_error("ActiveMasks: x must be (B, C, H, W)");
      const int B = (int)shp[0], Cin = (int)shp[1], H = (int)shp[2], W = (int)shp[3];
      if (H % f || W % f) return make_error("ActiveMasks: H and W must be multiples of f");
      int h = H / f, w = W / f;
      std::vector<int64_t> dims = {B, h, w};
      uint8_t* m1 = ctx.GetOutput(0, dims).GetTensorMutableData<uint8_t>();
      Pool pool;
      pool.ctx = context;
      pool.backend = cfg.backend;
      pool.nslots = cfg.nslots;
      if (all_active) std::memset(m1, 1, (size_t)B * h * w);
      else active_mask_s1(xin.GetTensorData<float>(), B, Cin, H, W, f, thr, m1, pool);
      tm.mark(0);
      const uint8_t* prev = m1;
      for (int l = 1; l < levels; ++l) {
        if (h % 2 || w % 2) return make_error("ActiveMasks: odd size at a lower level");
        const int h2 = h / 2, w2 = w / 2;
        std::vector<int64_t> d2 = {B, h2, w2};
        uint8_t* m = ctx.GetOutput(l, d2).GetTensorMutableData<uint8_t>();
        for (int b = 0; b < B; ++b)
          for (int i = 0; i < h2; ++i)
            for (int j = 0; j < w2; ++j) {
              const uint8_t* p = prev + ((size_t)b * h + 2 * i) * w + 2 * j;
              m[((size_t)b * h2 + i) * w2 + j] = (uint8_t)((p[0] | p[1] | p[w] | p[w + 1]) != 0);
            }
        prev = m;
        h = h2;
        w = w2;
      }
      tm.mark(1);
      tm.commit(name);
      return nullptr;
    } catch (const std::exception& e) {
      return make_error(e.what());
    }
  }
};

struct ActiveMasksOp : Ort::CustomOpBase<ActiveMasksOp, ActiveMasksKernel, true> {
  OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo* info, void** k) const {
    try { *k = new ActiveMasksKernel(info); return nullptr; } catch (const std::exception& e) { return make_error(e.what()); }
  }
  const char* GetName() const { return "ActiveMasks"; }
  size_t GetInputTypeCount() const { return 1; }
  ONNXTensorElementDataType GetInputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
  size_t GetOutputTypeCount() const { return 4; }
  ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8; }
  OrtCustomOpInputOutputCharacteristic GetOutputCharacteristic(size_t i) const {
    return i == 0 ? OrtCustomOpInputOutputCharacteristic::INPUT_OUTPUT_REQUIRED
                  : OrtCustomOpInputOutputCharacteristic::INPUT_OUTPUT_OPTIONAL;
  }
};

// ---- RaggedBlock
struct RaggedBlockKernel {
  int window, ph, pw, heads, mode, has_ln1, has_g1, has_g2;
  float eps1, eps2;
  Config cfg;
  std::string name;
  Workspace ws;
  RaggedBlockKernel(const OrtKernelInfo* info) {
    window = (int)attr_i(info, "window", 1);
    ph = (int)attr_i(info, "ph", 8);
    pw = (int)attr_i(info, "pw", 10);
    heads = (int)attr_i(info, "heads", 1);
    mode = (int)attr_i(info, "mode", 1);
    has_ln1 = (int)attr_i(info, "has_ln1", 1);
    has_g1 = (int)attr_i(info, "has_g1", 1);
    has_g2 = (int)attr_i(info, "has_g2", 1);
    eps1 = attr_f(info, "eps1", 1e-5f);
    eps2 = attr_f(info, "eps2", 1e-5f);
    cfg = read_config(info);
    name = node_name(info);
  }
  OrtStatusPtr ComputeV2(OrtKernelContext* context) {
    try {
      Ort::KernelContext ctx(context);
      PhaseTimer tm(cfg.prof);
      auto xin = ctx.GetInput(0);
      const auto shp = xin.GetTensorTypeAndShapeInfo().GetShape();
      if (shp.size() != 4) return make_error("RaggedBlock: x must be (B, H, W, C)");
      const int B = (int)shp[0], H = (int)shp[1], W = (int)shp[2], C = (int)shp[3];
      auto min = ctx.GetInput(1);
      const auto mshp = min.GetTensorTypeAndShapeInfo().GetShape();
      if (mshp.size() != 3 || mshp[0] != B || mshp[1] != H || mshp[2] != W)
        return make_error("RaggedBlock: mask must be (B, H, W)");
      const auto w1shape = ctx.GetInput(11).GetTensorTypeAndShapeInfo().GetShape();
      LayerW L;
      L.C = C;
      L.heads = heads;
      L.dh = C / heads;
      L.hidden = (int)w1shape[1];
      L.window = window;
      L.ph = ph;
      L.pw = pw;
      L.ln1_w = has_ln1 ? fptr(ctx, 2) : nullptr;
      L.ln1_b = has_ln1 ? fptr(ctx, 3) : nullptr;
      L.ln1_eps = eps1;
      L.wqkv_t = fptr(ctx, 4);
      L.bqkv = fptr(ctx, 5);
      L.wproj_t = fptr(ctx, 6);
      L.bproj = fptr(ctx, 7);
      L.g1 = has_g1 ? fptr(ctx, 8) : nullptr;
      L.ln2_w = fptr(ctx, 9);
      L.ln2_b = fptr(ctx, 10);
      L.ln2_eps = eps2;
      L.w1_t = fptr(ctx, 11);
      L.b1 = fptr(ctx, 12);
      L.w2_t = fptr(ctx, 13);
      L.b2 = fptr(ctx, 14);
      L.g2 = has_g2 ? fptr(ctx, 15) : nullptr;
      float* out = ctx.GetOutput(0, shp).GetTensorMutableData<float>();
      int64_t stats[4] = {0, 0, 0, 0};
      Pool pool;
      pool.ctx = context;
      pool.backend = cfg.backend;
      pool.nslots = cfg.nslots;
      block_forward(L, xin.GetTensorData<float>(), out, min.GetTensorData<uint8_t>(), B, H, W, mode, pool, ws, stats, tm);
      if (ctx.GetOutputCount() > 1) {
        std::vector<int64_t> d = {4};
        auto so = ctx.GetOutput(1, d);
        if (so) std::memcpy(so.GetTensorMutableData<int64_t>(), stats, sizeof stats);
      }
      tm.commit(name);
      return nullptr;
    } catch (const std::exception& e) {
      return make_error(e.what());
    }
  }
};

struct RaggedBlockOp : Ort::CustomOpBase<RaggedBlockOp, RaggedBlockKernel, true> {
  OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo* info, void** k) const {
    try { *k = new RaggedBlockKernel(info); return nullptr; } catch (const std::exception& e) { return make_error(e.what()); }
  }
  const char* GetName() const { return "RaggedBlock"; }
  size_t GetInputTypeCount() const { return 16; }
  ONNXTensorElementDataType GetInputType(size_t i) const {
    return i == 1 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  }
  size_t GetOutputTypeCount() const { return 2; }
  ONNXTensorElementDataType GetOutputType(size_t i) const {
    return i == 0 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT : ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  }
  OrtCustomOpInputOutputCharacteristic GetOutputCharacteristic(size_t i) const {
    return i == 0 ? OrtCustomOpInputOutputCharacteristic::INPUT_OUTPUT_REQUIRED
                  : OrtCustomOpInputOutputCharacteristic::INPUT_OUTPUT_OPTIONAL;
  }
};

// ---- RaggedIndex
struct RaggedIndexKernel {
  int window, ph, pw;
  Config cfg;
  std::string name;
  std::vector<int32_t> pos, off;
  RaggedIndexKernel(const OrtKernelInfo* info) {
    window = (int)attr_i(info, "window", 1);
    ph = (int)attr_i(info, "ph", 8);
    pw = (int)attr_i(info, "pw", 10);
    cfg = read_config(info);
    name = node_name(info);
  }
  OrtStatusPtr ComputeV2(OrtKernelContext* context) {
    try {
      Ort::KernelContext ctx(context);
      PhaseTimer tm(cfg.prof);
      auto min = ctx.GetInput(0);
      const auto shp = min.GetTensorTypeAndShapeInfo().GetShape();
      if (shp.size() != 3) return make_error("RaggedIndex: mask must be (B, H, W)");
      const int B = (int)shp[0], H = (int)shp[1], W = (int)shp[2];
      if (H % ph || W % pw) return make_error("RaggedIndex: H, W must be multiples of the partition size");
      const int n = build_lists(min.GetTensorData<uint8_t>(), B, H, W, window, ph, pw, pos, off, nullptr);
      std::vector<int64_t> d0 = {n};
      int64_t* po = ctx.GetOutput(0, d0).GetTensorMutableData<int64_t>();
      for (int i = 0; i < n; ++i) po[i] = pos[i];
      std::vector<int64_t> d1 = {(int64_t)off.size()};
      int64_t* oo = ctx.GetOutput(1, d1).GetTensorMutableData<int64_t>();
      for (size_t i = 0; i < off.size(); ++i) oo[i] = off[i];
      tm.mark(0);
      tm.commit(name);
      return nullptr;
    } catch (const std::exception& e) {
      return make_error(e.what());
    }
  }
};

struct RaggedIndexOp : Ort::CustomOpBase<RaggedIndexOp, RaggedIndexKernel, true> {
  OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo* info, void** k) const {
    try { *k = new RaggedIndexKernel(info); return nullptr; } catch (const std::exception& e) { return make_error(e.what()); }
  }
  const char* GetName() const { return "RaggedIndex"; }
  size_t GetInputTypeCount() const { return 1; }
  ONNXTensorElementDataType GetInputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8; }
  size_t GetOutputTypeCount() const { return 2; }
  ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64; }
};

// ---- RaggedAttention
struct RaggedAttentionKernel {
  int heads, T;
  Config cfg;
  std::string name;
  Workspace ws;
  std::vector<int32_t> off32;
  RaggedAttentionKernel(const OrtKernelInfo* info) {
    heads = (int)attr_i(info, "heads", 1);
    T = (int)attr_i(info, "T", 80);
    cfg = read_config(info);
    name = node_name(info);
  }
  OrtStatusPtr ComputeV2(OrtKernelContext* context) {
    try {
      Ort::KernelContext ctx(context);
      PhaseTimer tm(cfg.prof);
      auto qin = ctx.GetInput(0);
      const auto shp = qin.GetTensorTypeAndShapeInfo().GetShape();
      if (shp.size() != 2 || shp[1] % 3) return make_error("RaggedAttention: qkv must be (n, 3C)");
      const int n = (int)shp[0], C = (int)(shp[1] / 3);
      if (C % heads || (C / heads) % 16) return make_error("RaggedAttention: bad head size");
      auto oin = ctx.GetInput(1);
      const int64_t nof = oin.GetTensorTypeAndShapeInfo().GetElementCount();
      const int64_t* o64 = oin.GetTensorData<int64_t>();
      off32.resize((size_t)nof);
      for (int64_t i = 0; i < nof; ++i) off32[i] = (int32_t)o64[i];
      if (nof < 1 || off32.back() != n) return make_error("RaggedAttention: offsets do not match qkv");
      std::vector<int64_t> d = {n, C};
      float* att = ctx.GetOutput(0, d).GetTensorMutableData<float>();
      Pool pool;
      pool.ctx = context;
      pool.backend = cfg.backend;
      pool.nslots = cfg.nslots;
      attention_forward(qin.GetTensorData<float>(), off32.data(), (int)nof - 1, n, C, heads, T, att, pool, ws);
      tm.mark(0);
      tm.commit(name);
      return nullptr;
    } catch (const std::exception& e) {
      return make_error(e.what());
    }
  }
};

struct RaggedAttentionOp : Ort::CustomOpBase<RaggedAttentionOp, RaggedAttentionKernel, true> {
  OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo* info, void** k) const {
    try { *k = new RaggedAttentionKernel(info); return nullptr; } catch (const std::exception& e) { return make_error(e.what()); }
  }
  const char* GetName() const { return "RaggedAttention"; }
  size_t GetInputTypeCount() const { return 2; }
  ONNXTensorElementDataType GetInputType(size_t i) const {
    return i == 0 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT : ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  }
  size_t GetOutputTypeCount() const { return 1; }
  ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
};

// ---- SparseLSTM
struct SparseLSTMKernel {
  Config cfg;
  std::string name;
  LstmWs ws;
  SparseLSTMKernel(const OrtKernelInfo* info) {
    cfg = read_config(info);
    name = node_name(info);
  }
  OrtStatusPtr ComputeV2(OrtKernelContext* context) {
    try {
      Ort::KernelContext ctx(context);
      PhaseTimer tm(cfg.prof);
      auto xin = ctx.GetInput(0);
      const auto xs = xin.GetTensorTypeAndShapeInfo().GetShape();
      if (xs.size() != 4) return make_error("SparseLSTM: x must be (B, H, W, C)");
      const int B = (int)xs[0], H = (int)xs[1], W = (int)xs[2], C = (int)xs[3];
      auto hin = ctx.GetInput(1), cin = ctx.GetInput(2), min = ctx.GetInput(3);
      const auto hs = hin.GetTensorTypeAndShapeInfo().GetShape();
      if (hs.size() != 4 || hs[0] != B || hs[1] != C || hs[2] != H || hs[3] != W)
        return make_error("SparseLSTM: h must be (B, C, H, W)");
      const auto ws_shape = ctx.GetInput(4).GetTensorTypeAndShapeInfo().GetShape();
      if (ws_shape.size() != 2 || ws_shape[0] != 2 * C || ws_shape[1] != 4 * C)
        return make_error("SparseLSTM: w_t must be (2C, 4C)");
      float* ho = ctx.GetOutput(0, hs).GetTensorMutableData<float>();
      float* co = ctx.GetOutput(1, hs).GetTensorMutableData<float>();
      Pool pool;
      pool.ctx = context;
      pool.backend = cfg.backend;
      pool.nslots = cfg.nslots;
      lstm_forward(xin.GetTensorData<float>(), hin.GetTensorData<float>(), cin.GetTensorData<float>(),
                   min.GetTensorData<uint8_t>(), B, H, W, C, fptr(ctx, 4), fptr(ctx, 5), ho, co, pool, ws);
      tm.mark(0);
      tm.commit(name);
      return nullptr;
    } catch (const std::exception& e) {
      return make_error(e.what());
    }
  }
};

struct SparseLSTMOp : Ort::CustomOpBase<SparseLSTMOp, SparseLSTMKernel, true> {
  OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo* info, void** k) const {
    try { *k = new SparseLSTMKernel(info); return nullptr; } catch (const std::exception& e) { return make_error(e.what()); }
  }
  const char* GetName() const { return "SparseLSTM"; }
  size_t GetInputTypeCount() const { return 6; }
  ONNXTensorElementDataType GetInputType(size_t i) const {
    return i == 3 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  }
  size_t GetOutputTypeCount() const { return 2; }
  ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
};

// ---- SparseDown
struct SparseDownKernel {
  int k, stride, pad, fill_bias;
  float eps;
  Config cfg;
  std::string name;
  DownWs ws;
  SparseDownKernel(const OrtKernelInfo* info) {
    fill_bias = (int)attr_i(info, "fill_bias", 0);
    k = (int)attr_i(info, "k", 3);
    stride = (int)attr_i(info, "stride", 2);
    pad = (int)attr_i(info, "pad", 1);
    eps = attr_f(info, "eps", 1e-5f);
    cfg = read_config(info);
    name = node_name(info);
  }
  OrtStatusPtr ComputeV2(OrtKernelContext* context) {
    try {
      Ort::KernelContext ctx(context);
      PhaseTimer tm(cfg.prof);
      auto xin = ctx.GetInput(0), min = ctx.GetInput(1);
      const auto xs = xin.GetTensorTypeAndShapeInfo().GetShape();
      const auto ms_ = min.GetTensorTypeAndShapeInfo().GetShape();
      const auto wsh = ctx.GetInput(2).GetTensorTypeAndShapeInfo().GetShape();
      if (xs.size() != 4 || ms_.size() != 3 || wsh.size() != 2) return make_error("SparseDown: bad ranks");
      const int B = (int)xs[0], Cin = (int)xs[1], H = (int)xs[2], W = (int)xs[3];
      const int Ho = (int)ms_[1], Wo = (int)ms_[2], Cout = (int)wsh[1];
      if (wsh[0] != (int64_t)Cin * k * k || ms_[0] != B) return make_error("SparseDown: shapes do not match");
      if ((H + 2 * pad - k) / stride + 1 != Ho || (W + 2 * pad - k) / stride + 1 != Wo)
        return make_error("SparseDown: mask size does not match the convolution");
      std::vector<int64_t> d = {B, Ho, Wo, Cout};
      float* y = ctx.GetOutput(0, d).GetTensorMutableData<float>();
      Pool pool;
      pool.ctx = context;
      pool.backend = cfg.backend;
      pool.nslots = cfg.nslots;
      down_forward(xin.GetTensorData<float>(), B, Cin, H, W, min.GetTensorData<uint8_t>(), Ho, Wo, k, stride, pad,
                   fptr(ctx, 2), Cout, fptr(ctx, 3), fptr(ctx, 4), eps, y, pool, ws, fill_bias);
      tm.mark(0);
      tm.commit(name);
      return nullptr;
    } catch (const std::exception& e) {
      return make_error(e.what());
    }
  }
};

struct SparseDownOp : Ort::CustomOpBase<SparseDownOp, SparseDownKernel, true> {
  OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo* info, void** kk) const {
    try { *kk = new SparseDownKernel(info); return nullptr; } catch (const std::exception& e) { return make_error(e.what()); }
  }
  const char* GetName() const { return "SparseDown"; }
  size_t GetInputTypeCount() const { return 5; }
  ONNXTensorElementDataType GetInputType(size_t i) const {
    return i == 1 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  }
  size_t GetOutputTypeCount() const { return 1; }
  ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
};

// ---- PatchGather: the k x k input patches of the active output tokens (im2col of the active rows)
struct PatchGatherKernel {
  int k, stride, pad;
  Config cfg;
  std::string name;
  std::vector<int32_t> pos;
  PatchGatherKernel(const OrtKernelInfo* info) {
    k = (int)attr_i(info, "k", 3);
    stride = (int)attr_i(info, "stride", 2);
    pad = (int)attr_i(info, "pad", 1);
    cfg = read_config(info);
    name = node_name(info);
  }
  OrtStatusPtr ComputeV2(OrtKernelContext* context) {
    try {
      Ort::KernelContext ctx(context);
      PhaseTimer tm(cfg.prof);
      auto xin = ctx.GetInput(0), min = ctx.GetInput(1);
      const auto xs = xin.GetTensorTypeAndShapeInfo().GetShape();
      const auto ms_ = min.GetTensorTypeAndShapeInfo().GetShape();
      if (xs.size() != 4 || ms_.size() != 3) return make_error("PatchGather: bad ranks");
      const int B = (int)xs[0], Cin = (int)xs[1], H = (int)xs[2], W = (int)xs[3];
      const int Ho = (int)ms_[1], Wo = (int)ms_[2];
      if (ms_[0] != B) return make_error("PatchGather: batch sizes do not match");
      if ((H + 2 * pad - k) / stride + 1 != Ho || (W + 2 * pad - k) / stride + 1 != Wo)
        return make_error("PatchGather: mask size does not match the convolution");
      const int K = Cin * k * k;
      const int64_t HWo = (int64_t)Ho * Wo, NT = (int64_t)B * HWo;
      const uint8_t* mask = min.GetTensorData<uint8_t>();
      pos.resize((size_t)NT);
      int nk = 0;
      for (int64_t i = 0; i < NT; ++i)
        if (mask[i]) pos[nk++] = (int32_t)i;
      std::vector<int64_t> d0 = {nk, K};
      float* rows = ctx.GetOutput(0, d0).GetTensorMutableData<float>();
      std::vector<int64_t> d1 = {nk};
      int64_t* po = ctx.GetOutput(1, d1).GetTensorMutableData<int64_t>();
      for (int i = 0; i < nk; ++i) po[i] = pos[i];
      tm.mark(0);
      const float* x = xin.GetTensorData<float>();
      Pool pool;
      pool.ctx = context;
      pool.backend = cfg.backend;
      pool.nslots = cfg.nslots;
      const int RC = 8;
      const int nch = (nk + RC - 1) / RC;
      std::atomic<int64_t> cnt(0);
      const int32_t* pp = pos.data();
      auto run = [&](int) {
        for (int64_t c; (c = cnt.fetch_add(1)) < nch;) {
          const int r0 = (int)c * RC, r1 = std::min(nk, r0 + RC);
          for (int r = r0; r < r1; ++r) {
            const int64_t t = pp[r], b = t / HWo, p = t % HWo;
            const int oy = (int)(p / Wo), ox = (int)(p % Wo);
            float* row = rows + (size_t)r * K;
            for (int ci = 0; ci < Cin; ++ci) {
              const float* xc = x + ((int64_t)b * Cin + ci) * H * W;
              for (int ky = 0; ky < k; ++ky) {
                const int iy = oy * stride - pad + ky;
                float* dst = row + ((size_t)ci * k + ky) * k;
                if (iy < 0 || iy >= H) {
                  for (int kx = 0; kx < k; ++kx) dst[kx] = 0.f;
                  continue;
                }
                const float* src = xc + (int64_t)iy * W;
                for (int kx = 0; kx < k; ++kx) {
                  const int ix = ox * stride - pad + kx;
                  dst[kx] = (ix >= 0 && ix < W) ? src[ix] : 0.f;
                }
              }
            }
          }
        }
      };
      if (nch) pool.run(run);
      tm.mark(1);
      tm.commit(name);
      return nullptr;
    } catch (const std::exception& e) {
      return make_error(e.what());
    }
  }
};

struct PatchGatherOp : Ort::CustomOpBase<PatchGatherOp, PatchGatherKernel, true> {
  OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo* info, void** kk) const {
    try { *kk = new PatchGatherKernel(info); return nullptr; } catch (const std::exception& e) { return make_error(e.what()); }
  }
  const char* GetName() const { return "PatchGather"; }
  size_t GetInputTypeCount() const { return 2; }
  ONNXTensorElementDataType GetInputType(size_t i) const {
    return i == 1 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  }
  size_t GetOutputTypeCount() const { return 2; }
  ONNXTensorElementDataType GetOutputType(size_t i) const {
    return i == 0 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT : ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  }
};

// ---- StageMasks: masks of the 4 stages and the stage-1 window flag W, one pass over the input
struct StageMasksKernel {
  int rule, all_active;
  int64_t num, den;
  float thr;
  Config cfg;
  std::string name;
  S1Sums S;
  StageMasksKernel(const OrtKernelInfo* info) {
    rule = (int)attr_i(info, "rule", 0);
    num = attr_i(info, "num", 1);
    den = attr_i(info, "den", 1);
    all_active = (int)attr_i(info, "all_active", 0);
    thr = attr_f(info, "thr", 1.0f);
    cfg = read_config(info);
    name = node_name(info);
    if (rule < 0 || rule > 2 || num < 1 || den < 1 || num > den) throw std::runtime_error("StageMasks: bad rule");
  }
  OrtStatusPtr ComputeV2(OrtKernelContext* context) {
    try {
      Ort::KernelContext ctx(context);
      PhaseTimer tm(cfg.prof);
      auto xin = ctx.GetInput(0);
      const auto shp = xin.GetTensorTypeAndShapeInfo().GetShape();
      if (shp.size() != 4) return make_error("StageMasks: x must be (B, C, H, W)");
      const int B = (int)shp[0], Cin = (int)shp[1], H = (int)shp[2], W = (int)shp[3];
      if (H % 32 || W % 32) return make_error("StageMasks: H and W must be multiples of 32");
      const int Ht = H / 4, Wt = W / 4;
      uint8_t* m[4];
      for (int l = 0; l < 4; ++l) {
        std::vector<int64_t> d = {B, Ht >> l, Wt >> l};
        m[l] = ctx.GetOutput(l, d).GetTensorMutableData<uint8_t>();
      }
      std::vector<int64_t> dw = {B, Ht, Wt};
      uint8_t* w1 = ctx.GetOutput(4, dw).GetTensorMutableData<uint8_t>();
      Pool pool;
      pool.ctx = context;
      pool.backend = cfg.backend;
      pool.nslots = cfg.nslots;
      if (!all_active) s1_sums_dense(xin.GetTensorData<float>(), B, Cin, H, W, S, pool);
      tm.mark(0);
      compute_masks(S, B, Ht, Wt, rule, num, den, thr, all_active, m, w1);
      tm.mark(1);
      tm.commit(name);
      return nullptr;
    } catch (const std::exception& e) {
      return make_error(e.what());
    }
  }
};

struct StageMasksOp : Ort::CustomOpBase<StageMasksOp, StageMasksKernel, true> {
  OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo* info, void** k) const {
    try { *k = new StageMasksKernel(info); return nullptr; } catch (const std::exception& e) { return make_error(e.what()); }
  }
  const char* GetName() const { return "StageMasks"; }
  size_t GetInputTypeCount() const { return 1; }
  ONNXTensorElementDataType GetInputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
  size_t GetOutputTypeCount() const { return 5; }
  ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8; }
};

// ---- RestLSTM: the stage-1 LSTM under the stage-1 rule
struct RestLSTMKernel {
  float eps;
  Config cfg;
  std::string name;
  RestWs ws;
  RestLSTMKernel(const OrtKernelInfo* info) {
    eps = attr_f(info, "eps", 0.03f);
    cfg = read_config(info);
    name = node_name(info);
  }
  OrtStatusPtr ComputeV2(OrtKernelContext* context) {
    try {
      Ort::KernelContext ctx(context);
      PhaseTimer tm(cfg.prof);
      auto xin = ctx.GetInput(0);
      const auto xs = xin.GetTensorTypeAndShapeInfo().GetShape();
      if (xs.size() != 4) return make_error("RestLSTM: x must be (B, H, W, C)");
      const int B = (int)xs[0], H = (int)xs[1], W = (int)xs[2], C = (int)xs[3];
      auto hin = ctx.GetInput(1), cin = ctx.GetInput(2), ein = ctx.GetInput(3), win = ctx.GetInput(4);
      const auto hs = hin.GetTensorTypeAndShapeInfo().GetShape();
      if (hs.size() != 4 || hs[0] != B || hs[1] != C || hs[2] != H || hs[3] != W)
        return make_error("RestLSTM: h must be (B, C, H, W)");
      const auto es = ein.GetTensorTypeAndShapeInfo().GetShape();
      if (es.size() != 3 || es[0] != B || es[1] != H || es[2] != W) return make_error("RestLSTM: E must be (B, H, W)");
      if (ctx.GetInput(5).GetTensorTypeAndShapeInfo().GetElementCount() != (size_t)C ||
          ctx.GetInput(6).GetTensorTypeAndShapeInfo().GetElementCount() != (size_t)C)
        return make_error("RestLSTM: rest state must have C values");
      const auto ws_shape = ctx.GetInput(7).GetTensorTypeAndShapeInfo().GetShape();
      if (ws_shape.size() != 2 || ws_shape[0] != 2 * C || ws_shape[1] != 4 * C)
        return make_error("RestLSTM: w_t must be (2C, 4C)");
      float* ho = ctx.GetOutput(0, hs).GetTensorMutableData<float>();
      float* co = ctx.GetOutput(1, hs).GetTensorMutableData<float>();
      uint8_t* upd = nullptr;
      float* dist = nullptr;
      std::vector<int64_t> dm = {B, H, W};
      if (ctx.GetOutputCount() > 2) {
        auto u = ctx.GetOutput(2, dm);
        if (u) upd = u.GetTensorMutableData<uint8_t>();
      }
      if (ctx.GetOutputCount() > 3) {
        auto d = ctx.GetOutput(3, dm);
        if (d) dist = d.GetTensorMutableData<float>();
      }
      Pool pool;
      pool.ctx = context;
      pool.backend = cfg.backend;
      pool.nslots = cfg.nslots;
      rest_lstm_forward(xin.GetTensorData<float>(), hin.GetTensorData<float>(), cin.GetTensorData<float>(),
                        ein.GetTensorData<uint8_t>(), win.GetTensorData<uint8_t>(), fptr(ctx, 5), fptr(ctx, 6), eps,
                        B, H, W, C, fptr(ctx, 7), fptr(ctx, 8), ho, co, upd, dist, pool, ws);
      tm.mark(0);
      tm.commit(name);
      return nullptr;
    } catch (const std::exception& e) {
      return make_error(e.what());
    }
  }
};

struct RestLSTMOp : Ort::CustomOpBase<RestLSTMOp, RestLSTMKernel, true> {
  OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo* info, void** k) const {
    try { *k = new RestLSTMKernel(info); return nullptr; } catch (const std::exception& e) { return make_error(e.what()); }
  }
  const char* GetName() const { return "RestLSTM"; }
  size_t GetInputTypeCount() const { return 9; }
  ONNXTensorElementDataType GetInputType(size_t i) const {
    return (i == 3 || i == 4) ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  }
  size_t GetOutputTypeCount() const { return 4; }
  ONNXTensorElementDataType GetOutputType(size_t i) const {
    return i == 2 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  }
  OrtCustomOpInputOutputCharacteristic GetOutputCharacteristic(size_t i) const {
    return i < 2 ? OrtCustomOpInputOutputCharacteristic::INPUT_OUTPUT_REQUIRED
                 : OrtCustomOpInputOutputCharacteristic::INPUT_OUTPUT_OPTIONAL;
  }
};

// ---- EventConv: event-driven stage-1 convolution + LayerNorm at W, and the masks of the rule
struct EventConvKernel {
  int rule;
  int64_t num, den;
  float thr, eps;
  Config cfg;
  std::string name;
  S1Sums S;
  EventWs ws;
  EventConvKernel(const OrtKernelInfo* info) {
    rule = (int)attr_i(info, "rule", 0);
    num = attr_i(info, "num", 1);
    den = attr_i(info, "den", 1);
    thr = attr_f(info, "thr", 1.0f);
    eps = attr_f(info, "eps", 1e-5f);
    const int k = (int)attr_i(info, "k", 7), stride = (int)attr_i(info, "stride", 4), pad = (int)attr_i(info, "pad", 3);
    if (k != 7 || stride != 4 || pad != 3) throw std::runtime_error("EventConv: only kernel 7, stride 4, padding 3");
    if (rule < 0 || rule > 2 || num < 1 || den < 1 || num > den) throw std::runtime_error("EventConv: bad rule");
    cfg = read_config(info);
    name = node_name(info);
  }
  OrtStatusPtr ComputeV2(OrtKernelContext* context) {
    try {
      Ort::KernelContext ctx(context);
      PhaseTimer tm(cfg.prof);
      auto xin = ctx.GetInput(0);
      const auto shp = xin.GetTensorTypeAndShapeInfo().GetShape();
      const auto wsh = ctx.GetInput(1).GetTensorTypeAndShapeInfo().GetShape();
      if (shp.size() != 4 || wsh.size() != 2) return make_error("EventConv: bad ranks");
      const int B = (int)shp[0], Cin = (int)shp[1], H = (int)shp[2], W = (int)shp[3], Cout = (int)wsh[1];
      if (wsh[0] != (int64_t)Cin * 49) return make_error("EventConv: w_t must be (Cin 7 7, Cout)");
      if (H % 32 || W % 32) return make_error("EventConv: H and W must be multiples of 32");
      const int Ht = H / 4, Wt = W / 4;
      std::vector<int64_t> dy = {B, Ht, Wt, Cout};
      float* y = ctx.GetOutput(0, dy).GetTensorMutableData<float>();
      uint8_t* m[4];
      for (int l = 0; l < 4; ++l) {
        std::vector<int64_t> d = {B, Ht >> l, Wt >> l};
        m[l] = ctx.GetOutput(1 + l, d).GetTensorMutableData<uint8_t>();
      }
      std::vector<int64_t> dw = {B, Ht, Wt};
      uint8_t* w1 = ctx.GetOutput(5, dw).GetTensorMutableData<uint8_t>();
      Pool pool;
      pool.ctx = context;
      pool.backend = cfg.backend;
      pool.nslots = cfg.nslots;
      int64_t nent = 0;
      event_conv_forward(xin.GetTensorData<float>(), B, Cin, H, W, fptr(ctx, 1), Cout, fptr(ctx, 2), fptr(ctx, 3), eps,
                         thr, y, w1, S, ws, pool, &nent);
      tm.mark(0);
      compute_masks(S, B, Ht, Wt, rule, num, den, thr, 0, m, nullptr);
      tm.mark(1);
      tm.commit(name);
      return nullptr;
    } catch (const std::exception& e) {
      return make_error(e.what());
    }
  }
};

struct EventConvOp : Ort::CustomOpBase<EventConvOp, EventConvKernel, true> {
  OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo* info, void** k) const {
    try { *k = new EventConvKernel(info); return nullptr; } catch (const std::exception& e) { return make_error(e.what()); }
  }
  const char* GetName() const { return "EventConv"; }
  size_t GetInputTypeCount() const { return 4; }
  ONNXTensorElementDataType GetInputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
  size_t GetOutputTypeCount() const { return 6; }
  ONNXTensorElementDataType GetOutputType(size_t i) const {
    return i == 0 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  }
};

ActiveMasksOp g_masks_op;
StageMasksOp g_stage_masks_op;
RestLSTMOp g_rest_lstm_op;
EventConvOp g_event_conv_op;
RaggedBlockOp g_block_op;
RaggedIndexOp g_index_op;
RaggedAttentionOp g_attn_op;
SparseLSTMOp g_lstm_op;
SparseDownOp g_down_op;
PatchGatherOp g_gather_op;

}  // namespace

extern "C" {

// Called by ONNX Runtime when the library is registered.
__attribute__((visibility("default"))) OrtStatus* RegisterCustomOps(OrtSessionOptions* options,
                                                                     const OrtApiBase* api_base) {
  const OrtApi* api = api_base->GetApi(ORT_API_VERSION);
  if (!api) return nullptr;  // older runtime: cannot even create a status
  Ort::InitApi(api);
  OrtCustomOpDomain* domain = nullptr;
  if (OrtStatus* s = api->CreateCustomOpDomain(kDomain, &domain)) return s;
  for (OrtCustomOp* op : {static_cast<OrtCustomOp*>(&g_masks_op), static_cast<OrtCustomOp*>(&g_block_op),
                          static_cast<OrtCustomOp*>(&g_index_op), static_cast<OrtCustomOp*>(&g_attn_op),
                          static_cast<OrtCustomOp*>(&g_lstm_op), static_cast<OrtCustomOp*>(&g_down_op),
                          static_cast<OrtCustomOp*>(&g_stage_masks_op), static_cast<OrtCustomOp*>(&g_rest_lstm_op),
                          static_cast<OrtCustomOp*>(&g_event_conv_op),
                          static_cast<OrtCustomOp*>(&g_gather_op)})
    if (OrtStatus* s = api->CustomOpDomain_Add(domain, op)) return s;
  return api->AddCustomOpDomain(options, domain);
}

// Phase times of every node since the last call (seconds summed over calls; last value = calls), as text.
__attribute__((visibility("default"))) int rvt_profile_dump(char* buf, int len) {
  std::lock_guard<std::mutex> lk(g_prof_mu);
  std::string s;
  for (auto& kv : g_prof) {
    s += kv.first;
    for (double v : kv.second) { char t[64]; snprintf(t, sizeof t, " %.9g", v); s += t; }
    s += "\n";
  }
  g_prof.clear();
  const int n = (int)std::min<size_t>(s.size(), len > 0 ? (size_t)len - 1 : 0);
  if (len > 0) { std::memcpy(buf, s.data(), n); buf[n] = 0; }
  return (int)s.size();
}

__attribute__((visibility("default"))) int rvt_vector_width() { return VL; }

}  // extern "C"
