#include "norm.cuh"
#include "mmvq-gp100.cuh"
#include "mmvq-h1.cuh"
#include "mmvq.cuh"
#include "unary.cuh"
#include <cstdint>

static int norm_env_int(const char * name, const int def) {
    const char * e = getenv(name);
    return e ? atoi(e) : def;
}
static int rms_norm_bs_mode()    { static const int v = norm_env_int("GGML_CUDA_NORM_BS", -1);       return v; }
static int rms_norm_rows_mode()  { static const int v = norm_env_int("GGML_CUDA_NORM_ROWS", -1);     return v; }
static int rms_norm_rows_min()   { static const int v = norm_env_int("GGML_CUDA_NORM_ROWS_MIN", 1024); return v; }

// fitted vec config for n4 float4 per row: false if it does not fit 1024 threads x 4
static bool rms_norm_fit_cfg(const int n4, const int min_vpt, int & bs, int & vpt) {
    vpt = n4 <= 1024 ? 1 : (n4 <= 2048 ? 2 : 4);
    vpt = std::max(vpt, min_vpt);
    if (vpt > 4 || n4 > 4096) {
        return false;
    }
    bs = std::max(32, ((n4 + vpt - 1)/vpt + 31)/32*32);
    return bs <= 1024;
}

enum class norm_plan_kind { TABLE, FIT, ROWS };
struct norm_plan { norm_plan_kind kind; int bs, vpt, rows; };

// rows_ok: the warp-per-row kernel can take this launch (rms_norm only: no add, mul one row)
static norm_plan rms_norm_plan(const int n4, const int64_t nrows, const bool rows_ok) {
    norm_plan p = { norm_plan_kind::TABLE, 0, 0, 1 };
    const int mode  = rms_norm_bs_mode();
    const int rmode = rms_norm_rows_mode();
    if (n4 <= 64) {
        const int R = rmode >= 0 ? rmode : (nrows >= rms_norm_rows_min() ? 4 : 1);
        if (rows_ok && R > 1 && mode != 0) {
            p.kind = norm_plan_kind::ROWS; p.vpt = n4 <= 32 ? 1 : 2; p.rows = std::min(R, 32);
            return p;
        }
        if (mode <= 0) {
            return p;   // TABLE
        }
    } else if (mode == 0) {
        return p;
    }
    const int min_vpt = mode > 0 ? mode : (nrows >= 256 ? 2 : 1);
    if (!rms_norm_fit_cfg(n4, min_vpt, p.bs, p.vpt)) {
        p.kind = norm_plan_kind::TABLE;
        return p;
    }
    p.kind = norm_plan_kind::FIT;
    return p;
}

static bool rms_norm_vec_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_RMS_NORM_VEC"); return !(e && atoi(e) == 0); }();
    return on;
}

// silu(z) * (rms_norm(x) * w) for contiguous rows of ncols < 1024 (gated norm of the delta net output);
// same order of operations as rms_norm_f32<256, true> followed by the fused silu + mul.
// p100-series: sigmoid_gate = sigmoid(z) (qwen4exp's build_norm_gated); z may be strided (rows of x = [ne1, ne2, ne3] of z)
template <int block_size, bool sigmoid_gate>
static __global__ void rms_norm_mul_gated_f32(
        const float * x, const float * w, const float * z, float * dst, const int ncols, const float eps,
        const int z_ne1, const int z_ne2, const int64_t z_s1, const int64_t z_s2, const int64_t z_s3) {
    ggml_cuda_pdl_lc();
    const int64_t row = blockIdx.x;
    const int     tid = threadIdx.x;

    __shared__ float s_sum[32];

    const int64_t i1 = row % z_ne1;
    const int64_t i2 = (row / z_ne1) % z_ne2;
    const int64_t i3 = row / ((int64_t) z_ne1 * z_ne2);

    const float * xr = x   + row*ncols;
    const float * zr = z   + i1*z_s1 + i2*z_s2 + i3*z_s3;
    float       * dr = dst + row*ncols;

    ggml_cuda_pdl_sync();
    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = xr[col];
        tmp += xi * xi;
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    for (int col = tid; col < ncols; col += block_size) {
        const float g = sigmoid_gate ? ggml_cuda_op_sigmoid_single(zr[col]) : ggml_cuda_op_silu_single(zr[col]);
        dr[col] = g * (scale * xr[col] * w[col]);
    }
}

// p100-series (phase NBS): one warp per row, R rows per block (GGML_CUDA_GDN_NORM_ROWS = R; 0 = the 256-thread kernel above), the
// row in registers as float4 (read once). Same per-element arithmetic; the sum's order is the vec norm's, not the 256 block's.
template <int vpt, bool sigmoid_gate>
static __global__ void __launch_bounds__(1024) rms_norm_mul_gated_rows(
        const float * x, const float * w, const float * z, float * dst, const int ncols, const float eps,
        const int z_ne1, const int z_ne2, const int64_t z_s1, const int64_t z_s2, const int64_t z_s3, const int64_t nrows) {
    const int64_t row = (int64_t) blockIdx.x*blockDim.y + threadIdx.y;
    if (row >= nrows) {
        return;
    }
    const int     tid = threadIdx.x;
    const int64_t i1  = row % z_ne1;
    const int64_t i2  = (row / z_ne1) % z_ne2;
    const int64_t i3  = row / ((int64_t) z_ne1 * z_ne2);
    const float4 * x4 = (const float4 *) (x + row*ncols);
    const float4 * z4 = (const float4 *) (z + i1*z_s1 + i2*z_s2 + i3*z_s3);
    const float4 * w4 = (const float4 *) w;
    float4       * d4 = (float4 *) (dst + row*ncols);
    const int ncols4 = ncols / 4;
    float4 xs[vpt];
    float  tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*WARP_SIZE;
        if (i < ncols4) {
            xs[k] = x4[i];
            tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
        }
    }
    tmp = warp_reduce_sum(tmp);
    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);
    auto gate = [](const float v) { return sigmoid_gate ? ggml_cuda_op_sigmoid_single(v) : ggml_cuda_op_silu_single(v); };
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*WARP_SIZE;
        if (i < ncols4) {
            const float4 zv = z4[i];
            const float4 wv = w4[i];
            d4[i] = make_float4(gate(zv.x) * (scale * xs[k].x * wv.x), gate(zv.y) * (scale * xs[k].y * wv.y),
                                gate(zv.z) * (scale * xs[k].z * wv.z), gate(zv.w) * (scale * xs[k].w * wv.w));
        }
    }
}

void ggml_cuda_op_rms_norm_mul_gated(ggml_backend_cuda_context & ctx, const ggml_tensor * rms_norm, const ggml_tensor * w,
                                     const ggml_tensor * z, ggml_tensor * dst, bool sigmoid_gate) {
    const ggml_tensor * x = rms_norm->src[0];
    const int ncols = x->ne[0];
    GGML_ASSERT(ncols < 1024 && ggml_is_contiguous(x) && z->nb[0] == sizeof(float) && ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(x, z) && ggml_are_same_shape(x, dst) && ggml_nelements(w) == ncols);

    float eps;
    memcpy(&eps, rms_norm->op_params, sizeof(float));

    const int64_t zs1 = z->nb[1] / sizeof(float), zs2 = z->nb[2] / sizeof(float), zs3 = z->nb[3] / sizeof(float);
    // GDN gated norm, one warp per row (phase NBS: prompt -83 %, decode -6..-11 % vs the 256-thread kernel); 0 = the old kernel
    static const int rows_r = norm_env_int("GGML_CUDA_GDN_NORM_ROWS", 4);
    auto al = [](const void * p) { return ((uintptr_t) p % 16) == 0; };
    if (rows_r > 0 && ncols % 4 == 0 && ncols <= 256 && al(x->data) && al(z->data) && al(w->data) && al(dst->data) &&
            zs1 % 4 == 0 && zs2 % 4 == 0 && zs3 % 4 == 0) {
        const int     R     = std::min(rows_r, 32);
        const int64_t nrows = ggml_nrows(x);
        const dim3 grid((unsigned) ((nrows + R - 1)/R)), block(WARP_SIZE, R);
        auto go = [&](auto vpt_tag, auto sg_tag) {
            rms_norm_mul_gated_rows<decltype(vpt_tag)::value, decltype(sg_tag)::value><<<grid, block, 0, ctx.stream()>>>(
                (const float *) x->data, (const float *) w->data, (const float *) z->data, (float *) dst->data, ncols, eps,
                (int) z->ne[1], (int) z->ne[2], zs1, zs2, zs3, nrows);
        };
        if (ncols <= 128) {
            sigmoid_gate ? go(std::integral_constant<int, 1>{}, std::true_type{}) : go(std::integral_constant<int, 1>{}, std::false_type{});
        } else {
            sigmoid_gate ? go(std::integral_constant<int, 2>{}, std::true_type{}) : go(std::integral_constant<int, 2>{}, std::false_type{});
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const ggml_cuda_kernel_launch_params launch_params = { dim3(ggml_nrows(x)), dim3(256), 0, ctx.stream() };
    if (sigmoid_gate) {
        ggml_cuda_kernel_launch(rms_norm_mul_gated_f32<256, true>, launch_params,
            (const float *) x->data, (const float *) w->data, (const float *) z->data, (float *) dst->data, ncols, eps,
            (int) z->ne[1], (int) z->ne[2], zs1, zs2, zs3);
    } else {
        ggml_cuda_kernel_launch(rms_norm_mul_gated_f32<256, false>, launch_params,
            (const float *) x->data, (const float *) w->data, (const float *) z->data, (float *) dst->data, ncols, eps,
            (int) z->ne[1], (int) z->ne[2], zs1, zs2, zs3);
    }
}


// p100-series (after Kmic-68's add_rms_norm_mul_f32): residual ADD -> RMS_NORM -> MUL(w), one block per row. The sum is written out
// (it is the next residual) and kept in registers for the norm. Every value is computed by exactly the operations of the unfused ADD
// kernel (a + b) and rms_norm_f32<1024, true>'s register path (same accumulation order, reduction, scale and multiply), so the
// results are bit-identical; saves the ADD launch and one read of the row. GGML_CUDA_FUSE_ADD_NORM=0 disables.
// GATED (the shared-expert tail, ggml_cuda_shexp_gate): x = (a + b*sigmoid(g[row])) + c. __fmul_rn keeps the product its own
// rounding (the unfused MUL stores it) -- nvcc would otherwise contract it into the add as an FMA.
static __device__ __forceinline__ float shexp_gate_x(const float a, const float s, const float sig, const float r) {
    return (a + __fmul_rn(s, sig)) + r;
}

template <int block_size, bool GATED = false>
static __global__ void __launch_bounds__(block_size) add_rms_norm_mul_f32(const float * a, const float * b, float * sum_out,
        const float * mul, float * dst, const int ncols, const int64_t sa, const int64_t sb, const int64_t ss, const int64_t sd,
        const float eps, const float * c = nullptr, const float * g = nullptr, const int64_t sc = 0, const int64_t sg = 0) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    a += row*sa; b += row*sb; sum_out += row*ss; dst += row*sd;
    float sig = 0.0f;
    if constexpr (GATED) {
        c  += row*sc;
        sig = ggml_cuda_op_sigmoid_single(g[row*sg]);
    }

    constexpr int max_regs = 8;
    __shared__ float s_sum[32];

    float xv[max_regs];
    float tmp = 0.0f;
#pragma unroll
    for (int u = 0; u < max_regs; ++u) {
        const int col = tid + u*block_size;
        if constexpr (GATED) {
            xv[u] = col < ncols ? shexp_gate_x(a[col], b[col], sig, c[col]) : 0.0f;
        } else {
            xv[u] = col < ncols ? a[col] + b[col] : 0.0f;
        }
        tmp += xv[u] * xv[u];
    }
#pragma unroll
    for (int u = 0; u < max_regs; ++u) {
        const int col = tid + u*block_size;
        if (col < ncols) {
            sum_out[col] = xv[u];
        }
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

#pragma unroll
    for (int u = 0; u < max_regs; ++u) {
        const int col = tid + u*block_size;
        if (col < ncols) {
            dst[col] = scale * xv[u] * mul[col];
        }
    }
}

// float4 form of add_rms_norm_mul_f32 (residual ADD or GATED shared-expert tail -> RMS_NORM -> MUL(w)), for when the unfused norm
// would take rms_norm_f32's vec path (#29720 port): same block size and float4-per-thread choice by n4, the same per-thread sum
// expression and block reduction, so fused == unfused bit for bit again (the scalar kernel above matches the scalar norm path).
template <int block_size, int vpt, bool GATED>
static __global__ void __launch_bounds__(block_size > 0 ? block_size : 1024) add_rms_norm_mul_vec(const float * a, const float * b, float * sum_out,
        const float * mul, float * dst, const int ncols, const int64_t sa, const int64_t sb, const int64_t ss, const int64_t sd,
        const float eps, const float * c, const float * g, const int64_t sc, const int64_t sg) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float4 * a4 = (const float4 *) (a + row*sa);
    const float4 * b4 = (const float4 *) (b + row*sb);
    float4       * o4 = (float4 *) (sum_out + row*ss);
    float4       * d4 = (float4 *) (dst + row*sd);
    const float4 * m4 = (const float4 *) mul;
    const float4 * c4 = nullptr;
    float sig = 0.0f;
    if constexpr (GATED) {
        c4  = (const float4 *) (c + row*sc);
        sig = ggml_cuda_op_sigmoid_single(g[row*sg]);
    }
    __shared__ float s_sum[32];
    const int ncols4 = ncols / 4;
    const int bsz = block_size > 0 ? block_size : (int) blockDim.x;
    float4 xs[vpt];
    float  tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*bsz;
        if (i < ncols4) {
            const float4 av = a4[i];
            const float4 bv = b4[i];
            if constexpr (GATED) {
                const float4 cv = c4[i];
                xs[k] = make_float4(shexp_gate_x(av.x, bv.x, sig, cv.x), shexp_gate_x(av.y, bv.y, sig, cv.y),
                                    shexp_gate_x(av.z, bv.z, sig, cv.z), shexp_gate_x(av.w, bv.w, sig, cv.w));
            } else {
                xs[k] = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
            }
            o4[i] = xs[k];
            tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*bsz;
        if (i < ncols4) {
            float4 r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
            const float4 m = m4[i];
            r.x *= m.x; r.y *= m.y; r.z *= m.z; r.w *= m.w;
            d4[i] = r;
        }
    }
}

// false: vec off (GGML_CUDA_RMS_NORM_VEC=0) or shapes / alignment do not allow it -> the scalar kernel
template <bool GATED>
static bool add_rms_norm_mul_try_vec(cudaStream_t stream, const int nrows, const float * a, const float * b, float * sum_out,
        const float * mul, float * dst, const int ncols, const int64_t sa, const int64_t sb, const int64_t ss, const int64_t sd,
        const float eps, const float * c = nullptr, const float * g = nullptr, const int64_t sc = 0, const int64_t sg = 0) {
    auto al = [](const void * p, const int64_t st) { return p != nullptr && ((uintptr_t) p % 16) == 0 && st % 4 == 0; };
    if (!rms_norm_vec_enabled() || ncols % 4 != 0 || !al(a, sa) || !al(b, sb) || !al(sum_out, ss) || !al(mul, 0) || !al(dst, sd) ||
            (GATED && !al(c, sc))) {
        return false;
    }
    auto launch_bs = [&](auto bs_tag, auto vpt_tag, const int bs_rt) {
        constexpr int bs  = decltype(bs_tag)::value;
        constexpr int vpt = decltype(vpt_tag)::value;
        add_rms_norm_mul_vec<bs, vpt, GATED><<<nrows, bs > 0 ? bs : bs_rt, 0, stream>>>(a, b, sum_out, mul, dst, ncols, sa, sb, ss, sd,
            eps, c, g, sc, sg);
    };
    auto launch = [&](auto bs_tag, auto vpt_tag) { launch_bs(bs_tag, vpt_tag, 0); };
    const int n4 = ncols / 4;
    const norm_plan plan = rms_norm_plan(n4, nrows, false);   // the unfused norm's plan (no warp-rows: ncols >= 1024 here)
    if (plan.kind == norm_plan_kind::FIT) {
        if (plan.vpt == 1) {
            launch_bs(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}, plan.bs);
        } else if (plan.vpt == 2) {
            launch_bs(std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{}, plan.bs);
        } else {
            launch_bs(std::integral_constant<int, 0>{}, std::integral_constant<int, 4>{}, plan.bs);
        }
        return true;
    }
    if (n4 <= 32) {
        launch(std::integral_constant<int, 32>{},   std::integral_constant<int, 1>{});
    } else if (n4 <= 128) {
        launch(std::integral_constant<int, 128>{},  std::integral_constant<int, 1>{});
    } else if (n4 <= 256) {
        launch(std::integral_constant<int, 256>{},  std::integral_constant<int, 1>{});
    } else if (n4 <= 512) {
        launch(std::integral_constant<int, 512>{},  std::integral_constant<int, 1>{});
    } else if (n4 <= 1024) {
        launch(std::integral_constant<int, 1024>{}, std::integral_constant<int, 1>{});
    } else if (n4 <= 4096) {
        launch(std::integral_constant<int, 1024>{}, std::integral_constant<int, 4>{});
    } else {
        return false;
    }
    return true;
}

// shape / aliasing checks shared by the plain and the h1 variant
bool ggml_cuda_add_rms_norm_mul_ok(const ggml_tensor * add, const ggml_tensor * rms, const ggml_tensor * mul) {
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    const int64_t ncols = add->ne[0], nrows = add->ne[1];
    auto f32_rows = [&](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->ne[0] == ncols && t->ne[1] == nrows &&
            t->ne[2] == 1 && t->ne[3] == 1 && t->nb[1] % sizeof(float) == 0;
    };
    if (a == nullptr || b == nullptr || w == nullptr || !f32_rows(a) || !f32_rows(b) || !f32_rows(add) || !f32_rows(rms) ||
            !f32_rows(mul) || w->type != GGML_TYPE_F32 || w->ne[0] != ncols || ggml_nelements(w) != ncols || w->nb[0] != sizeof(float) ||
            ncols < 1024 || ncols > 1024*8 || nrows > 65535 || rms->src[0] != add) {
        return false;
    }
    // the kernel reads a row of a and b, writes it to add and later the norm to mul: outputs must not overlap other operands,
    // except exact row-for-row aliases (a thread reads its own columns before the block reduction orders any write of the row)
    auto range = [](const ggml_tensor * t) { return std::make_pair((const char *) t->data, (const char *) t->data + ggml_nbytes(t)); };
    auto overlap = [&](const ggml_tensor * x, const ggml_tensor * y) {
        const auto rx = range(x), ry = range(y);
        return rx.first < ry.second && ry.first < rx.second;
    };
    auto same = [](const ggml_tensor * x, const ggml_tensor * y) { return x->data == y->data && x->nb[1] == y->nb[1]; };
    return !((overlap(mul, a) && !same(mul, a)) || (overlap(mul, b) && !same(mul, b)) || overlap(mul, add) ||
             overlap(mul, w) || overlap(add, w) || (overlap(add, a) && !same(add, a)) || (overlap(add, b) && !same(add, b)));
}

bool ggml_cuda_op_add_rms_norm_mul(ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * rms, ggml_tensor * mul) {
    if (!ggml_cuda_add_rms_norm_mul_ok(add, rms, mul)) {
        return false;
    }
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    const int64_t fs = sizeof(float);
    if (!add_rms_norm_mul_try_vec<false>(ctx.stream(), (int) add->ne[1], (const float *) a->data, (const float *) b->data,
            (float *) add->data, (const float *) w->data, (float *) mul->data, (int) add->ne[0], a->nb[1]/fs, b->nb[1]/fs,
            add->nb[1]/fs, mul->nb[1]/fs, eps)) {
        add_rms_norm_mul_f32<1024><<<(int) add->ne[1], 1024, 0, ctx.stream()>>>(
            (const float *) a->data, (const float *) b->data, (float *) add->data, (const float *) w->data, (float *) mul->data,
            (int) add->ne[0], a->nb[1]/fs, b->nb[1]/fs, add->nb[1]/fs, mul->nb[1]/fs, eps);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static __global__ void shexp_gate_add_f32(const float * a, const float * s, const float * g, const float * r, float * dst,
        const int ncols, const int64_t sa, const int64_t ss, const int64_t sg, const int64_t sr, const int64_t sd) {
    const int row = blockIdx.y;
    const int col = blockIdx.x*blockDim.x + threadIdx.x;
    if (col >= ncols) {
        return;
    }
    const float sig = ggml_cuda_op_sigmoid_single(g[row*sg]);
    dst[row*sd + col] = shexp_gate_x(a[row*sa + col], s[row*ss + col], sig, r[row*sr + col]);
}

void ggml_cuda_op_shexp_gate_add(ggml_backend_cuda_context & ctx, const ggml_cuda_shexp_gate & p) {
    const dim3 grid((unsigned) ((p.ncols + 255)/256), (unsigned) p.nrows);
    shexp_gate_add_f32<<<grid, 256, 0, ctx.stream()>>>(p.a, p.s, p.g, p.r, p.sum_out, (int) p.ncols, p.sa, p.ss, p.sg, p.sr, p.so);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_op_shexp_gate_rms_norm_mul(ggml_backend_cuda_context & ctx, const ggml_cuda_shexp_gate & p, const ggml_tensor * rms,
                                          ggml_tensor * mul) {
    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    const int64_t ncols = p.ncols, nrows = p.nrows;
    if (w->type != GGML_TYPE_F32 || ggml_nelements(w) != ncols || w->nb[0] != sizeof(float) || mul->type != GGML_TYPE_F32 ||
            mul->nb[0] != sizeof(float) || mul->ne[0] != ncols || mul->ne[1] != nrows || ggml_nrows(mul) != nrows ||
            mul->nb[1] % sizeof(float) != 0 || ncols < 1024 || ncols > 1024*8 || nrows > 65535) {
        return false;
    }
    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    const int64_t sd = mul->nb[1]/sizeof(float);
    if (!add_rms_norm_mul_try_vec<true>(ctx.stream(), (int) nrows, p.a, p.s, p.sum_out, (const float *) w->data, (float *) mul->data,
            (int) ncols, p.sa, p.ss, p.so, sd, eps, p.r, p.g, p.sr, p.sg)) {
        add_rms_norm_mul_f32<1024, true><<<(int) nrows, 1024, 0, ctx.stream()>>>(
            p.a, p.s, p.sum_out, (const float *) w->data, (float *) mul->data, (int) ncols, p.sa, p.ss, p.so, sd, eps,
            p.r, p.g, p.sr, p.sg);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}




// ---- p100-series: qwen4exp hyper-connection RMS_NORM -> MUL(gamma) -> [GP100 prep of the down matmul] in one launch ----
// Design after stew675/llama-cpp-rdna-boosts block 0010 (hc-mix.cu: the grouped RMS norm with its gamma and the matvec activations in
// one kernel); written here for our kernels. One token (decode). Grid = (S slices, hc streams): every block reads its stream's WHOLE
// row and reduces it exactly as rms_norm_f32's vec path does with the SAME launch plan (block size, float4 per thread, block_reduce),
// so every slice uses the bit-identical scale; it then writes and preps only its 1/S of the row. The redundant row reads are cheap
// (8 KB from L2); what they buy is width: with S = 1 the prep ran on 4 SMs and cost as much as the launch it saved (HF5). The prep
// is gp100_prep_act's (32 values per warp, same shuffles), so the down matmul finds it in the GP100 cache and launches no prep.
// The input is hc_post's output (the residual stream, still live), read whole before the block's first store.
// p100-series (GGML_CUDA_HC_FUSE bit 32): the hc_post that produces the norm's input, folded in. Every block computes its stream's
// whole row R' = gout*sigmoid(gin*post)*a + residual (no comb: qwen4exp's identity comb) in registers instead of reading it, and
// stores R' -- the residual stream, a graph output -- for its slice only. Same expression as dsv4_hc_post_f32<false, true> (the
// gate per (stream, token), then one fmaf), so R' and everything after it are bit-identical to hc_post + the norm in two launches.
struct hc_post_fold_args {
    const float * a;       // hc_post src[0], the block output [n_embd, T]
    const float * res;     // hc_post src[1], the residual streams [n_embd, hc, T]
    const float * post;    // the raw scatter weights before the SIGMOID [-> SCALE] chain [hc, T]
    float       * out;     // hc_post dst R' [n_embd, hc, T]
    int64_t sa1, sr1, sr2, sp0, sp1, so1, so2;   // strides in floats
    float   gin, gout;
};

static __device__ __forceinline__ float hc_post_fold_gate(const hc_post_fold_args & F, const int c, const int t) {
    const float p = F.post[c*F.sp0 + t*F.sp1];
    return F.gout * (1.0f / (1.0f + expf(-(F.gin * p))));
}

template <int vpt, bool fold>
static __global__ void rms_mul_prep_f32(const float * x, const int64_t x_stride, const float * __restrict__ w, const int64_t w_stride,
        float * dst, const int n_embd, const float eps, half * __restrict__ y, float2 * __restrict__ ys, float * __restrict__ s16,
        const hc_post_fold_args F) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    extern __shared__ float rmp_smem[];
    float * s_sum = rmp_smem;          // block_reduce scratch (32)
    float * row   = rmp_smem + 32;     // this block's slice of the normalised row (n_embd / S)
    const int c   = blockIdx.y;
    const int tid = threadIdx.x;
    const int bsz = blockDim.x;
    const int n4  = n_embd / 4;
    const int sl4 = n4 / gridDim.x;            // float4 per slice (the launcher checks n4 % (8*S) == 0: whole 32-value groups)
    const int lo4 = blockIdx.x * sl4;
    const float4 * x4 = (const float4 *) (x + c*x_stride);
    const float4 * w4 = (const float4 *) (w + c*w_stride);
    float4       * d4 = (float4 *) (dst + (int64_t) c*n_embd);

    float4 xs[vpt];
    float  tmp = 0.0f;
    float  gp  = 0.0f;
    if constexpr (fold) {
        gp = hc_post_fold_gate(F, c, 0);
    }
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*bsz;
        if (i < n4) {
            if constexpr (fold) {
                const float4 av = ((const float4 *) F.a)[i];
                const float4 rv = ((const float4 *) (F.res + c*F.sr1))[i];
                xs[k] = make_float4(__fmaf_rn(gp, av.x, rv.x), __fmaf_rn(gp, av.y, rv.y), __fmaf_rn(gp, av.z, rv.z), __fmaf_rn(gp, av.w, rv.w));
            } else {
                xs[k] = x4[i];
            }
            tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, 0>(tmp, s_sum);   // also orders every read of the row before the stores
    const float scale = rsqrtf(tmp / n_embd + eps);
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*bsz;
        if (i >= lo4 && i < lo4 + sl4) {
            float4 r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
            const float4 m = w4[i];
            r.x *= m.x; r.y *= m.y; r.z *= m.z; r.w *= m.w;
            d4[i] = r;
            ((float4 *) row)[i - lo4] = r;
            if constexpr (fold) {
                ((float4 *) (F.out + c*F.so1))[i] = xs[k];
            }
        }
    }
    __syncthreads();

    // gp100_prep_act over this slice: 32-value group g (global group b0 + g), lane l = value g*32 + l
    const int l  = tid % WARP_SIZE;
    const int ng = sl4 / 8;
    const int b0 = c*(n_embd/32) + lo4/8;
    for (int g = tid / WARP_SIZE; g < ng; g += bsz / WARP_SIZE) {
        const float v = row[g*32 + l];
        float a = fabsf(v);
        float s = v;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, o));
            s += __shfl_xor_sync(0xFFFFFFFF, s, o);
        }
        if (l % 16 == 0) {
            s16[2 * (b0 + g) + l / 16] = s;
        }
        a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, 16));
        s += __shfl_xor_sync(0xFFFFFFFF, s, 16);
        int e = 0;
        if (a > 0.0f) {
            frexpf(a, &e);
        }
        const int kk = 15 - e;
        y[(b0 + g) * 32 + l] = __float2half_rn(ldexpf(v, kk));
        if (l == 0) {
            ys[b0 + g] = make_float2(ldexpf(1.0f, 24 - kk), s);
        }
    }
#else
    GGML_UNUSED_VARS(x, x_stride, w, w_stride, dst, n_embd, eps, y, ys, s16, F);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// p100-series: the same for 2..8 tokens (MTP verify batches, --parallel 2 decode). Grid (S, hc, T). The norm part is
// rms_mul_prep_f32's: the unfused norm's plan for hc*T <= 32 rows is the same fitted launch (1 float4 per thread), so dst is
// bit-identical. The down matmul then takes the h1 multi-column path (mmvq_h1_qn: K = hc*n_embd >= 1024), whose activation is
// mmvq_h1_prep's -- per 32 values s = max|x| (1 if 0), x/s in fp16 -- over the flat [K, T] input, i.e. over this output: written
// here into the h1 cache entry the matmul looks up, so it launches no prep. Values are prepped in the same expression as there.
// G (p100-series QNC2): the prep writes gp100_prep_act's layout instead (y, ys, s16 over the flat [K, T] output, K = hc*n_embd), for a
// down matmul on gp100_mmvq_b32_nc; same expressions and shuffle order as gp100_prep_act -> bit-identical to the matmul's own prep.
template <int vpt, bool fold, bool G>
static __global__ void rms_mul_prep_h1_f32(const float * x, const int64_t x_stride, const int64_t x_stride_tok,
        const float * __restrict__ w, const int64_t w_stride, float * dst, const int n_embd, const float eps,
        __half * __restrict__ XH, float * __restrict__ XS, const hc_post_fold_args F,
        half * __restrict__ gy = nullptr, float2 * __restrict__ gys = nullptr, float * __restrict__ gs16 = nullptr) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    extern __shared__ float rmp_smem[];
    float * s_sum = rmp_smem;          // block_reduce scratch (32)
    float * row   = rmp_smem + 32;     // this block's slice of the normalised row (n_embd / S)
    const int c   = blockIdx.y;
    const int t   = blockIdx.z;
    const int tid = threadIdx.x;
    const int bsz = blockDim.x;
    const int n4  = n_embd / 4;
    const int sl4 = n4 / gridDim.x;            // float4 per slice (the launcher checks n4 % (8*S) == 0: whole 32-value groups)
    const int lo4 = blockIdx.x * sl4;
    const int64_t r0 = ((int64_t) t*gridDim.y + c)*n_embd;   // this (token, stream) row in dst = h1 row t, columns c*n_embd..
    const float4 * x4 = (const float4 *) (x + t*x_stride_tok + c*x_stride);
    const float4 * w4 = (const float4 *) (w + c*w_stride);
    float4       * d4 = (float4 *) (dst + r0);

    float4 xs[vpt];
    float  tmp = 0.0f;
    float  gp  = 0.0f;
    if constexpr (fold) {
        gp = hc_post_fold_gate(F, c, t);
    }
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*bsz;
        if (i < n4) {
            if constexpr (fold) {
                const float4 av = ((const float4 *) (F.a + t*F.sa1))[i];
                const float4 rv = ((const float4 *) (F.res + c*F.sr1 + t*F.sr2))[i];
                xs[k] = make_float4(__fmaf_rn(gp, av.x, rv.x), __fmaf_rn(gp, av.y, rv.y), __fmaf_rn(gp, av.z, rv.z), __fmaf_rn(gp, av.w, rv.w));
            } else {
                xs[k] = x4[i];
            }
            tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, 0>(tmp, s_sum);   // also orders every read of the row before the stores
    const float scale = rsqrtf(tmp / n_embd + eps);
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*bsz;
        if (i >= lo4 && i < lo4 + sl4) {
            float4 r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
            const float4 m = w4[i];
            r.x *= m.x; r.y *= m.y; r.z *= m.z; r.w *= m.w;
            d4[i] = r;
            ((float4 *) row)[i - lo4] = r;
            if constexpr (fold) {
                ((float4 *) (F.out + c*F.so1 + t*F.so2))[i] = xs[k];
            }
        }
    }
    __syncthreads();

    // mmvq_h1_prep (or, G, gp100_prep_act) over this slice: 32-value group g, lane l = value g*32 + l
    const int l  = tid % WARP_SIZE;
    const int ng = sl4 / 8;
    if constexpr (G) {
        for (int g = tid / WARP_SIZE; g < ng; g += bsz / WARP_SIZE) {
            const float v = row[g*32 + l];
            const int64_t b = (r0 + 4*lo4 + g*32) / 32;
            float a = fabsf(v);
            float sm = v;
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) {
                a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, o));
                sm += __shfl_xor_sync(0xFFFFFFFF, sm, o);
            }
            if (l % 16 == 0) {
                gs16[2 * b + l / 16] = sm;
            }
            a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, 16));
            sm += __shfl_xor_sync(0xFFFFFFFF, sm, 16);
            int e = 0;
            if (a > 0.0f) {
                frexpf(a, &e);
            }
            const int kk = 15 - e;
            gy[b * 32 + l] = __float2half_rn(ldexpf(v, kk));
            if (l == 0) {
                gys[b] = make_float2(ldexpf(1.0f, 24 - kk), sm);
            }
        }
        return;
    }
    for (int g = tid / WARP_SIZE; g < ng; g += bsz / WARP_SIZE) {
        const float v = row[g*32 + l];
        float m = fabsf(v);
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        }
        const float s = m > 0.0f ? m : 1.0f;
        const int64_t f = r0 + 4*lo4 + g*32 + l;
        XH[f] = __float2half(v/s);
        if (l == 0) {
            XS[f/32] = s;
        }
    }
#else
    GGML_UNUSED_VARS(x, x_stride, x_stride_tok, w, w_stride, dst, n_embd, eps, XH, XS, F, gy, gys, gs16);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// slices per stream (GGML_CUDA_HC_NORM_SPLIT, default 8; 1 = one block per stream as in HF5)
static int hc_norm_split() {
    static const int S = [] { const char * e = getenv("GGML_CUDA_HC_NORM_SPLIT"); const int v = e ? atoi(e) : 8; return v < 1 ? 1 : v; }();
    return S;
}

static bool hc_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * pa = (const char *) a->data;
    const char * pb = (const char *) b->data;
    return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
}

// p100-series (QNC2): the 2..8-token dense matmul that reads the hc norm output `mul` ([K, T], K = hc*n_embd) within the next 16 nodes
// (itself or a RESHAPE / VIEW of it at offset 0), or nullptr
static const ggml_tensor * hc_norm_reader(const ggml_cgraph * cgraph, const int i_mul, const ggml_tensor * mul, const int64_t K, const int64_t T) {
    for (int j = i_mul + 1; j < cgraph->n_nodes && j < i_mul + 16; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op != GGML_OP_MUL_MAT) {
            continue;
        }
        const ggml_tensor * s1 = t->src[1];
        const ggml_tensor * k  = s1;
        while (k->view_src != nullptr && k->view_offs == 0 && (k->op == GGML_OP_RESHAPE || k->op == GGML_OP_VIEW)) {
            k = k->view_src;
        }
        if (k == mul && s1->data == mul->data && s1->type == GGML_TYPE_F32 && t->type == GGML_TYPE_F32 && s1->ne[0] == K &&
                s1->ne[1] == T && s1->ne[2] == 1 && s1->ne[3] == 1 && s1->nb[1] == (size_t) K*sizeof(float)) {
            return t;
        }
    }
    return nullptr;
}

static bool hc_norm_gp100_on() {   // GGML_CUDA_HC_NORM_GP100=0: 2..8 tokens keep the h1 layout (the state before QNC2)
    static const bool on = [] { const char * e = getenv("GGML_CUDA_HC_NORM_GP100"); return !e || atoi(e) != 0; }();
    return on;
}

bool ggml_cuda_hc_rms_mul_prep(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, ggml_tensor * mul,
        const ggml_cgraph * cgraph, const int i_mul, const int max_tok,
        ggml_tensor * hp, const ggml_tensor * gate_in, const ggml_tensor * gate_out) {
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_PASCAL || !rms_norm_vec_enabled()) {
        GGML_CUDA_HC_REFUSE("hc_norm: not GP100 or the vec norm is off\n");
        return false;
    }
    const ggml_tensor * x = rms->src[0];
    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t T      = x->ne[2];   // tokens: 1, or 2..8 when max_tok allows (bit 16)
    const int why = (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) ? 1 :
        T < 1 || T > max_tok || x->ne[3] != 1 ? 2 : x->nb[0] != sizeof(float) || x->nb[1] % 16 != 0 || x->nb[2] % 16 != 0 ? 3 :
        w->ne[0] != n_embd || w->ne[1] != hc || w->ne[2] != 1 || w->ne[3] != 1 || !ggml_are_same_shape(mul, x) ? 4 :
        !ggml_is_contiguous_rows(w) || w->nb[1] % 16 != 0 ? 5 : !ggml_is_contiguous(mul) ? 6 : n_embd % 32 != 0 || hc < 1 || hc > 8 ? 7 : 0;
    if (why) {
        GGML_CUDA_HC_REFUSE("hc_norm: shape/type check %d (x %lld x %lld x %lld, w %lld x %lld)\n", why,
            (long long) x->ne[0], (long long) x->ne[1], (long long) x->ne[2], (long long) w->ne[0], (long long) w->ne[1]);
        return false;
    }
    for (const void * ptr : { x->data, w->data, mul->data }) {
        if ((uintptr_t) ptr % 16 != 0) {
            GGML_CUDA_HC_REFUSE("hc_norm: an operand is not 16-byte aligned\n");
            return false;
        }
    }
    // the plan rms_norm_f32_try_vec makes for this RMS_NORM * gamma (rows_ok false: gamma has hc rows)
    const norm_plan plan = rms_norm_plan((int) (n_embd / 4), hc*T, false);
    if (plan.kind != norm_plan_kind::FIT || (plan.vpt != 1 && plan.vpt != 2)) {
        GGML_CUDA_HC_REFUSE("hc_norm: norm plan kind %d vpt %d\n", (int) plan.kind, plan.vpt);
        return false;
    }
    const int S = hc_norm_split();
    if ((n_embd / 4) % (8 * S) != 0) {
        GGML_CUDA_HC_REFUSE("hc_norm: n_embd %lld does not split into %d slices of whole groups\n", (long long) n_embd, S);
        return false;
    }
    // S blocks read every row whole while the others store their slices: the output must not overlap the input at all (with
    // S == 1 a block reads its whole row before its first store, so the exact same rows in place would still be safe)
    const char * xb = (const char *) x->data;
    const char * db = (const char *) mul->data;
    const size_t xn = (size_t) x->nb[2]*(T - 1) + (size_t) x->nb[1]*hc, dn = ggml_nbytes(mul);
    if (db < xb + xn && xb < db + dn && (S > 1 || db != xb)) {
        GGML_CUDA_HC_REFUSE("hc_norm: output overlaps the input\n");
        return false;
    }
    const size_t smem = (32 + n_embd / S) * sizeof(float);
    if (smem > 48*1024) {
        GGML_CUDA_HC_REFUSE("hc_norm: n_embd %lld does not fit shared memory\n", (long long) n_embd);
        return false;
    }
    // bit 32: hc_post (the norm's input, x == hp) computed in the kernel. Every block reads its stream's whole a / residual row while
    // the others store R' and the MUL output slices, so neither output may overlap any input (under -sm tensor no allocation
    // dependency can be added: the meta backend has no graph_optimize -- refused when the allocator placed them so)
    hc_post_fold_args F = {};
    const bool fold = hp != nullptr;
    if (fold) {
        const ggml_tensor * a    = hp->src[0];
        const ggml_tensor * res  = hp->src[1];
        const ggml_tensor * post = gate_in != nullptr ? gate_in->src[0] : gate_out->src[0]->src[0];
        const int whyf = x != hp || hp->src[3] != nullptr ? 1 :
            a->type != GGML_TYPE_F32 || res->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32 ? 2 :
            a->ne[0] != n_embd || a->ne[1] != T || a->ne[2] != 1 || !ggml_are_same_shape(res, hp) ? 3 :
            a->nb[0] != sizeof(float) || res->nb[0] != sizeof(float) || a->nb[1] % 16 != 0 || res->nb[1] % 16 != 0 ||
                res->nb[2] % 16 != 0 || (uintptr_t) a->data % 16 != 0 || (uintptr_t) res->data % 16 != 0 ? 4 :
            post->ne[0] != hc || post->ne[1] != T ? 5 : 0;
        if (whyf) {
            GGML_CUDA_HC_REFUSE("hc_post fold: check %d\n", whyf);
            return false;
        }
        for (const ggml_tensor * in : { a, res, post }) {
            if (hc_tensors_overlap(hp, in) || hc_tensors_overlap(mul, in)) {
                GGML_CUDA_HC_REFUSE("hc_post fold: an output overlaps the input %s\n", in == a ? "a" : in == res ? "residual" : "post");
                return false;
            }
        }
        if (hc_tensors_overlap(hp, mul)) {
            GGML_CUDA_HC_REFUSE("hc_post fold: R' overlaps the norm output\n");
            return false;
        }
        F.a    = (const float *) a->data;
        F.res  = (const float *) res->data;
        F.post = (const float *) post->data;
        F.out  = (float *) hp->data;
        F.sa1  = a->nb[1]/sizeof(float);
        F.sr1  = res->nb[1]/sizeof(float);
        F.sr2  = res->nb[2]/sizeof(float);
        F.sp0  = post->nb[0]/sizeof(float);
        F.sp1  = post->nb[1]/sizeof(float);
        F.so1  = hp->nb[1]/sizeof(float);
        F.so2  = hp->nb[2]/sizeof(float);
        F.gin  = gate_in != nullptr ? ggml_get_op_params_f32(gate_in, 0) : 1.0f;
        F.gout = ggml_get_op_params_f32(gate_out, 0);
    }
    float eps;
    memcpy(&eps, rms->op_params, sizeof(float));
    if (T > 1) {
        // p100-series (QNC2): the down matmul takes the GP100 2..8-column path (gp100_mmvq_b32_nc, Q8_0 <= 2047 rows) -> fill the
        // GP100 cache layout for it (bit-identical to its own prep); otherwise the h1 entry as before
        const ggml_tensor * mm = hc_norm_reader(cgraph, i_mul, mul, n_embd*hc, T);
        if (mm != nullptr && hc_norm_gp100_on() && ggml_cuda_mmvq_dense_takes_gp100(ctx.device, mm->src[0], mm->src[1], mm)) {
            size_t off_ys, off_s16;
            char * g = ggml_cuda_gp100_act_cache_claim_cols(ctx, mul, n_embd*hc, T, n_embd*hc, &off_ys, &off_s16);
            if (g != nullptr) {
                auto kg = fold ? (plan.vpt == 1 ? rms_mul_prep_h1_f32<1, true, true>  : rms_mul_prep_h1_f32<2, true, true>)
                               : (plan.vpt == 1 ? rms_mul_prep_h1_f32<1, false, true> : rms_mul_prep_h1_f32<2, false, true>);
                kg<<<dim3((unsigned) S, (unsigned) hc, (unsigned) T), plan.bs, smem, ctx.stream()>>>((const float *) x->data,
                    x->nb[1]/sizeof(float), x->nb[2]/sizeof(float), (const float *) w->data, w->nb[1]/sizeof(float), (float *) mul->data,
                    (int) n_embd, eps, nullptr, nullptr, F, (half *) g, (float2 *) (g + off_ys), (float *) (g + off_s16));
                return true;
            }
        }
        __half * xh;
        float  * xs;
        if (!ggml_cuda_mmvq_h1_claim_cols(ctx, cgraph, i_mul, mul, n_embd*hc, T, &xh, &xs)) {
            GGML_CUDA_HC_REFUSE("hc_norm: no h1 %lld-column matvec reads the output\n", (long long) T);
            return false;
        }
        auto kern = fold ? (plan.vpt == 1 ? rms_mul_prep_h1_f32<1, true, false>  : rms_mul_prep_h1_f32<2, true, false>)
                         : (plan.vpt == 1 ? rms_mul_prep_h1_f32<1, false, false> : rms_mul_prep_h1_f32<2, false, false>);
        kern<<<dim3((unsigned) S, (unsigned) hc, (unsigned) T), plan.bs, smem, ctx.stream()>>>((const float *) x->data,
            x->nb[1]/sizeof(float), x->nb[2]/sizeof(float), (const float *) w->data, w->nb[1]/sizeof(float), (float *) mul->data,
            (int) n_embd, eps, xh, xs, F, nullptr, nullptr, nullptr);
        return true;
    }
    size_t off_ys, off_s16;
    char * base = ggml_cuda_gp100_act_cache_claim(ctx, mul, n_embd*hc, &off_ys, &off_s16);
    if (base == nullptr) {
        GGML_CUDA_HC_REFUSE("hc_norm: GP100 activation cache not available\n");
        return false;
    }
    auto kern = fold ? (plan.vpt == 1 ? rms_mul_prep_f32<1, true>  : rms_mul_prep_f32<2, true>)
                     : (plan.vpt == 1 ? rms_mul_prep_f32<1, false> : rms_mul_prep_f32<2, false>);
    kern<<<dim3((unsigned) S, (unsigned) hc), plan.bs, smem, ctx.stream()>>>((const float *) x->data, x->nb[1]/sizeof(float), (const float *) w->data,
        w->ne[1] == 1 ? 0 : w->nb[1]/sizeof(float), (float *) mul->data, (int) n_embd, eps, (half *) base,
        (float2 *) (base + off_ys), (float *) (base + off_s16), F);
    return true;
}
