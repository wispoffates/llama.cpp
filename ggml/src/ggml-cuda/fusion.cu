#include "fusion.cuh"
#include "graph.cuh"
#include "binbcast.cuh"
#include "dsv4-hc.cuh"
#include "fp8.cuh"
#include "gated_delta_net.cuh"
#include "inkling2.cuh"
#include "mmq.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "moe-weighted-reduction.cuh"
#include "norm.cuh"
#include "rope.cuh"
#include "snake.cuh"
#include "softcap.cuh"
#include "ssm-conv.cuh"
#include "ssm-scan.cuh"
#include "topk-moe.cuh"
#include "unary.cuh"
#include "mmvq-gp100.cuh"
// p100-series fusions
#include "convert.cuh"
#include "mmvq-f16.cuh"
#include "mmvq-h1.cuh"
#include "pass-timer.cuh"
#include "tile-mm.cuh"

#include <atomic>

#include <cstring>
#include <initializer_list>

// p100-series: qwen4exp hyper-connection fusions on/off per bit (GGML_CUDA_HC_FUSE, default all on); see ggml_cuda_try_fuse
static int ggml_cuda_hc_fuse_mask() {
    static const int mask = [] { const char * e = getenv("GGML_CUDA_HC_FUSE"); return e ? atoi(e) : 0xFF; }();
    return mask;
}

// DSV4_HC_POST -> [no-op views] -> RMS_NORM -> [no-op views] -> MUL(gamma): the norm, its gamma and the down matmul's GP100
// activations in one launch (ggml_cuda_hc_rms_mul_prep), anchored at the RMS_NORM; hc_post itself runs before (fused by bit 1 or
// not), so its output -- the residual stream, still live -- is a finished input. The MUL output stays a graph output. Returns the
// extra nodes consumed (up to the MUL), 0 = not fused.
static bool ggml_cuda_hc_noop(const ggml_tensor * t) {
    return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_NONE;
}

static int ggml_cuda_try_fuse_hc_norm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    ggml_tensor ** nd  = cgraph->nodes;
    const ggml_tensor * rms = nd[i];
    if (rms->op != GGML_OP_RMS_NORM || rms->src[0]->op != GGML_OP_DSV4_HC_POST) {
        return 0;
    }
    int j = i + 1;
    while (j < cgraph->n_nodes && ggml_cuda_hc_noop(nd[j])) {
        j++;
    }
    if (j >= cgraph->n_nodes || nd[j]->op != GGML_OP_MUL || (nd[j]->src[0] != rms && nd[j]->src[1] != rms)) {
        GGML_CUDA_HC_REFUSE("hc_norm: after the norm comes %s\n", j < cgraph->n_nodes ? ggml_op_desc(nd[j]) : "end");
        return 0;
    }
    ggml_tensor * mul = nd[j];
    const int     idx[2] = { i, j };
    const ggml_op ops[2] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
    const int     outs[] = { j };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idx, 2, ops, outs, 1)) {
        GGML_CUDA_HC_REFUSE("hc_norm: subgraph (uses outside / flags)\n");
        return 0;
    }
    // 2..8 tokens under bit 16 (MTP verify batches, --parallel 2 decode): the h1 multi-column matvec's activation instead
    if (!ggml_cuda_hc_rms_mul_prep(*cuda_ctx, rms, mul, cgraph, j, (ggml_cuda_hc_fuse_mask() & 16) ? 8 : 1)) {
        return 0;
    }
    return j - i;
}

// p100-series (bit 32): [SCALE ->] SIGMOID -> SCALE -> DSV4_HC_POST -> [no-op views] -> RMS_NORM -> [no-op views] -> MUL(gamma),
// anchored at the gate chain's first node: hc_post folds into the hc_norm launch above (each slice block recomputes its stream's
// R' instead of reading it; R' is still stored). The chain must be contiguous up to the MUL -- the launch runs at the anchor, so a
// node in between could otherwise see the norm output early or have its inputs overwritten. Returns the extra nodes consumed.
// p100-series diagnostic: GGML_CUDA_FUSE_TRACE=1 logs (stderr, first 20000 lines) where the moe_weighted_reduction and hc_post gate
// fusions refuse, with the graph's node count, and every graph that gets the hc_post fold's alloc deps (uncapped by HC_DEBUG's 64)
static bool ggml_cuda_fuse_trace() {
    static int n = 0;
    static const bool on = [] { const char * e = getenv("GGML_CUDA_FUSE_TRACE"); return e && atoi(e) != 0; }();
    return on && n++ < 20000;
}

static bool ggml_cuda_can_fuse(const struct ggml_cgraph * cgraph, int node_idx, std::initializer_list<enum ggml_op> ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops);

static int ggml_cuda_try_fuse_hc_post_norm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    ggml_tensor ** nd = cgraph->nodes;
    int hp_i;
    const ggml_tensor * gate_in  = nullptr;
    const ggml_tensor * gate_out = nullptr;
    if (nd[i]->op == GGML_OP_SCALE &&
            ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        gate_in  = nd[i];
        gate_out = nd[i + 2];
        hp_i     = i + 3;
    } else if (nd[i]->op == GGML_OP_UNARY &&
            ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        gate_out = nd[i + 1];
        hp_i     = i + 2;
    } else {
        return 0;
    }
    ggml_tensor * hp = nd[hp_i];
    int r = hp_i + 1;
    while (r < cgraph->n_nodes && ggml_cuda_hc_noop(nd[r])) {
        r++;
    }
    if (r >= cgraph->n_nodes || nd[r]->op != GGML_OP_RMS_NORM || nd[r]->src[0] != hp) {
        GGML_CUDA_HC_REFUSE("hc_post fold: after hc_post comes %s\n", r < cgraph->n_nodes ? ggml_op_desc(nd[r]) : "end");
        return 0;
    }
    const ggml_tensor * rms = nd[r];
    int j = r + 1;
    while (j < cgraph->n_nodes && ggml_cuda_hc_noop(nd[j])) {
        j++;
    }
    if (j >= cgraph->n_nodes || nd[j]->op != GGML_OP_MUL || (nd[j]->src[0] != rms && nd[j]->src[1] != rms)) {
        GGML_CUDA_HC_REFUSE("hc_post fold: after the norm comes %s\n", j < cgraph->n_nodes ? ggml_op_desc(nd[j]) : "end");
        return 0;
    }
    ggml_tensor * mul = nd[j];
    int     idx[6];
    ggml_op ops[6];
    int     n = 0;
    for (int k = i; k <= hp_i; k++) {
        idx[n] = k;
        ops[n] = nd[k]->op;
        n++;
    }
    idx[n] = r; ops[n] = GGML_OP_RMS_NORM; n++;
    idx[n] = j; ops[n] = GGML_OP_MUL;      n++;
    const int outs[] = { hp_i, j };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idx, n, ops, outs, 2)) {
        GGML_CUDA_HC_REFUSE("hc_post fold: subgraph (uses outside / flags)\n");
        return 0;
    }
    if (!ggml_cuda_hc_rms_mul_prep(*cuda_ctx, rms, mul, cgraph, j, (ggml_cuda_hc_fuse_mask() & 16) ? 8 : 1, hp, gate_in, gate_out)) {
        return 0;
    }
    return j - i;
}

// SCALE(down) -> [views] -> SILU(view lo) -> [reshape] -> MUL_MAT(w_up, silu) -> [reshapes] -> DSV4_HC_PRE(xn, gate): one launch
// (ggml_cuda_gp100_hc_up). The nodes between SCALE and HC_PRE must be the chain or no-op views; SCALE (its inject rows feed the
// next hc_post) and HC_PRE stay outputs, as does any view in the range. Returns the extra nodes consumed, 0 = not fused.
static int ggml_cuda_try_fuse_hc_up(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    ggml_tensor * scale = cgraph->nodes[i];
    // one token (bit 4), or 2..8 tokens (bit 8: MTP verify batches, --parallel overlap; the lo view is strided there)
    const int64_t T = scale->ne[1];
    if (scale->op != GGML_OP_SCALE || scale->src[0]->op != GGML_OP_MUL_MAT || T < 1 || T > 8 || scale->ne[2] != 1 ||
            scale->ne[3] != 1 || (T > 1 && !(ggml_cuda_hc_fuse_mask() & 8))) {
        return 0;
    }
    // SILU's input: the lo rows of every token of the SCALE output, from offset 0 (a plain contiguous view for one token)
    auto lo_view_ok = [&](const ggml_tensor * v) {
        if (T == 1) {
            return v->view_offs == 0 && ggml_is_contiguous(v);
        }
        return v->view_offs == 0 && v->type == GGML_TYPE_F32 && v->nb[0] == sizeof(float) && v->nb[1] == scale->nb[1] &&
               v->ne[1] == T && v->ne[2] == 1 && v->ne[3] == 1 && v->ne[0] <= scale->ne[0];
    };
    const ggml_tensor * silu = nullptr;
    const ggml_tensor * mm   = nullptr;
    int j_pre = -1;
    auto is_view = [](const ggml_tensor * t) {
        return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_NONE;
    };
    auto base = [](const ggml_tensor * t) { return t->view_src ? t->view_src : t; };
    for (int j = i + 1; j < cgraph->n_nodes && j < i + 16; j++) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (is_view(t)) {
            continue;
        }
        if (!silu && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SILU && base(t->src[0]) == scale &&
            lo_view_ok(t->src[0]) && ggml_is_contiguous(t)) {
            silu = t;
        } else if (silu && !mm && t->op == GGML_OP_MUL_MAT && base(t->src[1]) == silu) {
            mm = t;
        } else if (mm && t->op == GGML_OP_DSV4_HC_PRE && base(t->src[1]) == mm) {
            j_pre = j;
            break;
        } else {
            return 0;
        }
    }
    if (j_pre < 0) {
        return 0;
    }
    const int n = j_pre - i + 1;
    if (n >= 32) {
        return 0;
    }
    std::vector<ggml_op> ops;
    std::vector<int>     outs = { i, j_pre };
    for (int j = i; j <= j_pre; j++) {
        ops.push_back(cgraph->nodes[j]->op);
        if (j != i && j != j_pre && is_view(cgraph->nodes[j])) {
            outs.push_back(j);
        }
    }
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops.data(), outs.data(), (int) outs.size())) {
        GGML_CUDA_HC_REFUSE("hc_up: subgraph (uses outside / flags)\n");
        return 0;
    }
    return ggml_cuda_gp100_hc_up(*cuda_ctx, scale, nullptr, mm, cgraph->nodes[j_pre]) ? n - 1 : 0;
}

// the weight scale forms that the fused gate/up/GLU kernels apply: per-tensor or per-expert, NVFP4 (mmvq/mmq) or F8 (mmvf)
static bool ggml_cuda_mm_weight_scale_fusable(const ggml_tensor * mm) {
    const ggml_tensor * s = ggml_get_src_scale(mm, 0);
    return s && s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) &&
        ggml_nelements(s) == (mm->op == GGML_OP_MUL_MAT_ID ? mm->src[0]->ne[2] : 1) &&
        (mm->src[0]->type == GGML_TYPE_NVFP4 || mm->src[0]->type == GGML_TYPE_F8_E4M3);
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    if (ggml_get_src_scale(ffn_up, 0) || ggml_get_src_scale(ffn_gate, 0)) {
        if (!ggml_cuda_mm_weight_scale_fusable(ffn_up) || !ggml_cuda_mm_weight_scale_fusable(ffn_gate)) {
            return false;
        }
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_out   = has_bias ? ffn_up_bias   : ffn_up;
    const ggml_tensor * ffn_gate_out = has_bias ? ffn_gate_bias : ffn_gate;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up || ffn_up_bias->src[1] == ffn_up;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate || ffn_gate_bias->src[1] == ffn_gate;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up || ffn_gate_bias->src[0] != ffn_gate) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32;

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int64_t ne11  = is_mul_mat_id ? src1->ne[2] : src1->ne[1];
    // a MUL_MAT_ID with an F32 src1 keeps the MUL_MAT rule here, with a BF16 src1 it takes MMVF where
    // ggml_cuda_mul_mat_id does, since MMF can not read a BF16 src1
    const bool mul_mat_id_rule = is_mul_mat_id && src1->type == GGML_TYPE_BF16;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, ne11, mul_mat_id_rule);

    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], src1->type, cc, warp_size, ne11, mul_mat_id_rule)) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    bool use_mul_mat_vec_q = ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !bad_padding_clear &&
                             (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32;

    // fusion is not universally faster on Pascal, except through the hybrid sm_60 kernels (GGML_CUDA_HYBRID_GLU=0 turns that off)
    // p100-series (opt-in GGML_CUDA_PASCAL_MOE_GLU): low-bit MoE experts (Flash-Next gate/up = IQ2_S / IQ2_XXS / IQ1_M) through the
    // generic kernels' has_fusion variants -- the multi-token MoE kernel computes gate and up in one loop (two independent weight
    // streams for a latency-bound kernel) and applies the GLU before the store: 1 launch instead of gate + up + GLU
    const int moe_glu = cc == GGML_CUDA_CC_PASCAL && tensor->op == GGML_OP_MUL_MAT_ID ? ggml_cuda_pascal_moe_glu_mode() : 0;
    const bool low_bit_moe = src0->type == GGML_TYPE_IQ2_S || src0->type == GGML_TYPE_IQ2_XXS || src0->type == GGML_TYPE_IQ2_XS ||
                             src0->type == GGML_TYPE_IQ1_M || src0->type == GGML_TYPE_IQ1_S;
    const bool pascal_moe_glu = moe_glu > 0 && low_bit_moe && (dst->ne[2] > 1 || moe_glu >= 2);
    if (cc < GGML_CUDA_CC_VOLTA && !pascal_moe_glu &&
                                     !(cc == GGML_CUDA_CC_PASCAL && ggml_cuda_hybrid_glu_enabled() && ggml_cuda_hybrid_mmvq_enabled() &&
                                       (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K) &&
                                       (tensor->op == GGML_OP_MUL_MAT ? dst->ne[1] == 1 : dst->ne[2] == 1))) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], tensor, cc)) {
        return false;
    }

    if (pascal_moe_glu && use_mul_mat_vec_q) {
        static bool logged = false;   // proof in the server log that the opt-in path fires (stderr: INFO is filtered there)
        if (!logged) {
            logged = true;
            fprintf(stderr, "p100-series: Pascal MoE gate/up/GLU fusion active (mode %d, first: %s, %lld tokens)\n",
                    moe_glu, ggml_type_name(src0->type), (long long) dst->ne[2]);
        }
    }
    return use_mul_mat_vec_q;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    // Pascal: the hybrid sm_60 matvec has no shared-expert slot, and its re-enabled gate/up fusion would otherwise let
    // this match through (e.g. Ornith: routed and shared experts both Q5_K 2048x512). Routed and shared run separately.
    if (ggml_cuda_info().devices[ggml_cuda_get_device()].cc == GGML_CUDA_CC_PASCAL) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            ggml_get_src_scale(up, 0) || ggml_get_src_scale(shared_up, 0) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) ||
            (y->type != GGML_TYPE_F32 && y->type != GGML_TYPE_BF16)) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return turing_mma_available(ggml_cuda_info().devices[device].cc);
}

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= get_mmvq_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, up, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
}

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_BF16) {
        return false;
    }

    // BF16 rope fuses into an F16 or BF16 cache, other ropes not into a BF16 cache
    if (rope->type == GGML_TYPE_BF16 ? set_rows->type == GGML_TYPE_F32 : set_rows->type == GGML_TYPE_BF16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    // the fused kernel does not write rms_norm or mul, so they cannot be the weight or the freq factors
    if (mul->src[0] == mul->src[1]) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_SRC; ++i) {
        if (rope->src[i] == rms_norm || rope->src[i] == mul) {
            return false;
        }
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    // the fused kernel handles the norm/neox rope modes, and MROPE / IMROPE (#32500 port; GGML_CUDA_NORM_ROPE_MROPE=0 turns those off)
    const int mode = ((const int32_t *) rope->op_params)[2];
    static const bool fuse_mrope = [] { const char * e = getenv("GGML_CUDA_NORM_ROPE_MROPE"); return !(e && atoi(e) == 0); }();
    const bool mrope_ok = fuse_mrope && (mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE);
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX && !mrope_ok) {
        return false;
    }

    if (mode & GGML_ROPE_TYPE_MROPE) {
        int sections[4];
        memcpy(sections, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sect_dims <= 0) {
            return false;
        }
        // p100-series: the #28175 guard kernel (grid.y/z > 65535) has no MROPE path
        if (rms_norm->src[0]->ne[2] > UINT16_MAX || rms_norm->src[0]->ne[3] > UINT16_MAX) {
            return false;
        }
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;

    // rs_replay: the next 4 real nodes may store the k, v, g, beta inputs into the pending rows
    if (gdn->src[6] != nullptr && gdn->src[3]->ne[0] == 1) {
        int    j = node_idx + skip + 1;
        int    skip_in = skip;
        float * in_dst[4];
        int64_t in_nb2[4];
        int64_t in_nb3[4];
        int i = 0;
        for (; i < 4 && j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            const ggml_tensor * in = gdn->src[1 + i];
            const ggml_tensor * d  = n->src[1];
            // the cpy reads the whole input, directly or through a view of the same data
            const ggml_tensor * s0 = n->src[0];
            const bool whole_in = s0 == in || (s0 != nullptr && s0->data == in->data && ggml_are_same_shape(s0, in) &&
                                               ggml_are_same_stride(s0, in));
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || !whole_in ||
                d->type != GGML_TYPE_F32 || d->data == nullptr || !ggml_are_same_shape(d, in) ||
                d->nb[0] != sizeof(float) || d->nb[1] != d->ne[0]*sizeof(float) || d->nb[2] != d->ne[0]*d->ne[1]*sizeof(float)) {
                break;
            }
            in_dst[i] = (float *) d->data;
            in_nb2[i] = d->nb[2] / sizeof(float);
            in_nb3[i] = d->nb[3] / sizeof(float);
            skip_in   = j - node_idx;
            ++i;
        }
        if (i == 4) {
            for (int c = 0; c < 4; ++c) {
                fused_state_cpy.in_dst[c] = in_dst[c];
                fused_state_cpy.in_nb2[c] = in_nb2[c];
                fused_state_cpy.in_nb3[c] = in_nb3[c];
            }
            skip = skip_in;
        }
    }

    return skip;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// expert group selection from build_moe_ffn (n_expert_groups > 1)
// src0/src1 index into this table, -1 is the (biased) probs, -2 is not checked
static const struct {
    ggml_op op;
    int     src0;
    int     src1;
} topk_moe_group_pattern[] = {
    { GGML_OP_RESHAPE,  -1, -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_RESHAPE,   0, -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_ARGSORT,   0, -2 }, //  2
    { GGML_OP_VIEW,      2, -2 }, //  3: top-2 per group
    { GGML_OP_GET_ROWS,  1,  3 }, //  4
    { GGML_OP_RESHAPE,   4, -2 }, //  5
    { GGML_OP_SUM_ROWS,  5, -2 }, //  6: group scores
    { GGML_OP_RESHAPE,   6, -2 }, //  7
    { GGML_OP_ARGSORT,   7, -2 }, //  8
    { GGML_OP_VIEW,      8, -2 }, //  9: top n_group_used groups
    { GGML_OP_GET_ROWS,  0,  9 }, // 10
    { GGML_OP_FILL,      0, -2 }, // 11
    { GGML_OP_SET_ROWS, 10,  9 }, // 12: unused groups -> -inf
    { GGML_OP_RESHAPE,  12, -2 }, // 13: [n_expert, n_tokens]
};

static bool ggml_cuda_topk_moe_group_fusion(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * selection, ggml_cuda_topk_moe_args & args) {
    const int n_ops = (int) std::size(topk_moe_group_pattern);
    if (node_idx + n_ops > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor ** nodes = cgraph->nodes + node_idx;
    auto src_ok = [&](const ggml_tensor * src, int idx) {
        return idx == -2 || src == (idx == -1 ? selection : nodes[idx]);
    };

    for (int i = 0; i < n_ops; i++) {
        const auto & p = topk_moe_group_pattern[i];
        if (nodes[i]->op != p.op || !src_ok(nodes[i]->src[0], p.src0) || !src_ok(nodes[i]->src[1], p.src1)) {
            return false;
        }
    }

    const int n_groups     = nodes[0]->ne[1];
    const int n_group_used = nodes[9]->ne[0];

    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

    args.n_groups     = n_groups;
    args.n_group_used = n_group_used;
    return true;
}

// true if nodes[idx] is not a graph output and all its uses are by nodes[lo..hi]
static bool ggml_cuda_uses_within(const ggml_cgraph * cgraph, int idx, int lo, int hi) {
    const ggml_tensor * t = cgraph->nodes[idx];
    if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return false;
    }
    int n = 0;
    for (int j = lo; j <= hi; ++j) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            n += cgraph->nodes[j]->src[s] == t;
        }
    }
    return n == ggml_node_get_use_count(cgraph, idx);
}

// indices of the next n nodes after node_idx that are not views/no-ops (within `window` positions)
static int ggml_cuda_next_real_nodes(const ggml_cgraph * cgraph, int node_idx, int * idx, int n, int window = 32) {
    int found = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && j <= node_idx + window && found < n; ++j) {
        if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            idx[found++] = j;
        }
    }
    return found;
}

// rs_replay (#31669): build_rs wraps every gather in ~9 view / empty nodes (states reshape, zero-fill view + its empty fill, output
// view, extra-state view + destination view + empty cpy, reshape_4d), so the state gather, the 3 pending gathers and the gdn span
// ~40 graph positions; the matchers still check every real node they skip
// (GGML_CUDA_GDN_WINDOW=<positions> overrides it, e.g. 32 = the generic window, for an A/B)
static int ggml_cuda_gdn_window() {
    static const int w = [] { const char * e = getenv("GGML_CUDA_GDN_WINDOW"); return e ? std::max(1, atoi(e)) : 128; }();
    return w;
}
#define GGML_CUDA_GDN_WINDOW ggml_cuda_gdn_window()

// a and b are the same tensor memory or do not overlap
static bool ggml_cuda_same_or_disjoint(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 == b0 || a0 + ggml_nbytes(a) <= b0 || b0 + ggml_nbytes(b) <= a0;
}

// one sequence: get_rows(conv state) -> concat(state, x^T) -> K x cpy(last columns -> cache slot) -> ssm_conv -> silu
// runs as one kernel that reads and writes the cache rows directly (ggml_cuda_op_ssm_conv_state).
// p100-series: K = n_rs_seq + 1 rollback slots (slot s ends s tokens earlier, [TAG_RECURRENT_ROLLBACK_SPLITS]); each slot copy may
// go through a cont of its view (qwen4exp's build_conv_state_at); x may be a strided view (qwen4exp's merged qkv|z matmul); since #30878 qwen35's
// slots arrive as one set_rows over overlapping windows instead (matched below)
// rs_s_slot_rev is a host input: the scheduler hands the CUDA graph its copy, named "<backend>#rs_s_slot_rev#<n>"
static bool ggml_cuda_is_slot_rev(const ggml_tensor * t) {
    const char * p = strstr(t->name, "rs_s_slot_rev");
    if (p == nullptr) {
        return false;
    }
    const char e = p[strlen("rs_s_slot_rev")];
    return (p == t->name && e == '\0') || (p > t->name && p[-1] == '#' && e == '#');
}

// since #31660 build_conv_state_store builds the slot order in the graph, per conv layer:
// rev = view_1d(cast_i32(scale_bias(arange(0, K, 1), -1, K - 1)), Kw at offset K - Kw) = {Kw - 1, ..., 0}.
// On a match, chain = the arange / scale / cast nodes behind rev.
static bool ggml_cuda_is_slot_order(const ggml_tensor * rev, int64_t K, int64_t Kw, const ggml_tensor * chain[3]) {
    const ggml_tensor * cast = rev->view_src;
    if (rev->op != GGML_OP_VIEW || cast == nullptr || rev->src[0] != cast || rev->type != GGML_TYPE_I32 || ggml_nelements(rev) != Kw ||
        rev->view_offs != (size_t) (K - Kw) * sizeof(int32_t) ||
        cast->op != GGML_OP_CPY || cast->type != GGML_TYPE_I32 || !ggml_is_contiguous(cast) || ggml_nelements(cast) != K) {
        return false;
    }
    const ggml_tensor * scale = cast->src[0];
    if (scale->op != GGML_OP_SCALE || scale->type != GGML_TYPE_F32 || ggml_nelements(scale) != K ||
        ggml_get_op_params_f32(scale, 0) != -1.0f || ggml_get_op_params_f32(scale, 1) != (float) (K - 1)) {
        return false;
    }
    const ggml_tensor * ar = scale->src[0];
    if (ar->op != GGML_OP_ARANGE || ar->type != GGML_TYPE_F32 || ggml_nelements(ar) != K ||
        ggml_get_op_params_f32(ar, 0) != 0.0f || ggml_get_op_params_f32(ar, 1) != (float) K || ggml_get_op_params_f32(ar, 2) != 1.0f) {
        return false;
    }
    chain[0] = ar;
    chain[1] = scale;
    chain[2] = cast;
    return true;
}

static int ggml_cuda_try_ssm_conv_state_fusion(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    constexpr int max_slots = 8;
    // old form: node i = get_rows(conv cache, ids) of a single row (one sequence, so no other sequence writes the rows we read),
    // the concat reads a view of it. Since #30139 (build_rs from_cache) node i = the concat itself, which reads a view of the cache
    // row at rs_head (the empty gather / move in front are skipped; a real move runs before node i, so the row is up to date).
    const bool in_cache = cgraph->nodes[i]->op == GGML_OP_CONCAT;
    const ggml_tensor * rows = in_cache ? nullptr : cgraph->nodes[i];
    if (!in_cache && (rows->op != GGML_OP_GET_ROWS || rows->type != GGML_TYPE_F32 || rows->src[0]->type != GGML_TYPE_F32 ||
        rows->src[1]->type != GGML_TYPE_I32 || ggml_nrows(rows) != 1 || rows->src[0]->nb[0] != sizeof(float))) {
        return 0;
    }

    int idx[2*max_slots + 3];
    const int n_idx = ggml_cuda_next_real_nodes(cgraph, i, idx, 2*max_slots + 3);
    if (n_idx < (in_cache ? 3 : 4)) {
        return 0;
    }
    const ggml_tensor * concat = in_cache ? cgraph->nodes[i] : cgraph->nodes[idx[0]];
    if (concat->op != GGML_OP_CONCAT) {
        return 0;
    }

    // concat(state, transpose(x), dim 0): [d_conv - 1 + n_t, nr, 1]
    const ggml_tensor * st = concat->src[0];
    const ggml_tensor * xt = concat->src[1];
    const ggml_tensor * st_base = in_cache ? st->view_src : rows;
    if (ggml_get_op_params_i32(concat, 0) != 0 || concat->type != GGML_TYPE_F32 || !ggml_is_contiguous(concat) ||
        st_base == nullptr || st->view_src != st_base || !ggml_is_contiguous(st) || st->ne[2] != 1 || st->type != GGML_TYPE_F32 ||
        (in_cache ? (st_base->op != GGML_OP_NONE || st_base->type != GGML_TYPE_F32 || st_base->nb[0] != sizeof(float))
                  : (st->view_offs != 0 || ggml_nelements(st) != ggml_nelements(rows))) ||
        xt->op != GGML_OP_TRANSPOSE) {
        return 0;
    }
    // the slot stores follow the concat: idx[1] in the old form (idx[0] = the concat), idx[0] when node i is the concat
    const int jbase = in_cache ? 0 : 1;
    const ggml_tensor * x = xt->src[0];
    const int64_t n_t = x->ne[1];
    const int64_t nr  = x->ne[0];
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[2] != 1 || x->ne[3] != 1 || st->ne[1] != nr ||
        n_t > 32 || nr % 128 != 0) {
        return 0;
    }

    // the slot copies: [cont] cpy(view of d_conv - 1 columns of concat, cache row of the slot); slot s ends s tokens earlier and
    // starts at column max(0, n_t - s). qwen35's build_conv_state emits slot K-1 first, qwen4exp's build_conv_state_at slot 0 first
    const int64_t nc = st->ne[0] + 1; // d_conv
    const ggml_tensor * cache = in_cache ? st_base : (rows->src[0]->view_src ? rows->src[0]->view_src : rows->src[0]);
    size_t  offs[max_slots];
    float * dsts[max_slots];
    int K = 0;
    int j = jbase;
    while (j < n_idx && K < max_slots) {
        const ggml_tensor * n = cgraph->nodes[idx[j]];
        const ggml_tensor * cont = nullptr;
        if (n->op == GGML_OP_CONT && j + 1 < n_idx) {
            cont = n;
            n = cgraph->nodes[idx[j + 1]];
        }
        if (n->op != GGML_OP_CPY) {
            break;
        }
        const ggml_tensor * last = cont ? cont->src[0] : n->src[0];
        const ggml_tensor * dst  = n->src[1];
        if (cont && (n->src[0] != cont || cont->type != GGML_TYPE_F32 || !ggml_are_same_shape(cont, last))) {
            return 0;
        }
        if (last->view_src != concat || last->ne[0] != nc - 1 || last->ne[1] != nr || last->ne[2] != 1 ||
            last->nb[0] != sizeof(float) || last->nb[1] != concat->nb[1] || dst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(dst) || ggml_nelements(dst) != (nc - 1) * nr || dst->view_src != cache) {
            return 0;
        }
        offs[K] = last->view_offs;
        dsts[K] = (float *) dst->data;
        K++;
        j += cont ? 2 : 1;
    }
    // delta_net_base's build_conv_state with rollback slots (#30878): one set_rows(slots, windows, rs_s_slot_rev) instead of the
    // copies. windows = Kw overlapping (one element apart) views of concat starting at column n_t - (Kw - 1), Kw = min(n_t + 1, K);
    // rs_s_slot_rev = {Kw - 1, ..., 0} (filled on the host; the graph sees the scheduler's copy), so slot s gets the columns starting
    // at n_t - s; slots >= Kw are not written. Matched as Kw slots, which the kernel writes the same way.
    // Since #31660 every rollback arch (qwen4exp too) stores this way with Kw = min(n_t, K), and rev is built in the graph right
    // before the set_rows (arange -> scale_bias -> cast, see ggml_cuda_is_slot_order); those nodes only feed rev and are skipped.
    const ggml_tensor * chain[3] = { nullptr, nullptr, nullptr };
    int n_chain = 0;
    if (K == 0 && j + 3 < n_idx && cgraph->nodes[idx[j]]->op == GGML_OP_ARANGE && cgraph->nodes[idx[j + 3]]->op == GGML_OP_SET_ROWS) {
        n_chain = 3;
    }
    if (K == 0 && j + n_chain < n_idx && cgraph->nodes[idx[j + n_chain]]->op == GGML_OP_SET_ROWS) {
        const ggml_tensor * sr   = cgraph->nodes[idx[j + n_chain]];
        const ggml_tensor * win  = sr->src[0];
        const ggml_tensor * rev  = sr->src[1];
        const int64_t       Kw   = win->ne[1];
        const size_t        rowb = (size_t) (nc - 1) * nr * sizeof(float);
        if (sr->type != GGML_TYPE_F32 || sr->view_src != cache || sr->ne[0] != nc - 1 || sr->ne[1] < Kw || sr->ne[2] != nr ||
            sr->ne[3] != 1 || sr->nb[0] != sizeof(float) || sr->nb[2] != (size_t) (nc - 1) * sizeof(float) ||
            sr->nb[1] % sizeof(float) != 0 || sr->nb[1] < rowb ||
            win->view_src != concat || win->type != GGML_TYPE_F32 || win->ne[0] != nc - 1 || win->ne[2] != nr || win->ne[3] != 1 ||
            win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) || win->nb[2] != concat->nb[1] ||
            Kw < 1 || Kw > max_slots || win->view_offs != (size_t) (n_t - (Kw - 1)) * sizeof(float) ||
            rev->type != GGML_TYPE_I32 || ggml_nelements(rev) != Kw) {
            return 0;
        }
        const bool host_rev  = ggml_cuda_is_slot_rev(rev) && Kw == std::min<int64_t>(n_t + 1, sr->ne[1]);
        const bool graph_rev = !host_rev && Kw == std::min<int64_t>(n_t, sr->ne[1]) && ggml_cuda_is_slot_order(rev, sr->ne[1], Kw, chain);
        if (!host_rev && !graph_rev) {
            return 0;
        }
        // the chain is either exactly the nodes between concat and the set_rows (skipped), or outside this window (runs as usual)
        if (n_chain == 3 && (!graph_rev || cgraph->nodes[idx[j]] != chain[0] || cgraph->nodes[idx[j + 1]] != chain[1] ||
                cgraph->nodes[idx[j + 2]] != chain[2])) {
            return 0;
        }
        for (int k = 0; k < Kw; ++k) {
            offs[k] = (size_t) (n_t - k) * sizeof(float);
            dsts[k] = (float *) ((char *) sr->data + k * sr->nb[1]);
        }
        K = (int) Kw;
        j += n_chain + 1;
    }
    if (K == 0 || j + 1 >= n_idx) {
        return 0;
    }
    float * slot_dst[max_slots];
    bool asc = true, desc = true;
    for (int k = 0; k < K; ++k) {
        asc  = asc  && offs[k] == (size_t) std::max<int64_t>(0, n_t - k)           * sizeof(float);
        desc = desc && offs[k] == (size_t) std::max<int64_t>(0, n_t - (K - 1 - k)) * sizeof(float);
    }
    if (!asc && !desc) {
        return 0;
    }
    for (int k = 0; k < K; ++k) {
        slot_dst[asc ? k : K - 1 - k] = dsts[k];
    }
    const ggml_tensor * conv = cgraph->nodes[idx[j]];
    ggml_tensor *       silu = cgraph->nodes[idx[j + 1]];
    const int last_idx = idx[j + 1];
    if (conv->op != GGML_OP_SSM_CONV || silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }
    // the slots are evenly spaced rows of the cache (slot s at row s * mem_size + head)
    const int64_t slot_stride = K > 1 ? (int64_t) (slot_dst[1] - slot_dst[0]) : 0;
    for (int k = 2; k < K; ++k) {
        if (slot_dst[k] - slot_dst[k - 1] != slot_stride) {
            return 0;
        }
    }

    // ssm_conv(concat, w) -> silu
    const ggml_tensor * w = conv->src[1];
    if (conv->src[0] != concat || w->type != GGML_TYPE_F32 || w->ne[0] != nc || w->ne[1] != nr ||
        nc != 4 || silu->src[0] != conv || silu->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(silu) || silu->ne[0] != nr || silu->ne[1] != n_t || silu->ne[2] != 1) {
        return 0;
    }

    // the kernel reads x[t] before it writes dst[t] for the same element: in place only with the same layout
    if (!ggml_cuda_same_or_disjoint(x, silu) || (x->data == silu->data && !ggml_is_contiguous(x))) {
        return 0;
    }

    // the skipped nodes must not be used outside of the matched nodes (the cpys / set_rows write the cache and have no users;
    // the slot-order cast is checked like any other node)
    for (int jj = i; jj < last_idx; ++jj) {
        if ((cgraph->nodes[jj]->op == GGML_OP_CPY && cgraph->nodes[jj] != chain[2]) || cgraph->nodes[jj]->op == GGML_OP_SET_ROWS) {
            continue;
        }
        if (!ggml_cuda_uses_within(cgraph, jj, i + 1, last_idx)) {
            return 0;
        }
    }

    // in_cache: the kernel reads row 0 of st (ids nullptr)
    ggml_cuda_op_ssm_conv_state(*cuda_ctx, x, w, in_cache ? st : rows->src[0], in_cache ? nullptr : rows->src[1], slot_dst[0], K,
        slot_stride, silu);
    return last_idx - i;
}

// rs_replay (#31669) conv window of one sequence, delta_net_base::build_conv_state_replay:
//   rows = get_rows(conv cache, ids) (one row: the history [channels, n_hist], window then pending columns)
//   win  = get_rows(view of rows [channels, n_hist, 1], win_cols)   (the n_conv = d_conv - 1 window columns)
//   cols = concat(win, x, dim 1)                                     [channels, n_conv + n_t, 1]
//   cpy(view of the last n_dst columns of cols, history columns 0 .. n_dst - 1 of the cache row at head)
//   cont(transpose(cols)) -> ssm_conv(w) -> silu                     (the cpy and the cont in either order)
// runs as one kernel (ggml_cuda_op_ssm_conv_replay) that reads the window from the cache and writes the tail back.
static int ggml_cuda_try_ssm_conv_replay_fusion(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    // old form: node i = rows (the gathered history row), idx[0] = win. Since #30139 (build_rs from_cache) the history is a view of
    // the cache row at rs_head (the empty gather / move in front are skipped; a real move runs before) and node i = win itself.
    const ggml_tensor * n0 = cgraph->nodes[i];
    // (win gathers n_conv = 3 columns, so it has 3 rows; the old form's history gather has one)
    const bool in_cache = n0->op == GGML_OP_GET_ROWS && n0->src[0]->view_src != nullptr && n0->src[0]->view_src->op == GGML_OP_NONE &&
        n0->src[1]->type == GGML_TYPE_I32 && n0->src[1]->ne[0] == n0->ne[1] && n0->ne[1] == 3 && ggml_nrows(n0) == 3;
    const ggml_tensor * rows = in_cache ? nullptr : n0;
    if (!in_cache && (rows->op != GGML_OP_GET_ROWS || rows->type != GGML_TYPE_F32 || rows->src[0]->type != GGML_TYPE_F32 ||
        rows->src[1]->type != GGML_TYPE_I32 || ggml_nrows(rows) != 1 || rows->src[0]->nb[0] != sizeof(float))) {
        return 0;
    }
    int idx[6];
    if (in_cache) {
        idx[0] = i;
        if (ggml_cuda_next_real_nodes(cgraph, i, idx + 1, 5, GGML_CUDA_GDN_WINDOW) != 5) {
            return 0;
        }
    } else if (ggml_cuda_next_real_nodes(cgraph, i, idx, 6, GGML_CUDA_GDN_WINDOW) != 6) {
        return 0;
    }
    const ggml_tensor * win    = cgraph->nodes[idx[0]];
    const ggml_tensor * concat = cgraph->nodes[idx[1]];
    if (win->op != GGML_OP_GET_ROWS || concat->op != GGML_OP_CONCAT) {
        return 0;
    }
    const ggml_tensor * hist     = win->src[0];
    const ggml_tensor * win_cols = win->src[1];
    const int64_t nr     = hist->ne[0];
    const int64_t n_conv = win->ne[1];
    const ggml_tensor * hist_base = in_cache ? hist->view_src : rows;
    // the history: a view of the gathered row (or of the cache row), channels first, one sequence
    if (hist_base == nullptr || hist->view_src != hist_base || hist_base->type != GGML_TYPE_F32 ||
        hist->type != GGML_TYPE_F32 || hist->nb[0] != sizeof(float) || hist->ne[2] != 1 || hist->ne[3] != 1 ||
        hist->nb[1] < (size_t) nr * sizeof(float) ||
        hist->view_offs + (hist->ne[1] - 1) * hist->nb[1] + nr * sizeof(float) > ggml_nbytes(hist_base) ||
        win_cols->type != GGML_TYPE_I32 || win_cols->ne[0] != n_conv || win_cols->nb[0] != sizeof(int32_t) ||
        win->type != GGML_TYPE_F32 || !ggml_is_contiguous(win) || win->ne[0] != nr || win->ne[2] != 1 || n_conv != 3 || nr % 128 != 0) {
        return 0;
    }
    // concat(win, x, 1)
    const ggml_tensor * x = concat->src[1];
    const int64_t n_t = x->ne[1];
    if (concat->src[0] != win || ggml_get_op_params_i32(concat, 0) != 1 || concat->type != GGML_TYPE_F32 || !ggml_is_contiguous(concat) ||
        x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[0] != nr || x->ne[2] != 1 || x->ne[3] != 1 || n_t < 1 || n_t > 32) {
        return 0;
    }
    // the tail store and the conv input, in either order
    const ggml_tensor * cpy  = cgraph->nodes[idx[2]];
    const ggml_tensor * cont = cgraph->nodes[idx[3]];
    if (cpy->op == GGML_OP_CONT && cont->op == GGML_OP_CPY) {
        std::swap(cpy, cont);
    }
    if (cpy->op != GGML_OP_CPY || cont->op != GGML_OP_CONT) {
        return 0;
    }
    const ggml_tensor * tail     = cpy->src[0];
    const ggml_tensor * hist_dst = cpy->src[1];
    const ggml_tensor * cache    = in_cache ? hist_base : (rows->src[0]->view_src ? rows->src[0]->view_src : rows->src[0]);
    const int64_t       n_dst    = tail->ne[1];
    if (tail->view_src != concat || tail->ne[0] != nr || tail->ne[2] != 1 || tail->nb[0] != sizeof(float) || tail->nb[1] != concat->nb[1] ||
        n_dst < 1 || n_dst > n_conv + n_t || tail->view_offs != (size_t) (n_conv + n_t - n_dst) * concat->nb[1] ||
        hist_dst->type != GGML_TYPE_F32 || hist_dst->view_src != cache || hist_dst->nb[0] != sizeof(float) ||
        hist_dst->ne[0] != nr || hist_dst->ne[1] != n_dst || hist_dst->ne[2] != 1 || hist_dst->nb[1] % sizeof(float) != 0 ||
        (n_dst > 1 && hist_dst->nb[1] < (size_t) nr * sizeof(float))) {
        return 0;
    }
    const ggml_tensor * tr = cont->src[0];
    if (tr->op != GGML_OP_TRANSPOSE || tr->src[0] != concat || cont->type != GGML_TYPE_F32 ||
        cont->ne[0] != n_conv + n_t || cont->ne[1] != nr || cont->ne[2] != 1) {
        return 0;
    }
    // ssm_conv(cont, w) -> silu
    const ggml_tensor * conv = cgraph->nodes[idx[4]];
    ggml_tensor *       silu = cgraph->nodes[idx[5]];
    const ggml_tensor * w    = conv->src[1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cont || w->type != GGML_TYPE_F32 || w->ne[0] != n_conv + 1 || w->ne[1] != nr ||
        w->nb[0] != sizeof(float) ||
        silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv || silu->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(silu) || silu->ne[0] != nr || silu->ne[1] != n_t || silu->ne[2] != 1) {
        return 0;
    }
    // the kernel reads x[t] before it writes dst[t] for the same element: in place only with the same layout
    if (!ggml_cuda_same_or_disjoint(x, silu) || (x->data == silu->data && !ggml_is_contiguous(x))) {
        return 0;
    }
    const int last_idx = idx[5];
    // the matched nodes and the views of them must not be used outside of the window (the cpy writes the cache and has no
    // users). Other views and empty nodes in the window compute nothing (e.g. the window-column view that the first conv
    // layer adds for every layer, build_rs's empty extra-state copy).
    const ggml_tensor * own[6] = { rows, win, concat, cont, conv, silu };
    for (int jj = i; jj < last_idx; ++jj) {
        const ggml_tensor * n = cgraph->nodes[jj];
        if (n == cpy) {
            continue;
        }
        bool mine = false;
        for (const ggml_tensor * o : own) {
            mine = mine || (o != nullptr && (n == o || (ggml_cuda_is_view_or_noop(n) && !ggml_is_empty(n) && n->view_src == o)));
        }
        if (!mine) {
            if (!ggml_cuda_is_view_or_noop(n)) {
                return 0;
            }
            continue;
        }
        if (!ggml_cuda_uses_within(cgraph, jj, i + 1, last_idx)) {
            return 0;
        }
    }

    // in_cache: the history row is row 0 at hist->view_offs of the cache (ids nullptr)
    ggml_cuda_op_ssm_conv_replay(*cuda_ctx, x, w, in_cache ? hist_base : rows->src[0], in_cache ? nullptr : rows->src[1],
            hist->view_offs, hist->nb[1], win_cols, (float *) hist_dst->data, hist_dst->nb[1], (int) n_dst, silu);
    return last_idx - i;
}

// get_rows of one recurrent state row that only feeds the state of a single-sequence gated_delta_net decode step;
// the plain recurrence then reads the row from the cache itself (the chunked prefill form needs n_tokens >= 64)
static bool ggml_cuda_gdn_state_rows_ok(const ggml_tensor * rows, const ggml_tensor * gdn) {
    const ggml_tensor * s = gdn->src[5];
    return rows->op == GGML_OP_GET_ROWS && rows->type == GGML_TYPE_F32 && rows->src[0]->type == GGML_TYPE_F32 &&
        rows->src[1]->type == GGML_TYPE_I32 && ggml_nrows(rows) == 1 && rows->src[0]->nb[0] == sizeof(float) &&
        gdn->op == GGML_OP_GATED_DELTA_NET && gdn->type == GGML_TYPE_F32 && s->view_src == rows && s->view_offs == 0 &&
        ggml_is_contiguous(s) && ggml_nelements(s) == ggml_nelements(rows) && gdn->src[2]->ne[3] == 1 &&
        gdn->src[2]->ne[2] <= 32;
}

// #30139 (build_rs from_cache: no rollback snapshots, rs_replay included): the gdn reads its state from a view of the cache row at
// rs_head; the gather in front has no rows and the move cpy none either when the states are in place (both empty -> skipped). When
// they are not in place the move is a real node right before the reader, so the matchers see it and refuse.
static bool ggml_cuda_gdn_state_cache_ok(const ggml_tensor * gdn) {
    const ggml_tensor * s = gdn->src[5];
    const ggml_tensor * c = s->view_src;
    return gdn->op == GGML_OP_GATED_DELTA_NET && gdn->type == GGML_TYPE_F32 && c != nullptr && c->op == GGML_OP_NONE &&
        c->type == GGML_TYPE_F32 && s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) && gdn->src[2]->ne[3] == 1 &&
        gdn->src[2]->ne[2] <= 32;
}

// rs_replay (#31669): the gdn also reads the pending k, v and gate|beta of its cells (src[6..8]), gathered by three get_rows
// with the state's row ids right before it. The fused paths run those gathers as they are (the kernel stores the new tokens'
// inputs into the same cache rows in the same launch, so reading the rows directly would race) and only fold the rest.
static bool ggml_cuda_gdn_pending_rows_ok(const ggml_cgraph * cgraph, const int * idx, const ggml_tensor * rows, const ggml_tensor * gdn) {
    if (gdn->src[6] == nullptr || gdn->src[7] == nullptr || gdn->src[8] == nullptr) {
        return false;
    }
    bool seen[3] = {};
    // rows == nullptr: the state is read from the cache (#30139); the three gathers then must share the first one's ids
    const ggml_tensor * ids = rows ? rows->src[1] : cgraph->nodes[idx[0]]->src[1];
    for (int c = 0; c < 3; ++c) {
        const ggml_tensor * pr = cgraph->nodes[idx[c]];
        if (pr->op != GGML_OP_GET_ROWS || pr->type != GGML_TYPE_F32 || ids == nullptr || pr->src[1]->type != GGML_TYPE_I32 ||
            pr->src[1]->data != ids->data || !ggml_are_same_shape(pr->src[1], ids)) {
            return false;
        }
        int which = -1;
        for (int k = 0; k < 3; ++k) {
            const ggml_tensor * p = gdn->src[6 + k];
            if (p == pr || p->view_src == pr) {
                which = k;
            }
        }
        if (which < 0 || seen[which]) {
            return false;
        }
        seen[which] = true;
    }
    return true;
}

static void ggml_cuda_gdn_set_state_rows(ggml_cuda_gated_delta_net_fused_cache & cache, const ggml_tensor * rows) {
    cache.state_src        = (const float *) rows->src[0]->data;
    cache.state_ids        = (const int *) rows->src[1]->data;
    cache.state_row_stride = rows->src[0]->nb[1] / sizeof(float);
}

// p100-series diagnostic: GGML_CUDA_GDN_DEBUG=<n> logs (stderr) the first n refusals / hits of the GDN decode matchers with <= 8 tokens
static bool ggml_cuda_gdn_dbg(const char * what, int line, const ggml_tensor * gdn) {
    static const int lim = [] { const char * e = getenv("GGML_CUDA_GDN_DEBUG"); return e ? atoi(e) : 0; }();
    static std::atomic<int> n{0};
    if (lim > 0 && gdn != nullptr && gdn->src[2]->ne[2] <= 8 && n.fetch_add(1) < lim) {
        fprintf(stderr, "GDN_DEBUG %s line %d n_tokens %lld gdn %s\n", what, line, (long long) gdn->src[2]->ne[2], gdn->name);
    }
    return false;
}
#define GDN_REFUSE(gdn) do { ggml_cuda_gdn_dbg("refuse", __LINE__, (gdn)); return 0; } while (0)

// p100-series hardening (fork check 11-30, Kmic 72a97be54 bug class): the fused GDN kernels read the state row ids
// (rows->src[1]) when they start, after the nodes the fusion still runs (pending gathers) and while they write their own output.
// The ids are a view of the scheduler's s_copy input, which stays allocated for the whole graph today, so this never fires; if a
// future graph lets the allocator plan one of those nodes over the ids, the fusion refuses (the unfused path gathers the state
// itself, outputs unchanged) and the log names the gdn once.
static bool ggml_cuda_gdn_ids_overlap(const ggml_tensor * ids, const ggml_tensor * t, const ggml_tensor * gdn) {
    const char * a0 = (const char *) ids->data;
    const char * t0 = (const char *) t->data;
    if (!(a0 < t0 + ggml_nbytes(t) && t0 < a0 + ggml_nbytes(ids))) {
        return false;
    }
    static std::atomic<int> n{0};
    if (n.fetch_add(1) < 4) {
        GGML_LOG_WARN("%s: %s (written by the fused span) overlaps the state ids of %s -> GDN state fusion refused\n", __func__,
                      t->name, gdn->name);
    }
    ggml_cuda_gdn_dbg("state-ids-overlap", __LINE__, gdn);
    return true;
}

// get_rows(recurrent state) [-> the 3 rs_replay pending get_rows] -> gated_delta_net
static int ggml_cuda_try_gdn_state_fusion(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    int nx[4];
    if (cgraph->nodes[i]->op != GGML_OP_GET_ROWS) {
        return 0;
    }
    const int n = ggml_cuda_next_real_nodes(cgraph, i, nx, 4, GGML_CUDA_GDN_WINDOW);
    int gi = 0;
    if (n < 1) {
        return 0;
    }
    if (cgraph->nodes[nx[0]]->op != GGML_OP_GATED_DELTA_NET) {
        if (n < 4 || cgraph->nodes[nx[3]]->op != GGML_OP_GATED_DELTA_NET) {
            return 0;
        }
        gi = 3;
    }
    const int g_idx = nx[gi];
    ggml_tensor * gdn = cgraph->nodes[g_idx];
    if (!ggml_cuda_gdn_state_rows_ok(cgraph->nodes[i], gdn)) {
        GDN_REFUSE(gdn);
    }
    const bool replay = gdn->src[6] != nullptr;
    if (replay != (gi == 3) || (replay && !ggml_cuda_gdn_pending_rows_ok(cgraph, nx, cgraph->nodes[i], gdn))) {
        GDN_REFUSE(gdn);
    }
    for (int j = i; j < g_idx; ++j) {
        if (!ggml_cuda_uses_within(cgraph, j, i + 1, g_idx)) {
            GDN_REFUSE(gdn);
        }
    }

    for (int c = 0; c <= gi; ++c) {   // the pending gathers and the gdn's own output
        if (ggml_cuda_gdn_ids_overlap(cgraph->nodes[i]->src[1], cgraph->nodes[nx[c]], gdn)) {
            return 0;
        }
    }

    ggml_cuda_gated_delta_net_fused_cache cache;
    const int skip = ggml_cuda_try_gdn_cache_fusion(cgraph, g_idx, cache);
    for (int c = 0; c < gi; ++c) {
        ggml_cuda_compute_forward(*cuda_ctx, cgraph->nodes[nx[c]]);
    }
    ggml_cuda_gdn_dbg(cache.in_dst[0] ? "state-hit(in_dst)" : "state-hit(no in_dst)", __LINE__, gdn);
    ggml_cuda_gdn_set_state_rows(cache, cgraph->nodes[i]);
    ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, gdn, cache);
    return g_idx - i + skip;
}

// the decode pre-ops of gated_delta_net (S_v = 128, one sequence) run inside its kernel:
// q, k: scale(rms_norm(x)) (build_gdn_l2_norm), g = softplus(alpha + dt) * A, beta = sigmoid(b), state = get_rows(cache)
static int ggml_cuda_try_gdn_fusion(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (cgraph->nodes[i]->op != GGML_OP_RMS_NORM || ggml_cuda_info().devices[cuda_ctx->device].warp_size != 32) {
        return 0;
    }
    int idx[13];
    idx[0] = i;
    const int n_next = ggml_cuda_next_real_nodes(cgraph, i, idx + 1, 12, GGML_CUDA_GDN_WINDOW);
    if (n_next < 8) {
        return 0;
    }
    // the gdn at 9 (state get_rows at 8) or 12 (rs_replay: the 3 pending get_rows between the state get_rows and the gdn);
    // since #30139 the state comes from the cache without a gather: the gdn at 8, or 11 behind the pending gathers
    int gi = -1;
    for (const int c : { 8, 9, 11, 12 }) {
        if (c <= n_next && cgraph->nodes[idx[c]]->op == GGML_OP_GATED_DELTA_NET) {
            gi = c;
            break;
        }
    }
    if (gi < 0) {
        for (int c = 1; c <= n_next; ++c) {
            if (cgraph->nodes[idx[c]]->op == GGML_OP_GATED_DELTA_NET) {   // a gdn in reach, not where the matcher expects it
                char ops[512] = "";
                for (int d = 0; d <= n_next; ++d) {
                    const size_t l = strlen(ops);
                    snprintf(ops + l, sizeof(ops) - l, "%s%s(%s)", d ? " " : "", ggml_op_desc(cgraph->nodes[idx[d]]), cgraph->nodes[idx[d]]->name);
                }
                ggml_cuda_gdn_dbg(ops, __LINE__, cgraph->nodes[idx[c]]);
                break;
            }
        }
        return 0;
    }
    const ggml_tensor * rq   = cgraph->nodes[idx[0]];
    const ggml_tensor * sq   = cgraph->nodes[idx[1]];
    const ggml_tensor * rk   = cgraph->nodes[idx[2]];
    const ggml_tensor * sk   = cgraph->nodes[idx[3]];
    const ggml_tensor * add  = cgraph->nodes[idx[4]];
    const ggml_tensor * sp   = cgraph->nodes[idx[5]];
    const ggml_tensor * mul  = cgraph->nodes[idx[6]];
    const ggml_tensor * sig  = cgraph->nodes[idx[7]];
    const bool          in_cache = gi == 8 || gi == 11;
    const ggml_tensor * rows = in_cache ? nullptr : cgraph->nodes[idx[8]];
    const int           p0   = in_cache ? 8 : 9; // first node the fusion still runs (a pending gather, or the gdn)
    ggml_tensor *       gdn  = cgraph->nodes[idx[gi]];

    if (!(in_cache ? ggml_cuda_gdn_state_cache_ok(gdn) : ggml_cuda_gdn_state_rows_ok(rows, gdn)) ||
        gdn->src[2]->ne[0] != 128 || gdn->src[3]->ne[0] != 1) {
        GDN_REFUSE(gdn);
    }
    const bool replay = gdn->src[6] != nullptr;
    if (replay != (gi == p0 + 3) || (replay && !ggml_cuda_gdn_pending_rows_ok(cgraph, idx + p0, rows, gdn))) {
        GDN_REFUSE(gdn);
    }

    // q and k: scale(rms_norm(x), 1/sqrt(128)) over 128 columns, same eps and scale
    const ggml_tensor * q = rq->src[0];
    const ggml_tensor * k = rk->src[0];
    if (rk->op != GGML_OP_RMS_NORM || sq->op != GGML_OP_SCALE || sk->op != GGML_OP_SCALE || sq->src[0] != rq ||
        sk->src[0] != rk || gdn->src[0] != sq || gdn->src[1] != sk || rq->type != GGML_TYPE_F32 ||
        rk->type != GGML_TYPE_F32 || sq->type != GGML_TYPE_F32 || sk->type != GGML_TYPE_F32 ||
        q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 || q->ne[0] != 128 || !ggml_are_same_shape(q, k) ||
        !ggml_are_same_stride(q, k) || !ggml_is_contiguous_rows(q) ||
        ggml_get_op_params_f32(rq, 0) != ggml_get_op_params_f32(rk, 0) ||
        ggml_get_op_params_f32(sq, 0) != ggml_get_op_params_f32(sk, 0) ||
        ggml_get_op_params_f32(sq, 1) != 0.0f || ggml_get_op_params_f32(sk, 1) != 0.0f) {
        GDN_REFUSE(gdn);
    }

    // g = softplus(alpha + dt) * A with dt and A per head; alpha and b may be strided views (qwen4exp's merged beta|alpha matmul)
    const ggml_tensor * alpha = add->src[0];
    const ggml_tensor * dt    = add->src[1];
    const ggml_tensor * A     = mul->src[1];
    const int64_t       H     = gdn->src[2]->ne[1];
    if (add->op != GGML_OP_ADD || sp->op != GGML_OP_UNARY || ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS ||
        mul->op != GGML_OP_MUL || sp->src[0] != add || mul->src[0] != sp || gdn->src[3]->view_src != mul ||
        alpha->type != GGML_TYPE_F32 || dt->type != GGML_TYPE_F32 || A->type != GGML_TYPE_F32 ||
        add->type != GGML_TYPE_F32 || sp->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
        alpha->nb[0] != sizeof(float) || alpha->ne[0] != H || alpha->ne[1] != gdn->src[2]->ne[2] ||
        ggml_nrows(alpha) != gdn->src[2]->ne[2] * gdn->src[2]->ne[3] || ggml_nelements(alpha) != ggml_nelements(gdn->src[3]) ||
        !ggml_is_contiguous(dt) || ggml_nelements(dt) != H || !ggml_is_contiguous(A) || ggml_nelements(A) != H ||
        !ggml_are_same_shape(alpha, add) || !ggml_are_same_shape(alpha, mul)) {
        GDN_REFUSE(gdn);
    }

    // beta = sigmoid(b)
    const ggml_tensor * b = sig->src[0];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || gdn->src[4] != sig ||
        sig->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || b->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(b, sig)) {
        GDN_REFUSE(gdn);
    }

    ggml_cuda_gated_delta_net_fused_cache cache;
    const int skip = ggml_cuda_try_gdn_cache_fusion(cgraph, idx[gi], cache);
    // rs_replay: k, g and beta also feed the pending-input stores after the gdn; only when the kernel writes them (the stores
    // are fused: in_dst) may the pre-ops vanish, and then those stores count as uses inside the fused span
    if (replay && cache.in_dst[0] == nullptr) {
        GDN_REFUSE(gdn);
    }
    const int hi = replay ? idx[gi] + skip : idx[gi];
    for (int j = i; j < idx[gi]; ++j) {
        if (!ggml_cuda_uses_within(cgraph, j, i + 1, hi)) {
            GDN_REFUSE(gdn);
        }
    }

    // the nodes this fusion still runs (the pending gathers, the state gather under mask bit 32, and the gdn's own output) write buffers
    // the allocator may have planned over inputs that are dead in the unfused order (alpha after the add, b after the sigmoid, q / k
    // after their norms; GRB3: b on nearly every Swift layer). Such an input is copied to pool scratch before those nodes run and the
    // kernel reads the copy (same bytes -> bit-exact). GGML_CUDA_GDN_DEBUG logs "preop-stash"; GGML_CUDA_GDN_FUSE_MASK bit 64 refuses
    // the fusion instead (A/B aid), bit 128 stashes every input (op-test aid).
    ggml_tensor stash_t[4];
    const ggml_tensor * ins[4] = { q, k, alpha, b };
    ggml_cuda_pool_alloc<char> stash_buf[4];  // allocated in index order, freed in reverse (LIFO for the VMM pool)
    {
        static const int ovl_mask = [] { const char * e = getenv("GGML_CUDA_GDN_FUSE_MASK"); return e ? atoi(e) : 31; }();
        auto overl = [](const ggml_tensor * a, const ggml_tensor * t) {
            const char * a0 = (const char *) a->data;
            const char * t0 = (const char *) t->data;
            return a0 < t0 + ggml_nbytes(t) && t0 < a0 + ggml_nbytes(a);
        };
        bool hit[4] = { false, false, false, false };
        for (int c = 8; c <= gi; ++c) {
            if (!in_cache && c == 8 && !(ovl_mask & 32)) {
                continue;
            }
            for (int n = 0; n < 4; ++n) {
                hit[n] = hit[n] || (ovl_mask & 128) || overl(cgraph->nodes[idx[c]], ins[n]);
            }
            // the kernel reads the state through the ids unless the state is in the cache or gathered by its own get_rows (bit 32)
            if (!in_cache && !(ovl_mask & 32) && ggml_cuda_gdn_ids_overlap(rows->src[1], cgraph->nodes[idx[c]], gdn)) {
                return 0;
            }
        }
        static const char * names[4] = { "preop-stash(q)", "preop-stash(k)", "preop-stash(alpha)", "preop-stash(b)" };
        for (int n = 0; n < 4; ++n) {
            if (!hit[n]) {
                continue;
            }
            ggml_cuda_gdn_dbg(names[n], __LINE__, gdn);
            if (ovl_mask & 64) {
                return 0;
            }
            const size_t nb = ggml_nbytes(ins[n]);
            stash_buf[n].alloc(cuda_ctx->pool(), nb);
            CUDA_CHECK(cudaMemcpyAsync(stash_buf[n].get(), ins[n]->data, nb, cudaMemcpyDeviceToDevice, cuda_ctx->stream()));
            stash_t[n]      = *ins[n];
            stash_t[n].data = stash_buf[n].get();
            ins[n]          = &stash_t[n];
        }
    }

    for (int c = p0; c < gi; ++c) {
        ggml_cuda_compute_forward(*cuda_ctx, cgraph->nodes[idx[c]]);
    }
    // GGML_CUDA_GDN_FUSE_MASK bit 32 (bisect aid): keep the pre-ops in the kernel but gather the state with its own get_rows
    // (in_cache: the kernel reads src[5], the cache view, as the unfused gdn does)
    static const bool preop_rows_copy = [] { const char * e = getenv("GGML_CUDA_GDN_FUSE_MASK"); return e && (atoi(e) & 32); }();
    if (in_cache) {
        // state_ids stays null
    } else if (preop_rows_copy) {
        ggml_cuda_compute_forward(*cuda_ctx, cgraph->nodes[idx[8]]);
    } else {
        ggml_cuda_gdn_set_state_rows(cache, rows);
    }
    cache.q        = ins[0];
    cache.k        = ins[1];
    cache.alpha    = ins[2];
    cache.b        = ins[3];
    cache.dt       = (const float *) dt->data;
    cache.A        = (const float *) A->data;
    cache.l2_eps   = ggml_get_op_params_f32(rq, 0);
    cache.l2_scale = ggml_get_op_params_f32(sq, 0);
    ggml_cuda_gdn_dbg("preop-hit", __LINE__, gdn);
    ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, gdn, cache);
    return idx[gi] - i + skip;
}

// rms_norm -> mul(w) -> silu(z) * (gated norm, build_norm_gated); one thread reads x[i], z[i] before it writes dst[i].
// p100-series: also sigmoid(z) (qwen4exp) and a strided z (a view of qwen4exp's merged qkv|z matmul)
static int ggml_cuda_try_rms_norm_mul_gated_fusion(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * rn = cgraph->nodes[i];
    int idx[3];
    if (rn->op != GGML_OP_RMS_NORM || ggml_cuda_next_real_nodes(cgraph, i, idx, 3) != 3) {
        return 0;
    }
    const ggml_tensor * mul  = cgraph->nodes[idx[0]];
    const ggml_tensor * gate = cgraph->nodes[idx[1]];
    ggml_tensor *       out  = cgraph->nodes[idx[2]];
    const ggml_tensor * x    = rn->src[0];
    const bool sigmoid_gate = gate->op == GGML_OP_UNARY && ggml_get_unary_op(gate) == GGML_UNARY_OP_SIGMOID;
    if (mul->op != GGML_OP_MUL || gate->op != GGML_OP_UNARY ||
        (ggml_get_unary_op(gate) != GGML_UNARY_OP_SILU && !sigmoid_gate) ||
        out->op != GGML_OP_MUL || mul->src[0] != rn ||
        !((out->src[0] == mul && out->src[1] == gate) || (out->src[0] == gate && out->src[1] == mul))) {
        return 0;
    }
    const ggml_tensor * w = mul->src[1];
    const ggml_tensor * z = gate->src[0];
    if (x->type != GGML_TYPE_F32 || rn->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
        z->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32 || x->ne[0] >= 1024 ||
        !ggml_is_contiguous(x) || z->nb[0] != sizeof(float) || !ggml_is_contiguous(w) || !ggml_is_contiguous(out) ||
        ggml_nelements(w) != x->ne[0] || !ggml_are_same_shape(x, z) || !ggml_are_same_shape(x, out) ||
        !ggml_cuda_same_or_disjoint(x, out) || !ggml_cuda_same_or_disjoint(z, out) ||
        (z->data == out->data && !ggml_is_contiguous(z))) {
        return 0;
    }
    for (int j = i; j < idx[2]; ++j) {
        if (!ggml_cuda_uses_within(cgraph, j, i + 1, idx[2])) {
            return 0;
        }
    }
    ggml_cuda_op_rms_norm_mul_gated(*cuda_ctx, rn, w, z, out, sigmoid_gate);
    return idx[2] - i;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.norm_bias       = false;
    args.n_groups        = 0;
    args.n_group_used    = 0;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        const ggml_tensor * selection = nodes[node_idx - 2];
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == selection) {
            args.prob_bias = true;
            selection = nodes[node_idx];
            node_idx++;
        }

        if (ggml_cuda_topk_moe_group_fusion(cgraph, node_idx, selection, args)) {
            node_idx += (int) std::size(topk_moe_group_pattern);
            selection = nodes[node_idx - 1];
        }

        // RESHAPE/ADD/group mask -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT || nodes[node_idx]->src[0] != selection) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }

        // kept groups must hold all used experts
        if (args.n_groups > 0 && nodes[node_idx]->ne[0] > args.n_group_used * (probs_reshaped->ne[1] / args.n_groups)) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP|SCALE->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // the sum is clamped from below, or a SCALE with scale 1 adds a bias (DeepSeek-V4.1, Inkling 2)
        const ggml_tensor * denom = node_idx < n_nodes ? nodes[node_idx] : nullptr;
        const bool is_clamp = denom && denom->op == GGML_OP_CLAMP;
        const bool is_bias  = denom && denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) == 1.0f;
        if ((!is_clamp && !is_bias) || denom->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }
        args.norm_bias = is_bias;
        node_idx++;

        // DIV <- CLAMP|SCALE, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
// may_alias is a src that the fused kernel reads completely before it writes over it,
// a contiguous src with the same type, data and size as may_alias (e.g. a reshape of it) is skipped too
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const ggml_tensor * may_alias = nullptr) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == may_alias ||
                    (may_alias && src->data == may_alias->data && src->type == may_alias->type &&
                     ggml_nbytes(src) == ggml_nbytes(may_alias) && ggml_is_contiguous(src) && ggml_is_contiguous(may_alias))) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// p100-series: the fused top-k MoE router rounds differently from the unfused softmax / argsort / get_rows / norm chain, and for
// batches of more than TOPK_MOE_ROWS_PER_BLOCK rows the fusion was refused whenever its outputs overlapped a live input -- so which
// path ran depended on where the allocator put the router logits. Flash-Next's output then changed with buffer placement (first
// request after load != later ones; upstream #31243 moved the layout). Instead of falling back, stage the outputs in pool memory and
// copy them into place after the kernel has read everything: always fused, placement-independent. GGML_CUDA_TOPK_MOE_STAGE=0 = old
// fallback.
static bool ggml_cuda_topk_moe_fused_or_staged(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx, int n_ops,
                                               const int * out_nodes, const ggml_tensor * logits, ggml_tensor * weights, ggml_tensor * ids,
                                               const ggml_tensor * clamp, const ggml_tensor * scale, const ggml_tensor * bias,
                                               const ggml_cuda_topk_moe_args & args) {
    // one block reads all logits before it writes, so logits may alias the out nodes (#34089 passes this as may_alias)
    const ggml_tensor * logits_may_alias = ggml_nrows(cgraph->nodes[node_idx]) <= TOPK_MOE_ROWS_PER_BLOCK ? cgraph->nodes[node_idx]->src[0] : nullptr;
    if (ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, n_ops, out_nodes, 2, logits_may_alias)) {
        ggml_cuda_op_topk_moe(ctx, logits, weights, ids, clamp, scale, bias, args);
        return true;
    }
    static const bool stage = [] { const char * e = getenv("GGML_CUDA_TOPK_MOE_STAGE"); return !e || atoi(e) != 0; }();
    if (!stage) {
        return false;
    }
    // ids is a view into the argsort-shaped buffer (row stride n_expert): copy its whole span, which the unfused argsort writes too
    const size_t nb_w = ggml_nbytes(weights);
    const size_t nb_i = ggml_nbytes(ids);
    ggml_cuda_pool_alloc<char> w_tmp(ctx.pool(), nb_w);
    ggml_cuda_pool_alloc<char> i_tmp(ctx.pool(), nb_i);
    ggml_tensor w_staged = *weights;
    ggml_tensor i_staged = *ids;
    w_staged.data = w_tmp.ptr;
    i_staged.data = i_tmp.ptr;
    ggml_cuda_op_topk_moe(ctx, logits, &w_staged, &i_staged, clamp, scale, bias, args);
    CUDA_CHECK(cudaMemcpyAsync(weights->data, w_tmp.ptr, nb_w, cudaMemcpyDeviceToDevice, ctx.stream()));
    CUDA_CHECK(cudaMemcpyAsync(ids->data,     i_tmp.ptr, nb_i, cudaMemcpyDeviceToDevice, ctx.stream()));
    return true;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            // mmvq quantizes src1 into a pool buffer before the matmul writes, so the output may overlap src1
            const bool src1_quantized = !ggml_cuda_should_fuse_mul_mat_vec_f(ffn_up, ffn_gate) && ggml_cuda_should_fuse_mul_mat_vec_q(ffn_up);
            int out_nodes[] = { node_idx + 2 };
            // p100-series: with quantized dense weights the fused launch is MMVQ (integer path) or the Pascal h1 / hybrid kernels, which
            // read a q8_1 / fp16 copy of the shared activation made by an earlier kernel, never src1 itself -> the GLU output may reuse
            // src1's buffer (the allocator does exactly that once gate/up are its last readers). #34089's src1_quantized does not cover
            // it: ggml_cuda_should_fuse_mul_mat_vec_q() refuses q4_0 / q8_0 on Pascal (h1 GLU path), so gemma4's dense GEGLU FFN was
            // rejected again (Q53 census: mmvq_h1_q_glu gone, +34k mmvq_h1_q + 17k gelu launches)
            const bool p100_dense_q = is_equal(mul_mat_glu_ops, ops) && ggml_is_quantized(ffn_up->src[0]->type) &&
                                      ffn_up->src[1] == ffn_gate->src[1];
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1,
                                                        src1_quantized || p100_dense_q ? ffn_up->src[1] : nullptr);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            // a block reads its row before it writes it, so the output may be the norm input itself but must not overlap it otherwise
            const ggml_tensor * x = rms_norm->src[0];
            const bool x_in_place = x->data == rope->data && ggml_are_same_stride(x, rope);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, x_in_place ? x : nullptr);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == scale_out->type &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    // scale_out*sigmoid(post) as the hc_post weights (qwen4exp hc_combine when inject was already scaled in hc_mix)
    // (= upstream #33707, merged via #34062; p100-series ports it since v5.4x, off with GGML_CUDA_HC_FUSE bit 1 clear)
    std::initializer_list<enum ggml_op> hc_post_gate_ops_3 = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops_3, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 1];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 2, 1}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            sigmoid->src[0]->type == scale_out->type &&
            ggml_are_same_shape(sigmoid->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor * norm   = cgraph->nodes[node_idx];
        const ggml_tensor * mul    = cgraph->nodes[node_idx + 1];
        const ggml_tensor * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        if (norm->src[0]->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32 || !ggml_is_vector(weight) || weight->ne[0] != norm->ne[0] ||
            !ggml_is_contiguous(weight)) {
            return false;
        }
        if (ops.size() == 3) {
            const ggml_tensor * add  = cgraph->nodes[node_idx + 2];
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            if (ops.begin()[2] != GGML_OP_ADD || add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
                !ggml_is_vector(bias) || bias->ne[0] != norm->ne[0] || !ggml_is_contiguous(bias)) {
                return false;
            }
        }
        return true;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        // p100-series: our rms_norm kernels (norm.cu) are F32 only
        if (type != GGML_TYPE_F32 || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// fused op chains of the Inkling 2 graph (inkling2.cuh, ggml_cuda_op_l2_clip)

static bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

// a dimension of src broadcasts to dst if it is 1 or equal
static bool ggml_cuda_can_bcast_to(const ggml_tensor * src, const ggml_tensor * dst, int first_dim) {
    for (int d = first_dim; d < GGML_MAX_DIMS; ++d) {
        if (src->ne[d] != 1 && src->ne[d] != dst->ne[d]) {
            return false;
        }
    }
    return true;
}

// [MUL by a per-column weight] -> L2_NORM -> SCALE [-> MUL by a per-channel/sample factor]
static int ggml_cuda_try_fuse_l2_clip(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node  = cgraph->nodes[i];
    const bool          has_w = node->op == GGML_OP_MUL;
    if (!has_w && node->op != GGML_OP_L2_NORM) {
        return 0;
    }

    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = has_w ? node->src[1] : nullptr;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return 0;
    }
    if (has_w && (!ggml_are_same_shape(x, node) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
                  w->ne[0] != x->ne[0] || !ggml_cuda_can_bcast_to(w, x, 1))) {
        return 0;
    }

    for (const bool has_f : { true, false }) {
        ggml_op ops[4];
        int     n = 0;
        if (has_w) {
            ops[n++] = GGML_OP_MUL;
        }
        ops[n++] = GGML_OP_L2_NORM;
        ops[n++] = GGML_OP_SCALE;
        if (has_f) {
            ops[n++] = GGML_OP_MUL;
        }

        if (!ggml_can_fuse(cgraph, i, ops, n)) {
            continue;
        }

        const ggml_tensor * l2  = cgraph->nodes[i + n - (has_f ? 3 : 2)];
        const ggml_tensor * sc  = cgraph->nodes[i + n - (has_f ? 2 : 1)];
        ggml_tensor *       dst = cgraph->nodes[i + n - 1];
        const ggml_tensor * f   = nullptr;

        if (l2->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || sc->src[0] != l2 || (has_w && l2->src[0] != node) ||
            !ggml_is_contiguous(dst)) {
            continue;
        }
        if (has_f) {
            f = dst->src[1];
            if (dst->src[0] != sc || f->type != GGML_TYPE_F32 || f->ne[0] != 1 || f->ne[1] != 1 || !ggml_cuda_can_bcast_to(f, dst, 2)) {
                continue;
            }
        }

        // a block reads its row before it writes it, so dst may be x itself but must not overlap it otherwise
        const bool x_in_place = x->data == dst->data && ggml_is_contiguous(x);
        if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || (w && ggml_cuda_tensors_overlap(w, dst)) ||
            (f && ggml_cuda_tensors_overlap(f, dst))) {
            continue;
        }

        ggml_cuda_op_l2_clip(*cuda_ctx, x, w, l2, sc, f, dst);
        return n - 1;
    }

    return 0;
}

// situ on the halves of a merged gate_up: SCALE -> TANH -> SCALE, SIGMOID, MUL, (up view) SCALE -> TANH -> SCALE, MUL
static int ggml_cuda_try_fuse_situ(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_VIEW,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * gate = nd[0]->src[0];
    const ggml_tensor * up   = nd[5];

    const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };

    if (ggml_get_unary_op(nd[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nd[3]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(nd[7]) != GGML_UNARY_OP_TANH ||
        nd[1]->src[0] != nd[0] || nd[2]->src[0] != nd[1] || nd[3]->src[0] != gate || !is_mul_of(nd[4], nd[2], nd[3]) ||
        nd[6]->src[0] != up || nd[7]->src[0] != nd[6] || nd[8]->src[0] != nd[7] || !is_mul_of(nd[9], nd[4], nd[8])) {
        return 0;
    }

    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, nd[9]) || !ggml_is_contiguous(nd[9])) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (nd[k]->type != GGML_TYPE_F32) {
            return 0;
        }
    }

    // the up view is a view of a node outside the group, it is not part of the subgraph check
    const int     idxs[]   = { i, i + 1, i + 2, i + 3, i + 4, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[3], ops[4], ops[6], ops[7], ops[8], ops[9] };
    const int     out       = i + n - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 9, ops_ext, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float s[4] = {
        ggml_get_op_params_f32(nd[0], 0), ggml_get_op_params_f32(nd[2], 0), ggml_get_op_params_f32(nd[6], 0), ggml_get_op_params_f32(nd[8], 0),
    };
    const float b[4] = {
        ggml_get_op_params_f32(nd[0], 1), ggml_get_op_params_f32(nd[2], 1), ggml_get_op_params_f32(nd[6], 1), ggml_get_op_params_f32(nd[8], 1),
    };

    ggml_cuda_op_situ(*cuda_ctx, gate, up, s, b, nd[9]);
    return n - 1;
}

// depth mix: [RMS_NORM(cur)] -> CONCAT(stack, norm) -> [REPEAT(query)] -> MUL_MAT -> SOFT_MAX, TRANSPOSE -> CONT -> MUL_MAT
static int ggml_cuda_try_fuse_depth_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node     = cgraph->nodes[i];
    const bool          has_norm = node->op == GGML_OP_RMS_NORM;

    const int j = i + (has_norm ? 1 : 0);
    if (j + 1 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * cc = cgraph->nodes[j];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 1 || (has_norm && cc->src[1] != node) ||
        (!has_norm && cc->src[1]->op != GGML_OP_RMS_NORM)) {
        return 0;
    }

    const bool has_rep = cgraph->nodes[j + 1]->op == GGML_OP_REPEAT;

    ggml_op ops[8];
    int     n = 0;
    if (has_norm) {
        ops[n++] = GGML_OP_RMS_NORM;
    }
    ops[n++] = GGML_OP_CONCAT;
    if (has_rep) {
        ops[n++] = GGML_OP_REPEAT;
    }
    ops[n++] = GGML_OP_MUL_MAT;
    ops[n++] = GGML_OP_SOFT_MAX;
    ops[n++] = GGML_OP_TRANSPOSE;
    ops[n++] = GGML_OP_CONT;
    ops[n++] = GGML_OP_MUL_MAT;

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    const ggml_tensor * rep = has_rep ? cgraph->nodes[j + 1] : nullptr;
    const ggml_tensor * mm1 = cgraph->nodes[i + n - 5];
    const ggml_tensor * sm  = cgraph->nodes[i + n - 4];
    const ggml_tensor * tr  = cgraph->nodes[i + n - 3];
    const ggml_tensor * ct  = cgraph->nodes[i + n - 2];
    ggml_tensor *       mm2 = cgraph->nodes[i + n - 1];

    const ggml_tensor * stack = cc->src[0];
    const ggml_tensor * cur   = has_norm ? node->src[0] : cc->src[1];
    const ggml_tensor * query = has_rep ? rep->src[0] : mm1->src[1];

    if (mm1->src[0] != cc || mm1->src[1] != (has_rep ? rep : query) || sm->src[0] != mm1 || sm->src[1] || sm->src[2] ||
        ggml_get_op_params_f32(sm, 1) != 0.0f || tr->src[0] != cc || ct->src[0] != tr || mm2->src[0] != sm || mm2->src[1] != ct) {
        return 0;
    }

    const int64_t ne = cur->ne[0];
    const int64_t T  = cur->ne[2];
    const int64_t B  = stack->ne[1];
    const int64_t Q  = query->ne[1];

    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ stack, cur, query, cc, mm1, sm, mm2 }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    if (cur->nb[0] != sizeof(float) || cur->ne[1] != 1 || cur->ne[3] != 1 || !ggml_is_contiguous(stack) ||
        stack->ne[0] != ne || stack->ne[2] != T || stack->ne[3] != 1 || B < 1 || B > GGML_CUDA_DEPTH_MIX_MAX_ROWS ||
        !ggml_is_contiguous(query) || query->ne[0] != ne || query->ne[2] != 1 || query->ne[3] != 1 || (!has_rep && T != 1) ||
        mm2->ne[0] != Q || mm2->ne[1] != ne || mm2->ne[2] != T || !ggml_is_contiguous(mm2)) {
        return 0;
    }

    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float eps = has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f;
    ggml_cuda_op_depth_mix(*cuda_ctx, stack, cur, has_norm, eps, query, ggml_get_op_params_f32(sm, 0), mm2);
    return n - 1;
}

// loop controller: CONCAT(cur, msg) -> RMS_NORM -> RESHAPE -> MUL_MAT(down) -> MUL_MAT(forget) -> TANH -> MUL(cur) -> SUB(cur),
// MUL_MAT(gain) -> TANH -> MUL(msg) -> ADD, optionally after the copies of msg, or of cur and msg, from columns of [k, n, T] tensors
static int ggml_cuda_try_fuse_loop_ctrl(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
        GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    // the nodes before the CONCAT: none, CONT -> RESHAPE -> RESHAPE for msg, or the same for cur, VIEW and the same for msg
    int n_pre = 0;
    if (cgraph->nodes[i]->op == GGML_OP_CONT) {
        if (i + 3 < cgraph->n_nodes && cgraph->nodes[i + 3]->op == GGML_OP_CONCAT) {
            n_pre = 3;
        } else if (i + 7 < cgraph->n_nodes && cgraph->nodes[i + 7]->op == GGML_OP_CONCAT) {
            n_pre = 7;
        } else {
            return 0;
        }
    }
    const int ic = i + n_pre;

    if (ic + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[ic + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + ic;

    const ggml_tensor * cc = nd[0];
    if (ggml_get_op_params_i32(cc, 0) != 1 || cc->src[0]->op != GGML_OP_RESHAPE || cc->src[1]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const ggml_tensor * cur  = cc->src[0]->src[0];
    const ggml_tensor * msg  = cc->src[1]->src[0];
    const ggml_tensor * down = nd[3];
    const ggml_tensor * wd   = down->src[0];
    const ggml_tensor * wf   = nd[4]->src[0];
    const ggml_tensor * wg   = nd[8]->src[0];
    ggml_tensor *       dst  = nd[11];

    if (nd[1]->src[0] != cc || nd[2]->src[0] != nd[1] || down->src[1] != nd[2] || nd[4]->src[1] != down ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_TANH || nd[5]->src[0] != nd[4] ||
        nd[6]->src[0] != nd[5] || nd[6]->src[1] != cur || nd[7]->src[0] != cur || nd[7]->src[1] != nd[6] ||
        nd[8]->src[1] != down || ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH || nd[9]->src[0] != nd[8] ||
        nd[10]->src[0] != nd[9] || nd[10]->src[1] != msg || dst->src[0] != nd[7] || dst->src[1] != nd[10]) {
        return 0;
    }

    const int64_t ne   = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = wd->ne[1];

    if (T > GGML_CUDA_LOOP_CTRL_MAX_TOKENS || !ggml_is_contiguous(cur) || !ggml_is_contiguous(msg) || !ggml_are_same_shape(cur, msg) ||
        cur->ne[2] != 1 || cur->ne[3] != 1 || !ggml_are_same_shape(cur, dst) || !ggml_is_contiguous(dst) ||
        !ggml_is_contiguous(down) || down->ne[0] != rank || down->ne[1] != T) {
        return 0;
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ cur, msg, wd, wf, wg, down, dst }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * w : { wd, wf, wg }) {
        if (!ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
            return 0;
        }
    }
    if (wd->ne[0] != 2*ne || wf->ne[0] != rank || wg->ne[0] != rank || wf->ne[1] != ne || wg->ne[1] != ne) {
        return 0;
    }

    // the subgraph without the VIEW of msg, which is a view of a tensor outside of it
    int     idxs[7 + n];
    ggml_op sub_ops[7 + n];
    int     count = 0;

    // the tensors the kernels read cur and msg from
    const ggml_tensor * cur_src = cur;
    const ggml_tensor * msg_src = msg;
    if (n_pre > 0) {
        ggml_tensor ** pre = cgraph->nodes + i;

        // pre[k] copies a [1, n, T] tensor to x, pre[k + 2] is x as the CONCAT input x3
        auto is_copy = [&](int k, const ggml_tensor * x, const ggml_tensor * x3) {
            const ggml_tensor * v = pre[k]->src[0];
            return pre[k]->op == GGML_OP_CONT && pre[k + 1] == x && x->op == GGML_OP_RESHAPE && x->src[0] == pre[k] && pre[k + 2] == x3 &&
                v->ne[0] == 1 && v->ne[1] == ne && v->ne[2] == T &&
                v->nb[1] % sizeof(float) == 0 && v->nb[2] % sizeof(float) == 0;
        };
        // the kernels read cur as it is, so it must be neither msg nor the copy of msg, which is skipped
        if (!is_copy(n_pre - 3, msg, cc->src[1]) || cur == msg || cur == pre[n_pre - 3]) {
            return 0;
        }
        msg_src = pre[n_pre - 3]->src[0];
        if (n_pre == 7) {
            if (!is_copy(0, cur, cc->src[0]) || pre[3] != msg_src || msg_src->op != GGML_OP_VIEW) {
                return 0;
            }
            cur_src = pre[0]->src[0];
        }
        for (int k = 0; k < n_pre; ++k) {
            if (pre[k]->op != GGML_OP_VIEW) {
                idxs[count]    = i + k;
                sub_ops[count] = pre[k]->op;
                count++;
            }
        }
    }
    for (int k = 0; k < n; ++k) {
        idxs[count]    = ic + k;
        sub_ops[count] = ops[k];
        count++;
    }

    // dst may be cur where the kernels read cur directly: both kernels read each element of cur before it is overwritten
    const bool in_place = cur_src == cur && dst->data == cur->data;

    // the down product is written by the first kernel and read by the second, so the output must not overlap it
    // only dst may be cur, so down is checked without may_alias
    const int outs[] = { ic + 3, ic + n - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, count, sub_ops, outs, 2) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_pre + n, &outs[0], 1) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_pre + n, &outs[1], 1, in_place ? cur : nullptr) || ggml_cuda_tensors_overlap(dst, down)) {
        return 0;
    }
    // the range check above skips the msg VIEW in the subgraph and sources without an op, so check down and dst against the columns
    for (const ggml_tensor * out : std::initializer_list<const ggml_tensor *>{ down, dst }) {
        if ((n_pre > 0 && ggml_cuda_tensors_overlap(out, msg_src)) || (n_pre == 7 && ggml_cuda_tensors_overlap(out, cur_src))) {
            return 0;
        }
    }

    ggml_cuda_op_loop_ctrl(*cuda_ctx, cur_src, msg_src, ggml_get_op_params_f32(nd[1], 0), wd, wg, wf, nd[3], dst);
    return n_pre + n - 1;
}

// short conv: CONCAT(past, cur^T) -> the state store -> SSM_CONV -> RESHAPE -> [taps] -> ADD(cur) -> SCALE [-> ADD]
// each tap: VIEW(x) -> TRANSPOSE -> CONT -> RESHAPE, [RESHAPE(dyn)], VIEW(dyn) -> MUL -> RESHAPE -> ADD
static int ggml_cuda_try_fuse_short_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    // the subgraph nodes: 5 for the concat, state store and conv, 7 per tap, 3 for the adds and the scale
    constexpr int MAX_NODES = 8 + 7*GGML_CUDA_SHORT_CONV_MAX_K;

    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || i + 8 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];

    if (cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || cc->ne[3] != 1 ||
        !ggml_is_contiguous(cc) || xin->op != GGML_OP_TRANSPOSE || xin->src[0]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const int64_t K1 = past->ne[0];
    const int64_t C  = cc->ne[1];
    const int64_t S  = cc->ne[2];
    const int64_t Ts = cc->ne[0] - K1;
    const int64_t K  = K1 + 1;

    const ggml_tensor * cur = xin->src[0]->src[0];
    if (K < 2 || K > GGML_CUDA_SHORT_CONV_MAX_K || Ts < 1 || past->ne[1] != C || past->ne[2] != S || xin->ne[0] != Ts ||
        cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || cur->ne[0] != C || ggml_nelements(cur) != C*Ts*S) {
        return 0;
    }

    int     idxs[MAX_NODES];
    ggml_op ops[MAX_NODES];
    int     n_sub = 0;
    auto    add_node = [&](int k) {
        idxs[n_sub] = k;
        ops[n_sub]  = cgraph->nodes[k]->op;
        n_sub++;
    };

    int k = i;
    add_node(k++);

    // the state store: the last K - 1 columns of x copied to the cell of each sequence (VIEW, VIEW, CPY), or with rollback
    // slots the windows that end at the last kw tokens set into slots kw - 1 .. 0 (VIEW, ARANGE, SCALE, CPY, VIEW, VIEW, SET_ROWS)
    const ggml_tensor * cell    = nullptr;
    int                 st_idx  = -1;
    int64_t             kw      = 1;
    int64_t             slot_s  = 0;
    int64_t             ch_s    = K1;
    int64_t             seq_s   = 0;
    if (cgraph->nodes[k + 1]->op == GGML_OP_ARANGE) {
        if (k + 7 > cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * win = cgraph->nodes[k];
        const ggml_tensor * ar  = cgraph->nodes[k + 1];
        const ggml_tensor * sb  = cgraph->nodes[k + 2];
        const ggml_tensor * cs  = cgraph->nodes[k + 3];
        const ggml_tensor * ord = cgraph->nodes[k + 4];
        const ggml_tensor * sl  = cgraph->nodes[k + 5];
        const ggml_tensor * sr  = cgraph->nodes[k + 6];

        const int64_t n_slots = ar->ne[0];
        kw = ord->ne[0];

        // the slot order {n_slots - 1, ..., 0}, its last kw entries
        if (win->op != GGML_OP_VIEW || sb->op != GGML_OP_SCALE || cs->op != GGML_OP_CPY || ord->op != GGML_OP_VIEW ||
            sl->op != GGML_OP_VIEW || sr->op != GGML_OP_SET_ROWS ||
            ggml_get_op_params_f32(ar, 0) != 0.0f || ggml_get_op_params_f32(ar, 2) != 1.0f || sb->src[0] != ar ||
            ggml_get_op_params_f32(sb, 0) != -1.0f || ggml_get_op_params_f32(sb, 1) != (float) (n_slots - 1) ||
            cs->src[0] != sb || cs->type != GGML_TYPE_I32 || ord->view_src != cs ||
            ord->view_offs != (size_t) (n_slots - kw)*sizeof(int32_t) || kw < 1 || kw > n_slots || kw > Ts) {
            return 0;
        }
        // window w is x[Ts - (kw - 1) + w, +K - 1) of each channel
        if (win->view_src != cc || win->ne[0] != K1 || win->ne[1] != kw || win->ne[2] != C || win->ne[3] != S ||
            win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) || win->nb[2] != cc->nb[1] || win->nb[3] != cc->nb[2] ||
            win->view_offs != (size_t) (Ts - (kw - 1))*sizeof(float)) {
            return 0;
        }
        // SET_ROWS: src[0] the rows, src[1] the indices, src[2] the destination
        if (sr->src[0] != win || sr->src[1] != ord || sr->src[2] != sl || sl->type != GGML_TYPE_F32 || sl->nb[0] != sizeof(float) ||
            sl->ne[0] != K1 || sl->ne[1] != n_slots || sl->ne[2] != C || sl->ne[3] != S) {
            return 0;
        }
        // the slot order is a constant the kernel does not need; the cast is its own src[1], so its uses are checked here
        if (ggml_node_get_use_count(cgraph, k + 1) != 1 || ggml_node_get_use_count(cgraph, k + 2) != 1 ||
            ggml_node_get_use_count(cgraph, k + 3) != 1 + (cs->src[1] == cs ? 1 : 0) || ggml_node_get_use_count(cgraph, k + 4) != 1) {
            return 0;
        }
        cell   = sl;
        st_idx = k + 6;
        slot_s = sl->nb[1]/sizeof(float);
        ch_s   = sl->nb[2]/sizeof(float);
        seq_s  = sl->nb[3]/sizeof(float);
        add_node(k);     // windows
        add_node(k + 6); // set_rows, the slots are a view of the state outside the group
        k += 7;
    } else {
        const ggml_tensor * tail = cgraph->nodes[k];
        const ggml_tensor * cpy  = cgraph->nodes[k + 2];
        cell = cgraph->nodes[k + 1];
        if (tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY ||
            tail->view_src != cc || tail->view_offs != (size_t) Ts*sizeof(float) || tail->ne[0] != K1 || tail->ne[1] != C ||
            tail->ne[2] != S || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || cpy->src[0] != tail || cpy->src[1] != cell ||
            cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != K1*C || ggml_nrows(cell) != S ||
            ggml_get_op_params_i32(cpy, 0) != 0) {
            return 0;
        }
        st_idx = k + 2;
        seq_s  = cell->nb[1]/sizeof(float);
        add_node(k);     // tail
        add_node(k + 2); // cpy, the cell is a view of the state outside the group
        k += 3;
    }
    const int cpy_idx = st_idx;

    if (k + 4 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * conv = cgraph->nodes[k];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * out  = cgraph->nodes[k + 1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != K || w->ne[1] != C || out->op != GGML_OP_RESHAPE || out->src[0] != conv || out->ne[0] != C || out->ne[1] != Ts*S) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the input-dependent taps, one per lag
    const ggml_tensor * dyn     = nullptr;
    int64_t             n_heads = 0;
    if (cgraph->nodes[k]->op == GGML_OP_VIEW && cgraph->nodes[k]->view_src == cc) {
        for (int64_t lag = 0; lag < K; ++lag) {
            if (k + 9 > cgraph->n_nodes) {
                return 0;
            }
            const ggml_tensor * win = cgraph->nodes[k];
            const ggml_tensor * tr  = cgraph->nodes[k + 1];
            const ggml_tensor * ct  = cgraph->nodes[k + 2];
            const ggml_tensor * wr  = cgraph->nodes[k + 3];
            if (win->op != GGML_OP_VIEW || tr->op != GGML_OP_TRANSPOSE || ct->op != GGML_OP_CONT || wr->op != GGML_OP_RESHAPE ||
                win->view_src != cc || win->view_offs != (size_t) (K1 - lag)*sizeof(float) || win->ne[0] != Ts || win->ne[1] != C ||
                win->ne[2] != S || win->nb[1] != cc->nb[1] || win->nb[2] != cc->nb[2] ||
                tr->src[0] != win || ct->src[0] != tr || wr->src[0] != ct) {
                return 0;
            }
            for (int m = 0; m < 4; ++m) {
                add_node(k + m);
            }
            k += 4;

            if (lag == 0) {
                const ggml_tensor * d3 = cgraph->nodes[k];
                if (d3->op != GGML_OP_RESHAPE || d3->ne[0] != K || d3->ne[2] != Ts*S) {
                    return 0;
                }
                dyn     = d3->src[0];
                n_heads = d3->ne[1];
                if (dyn->type != GGML_TYPE_F32 || !ggml_is_contiguous(dyn) || dyn->ne[0] != K*n_heads || n_heads < 1 || C % n_heads != 0) {
                    return 0;
                }
                k += 1; // a view of the taps input outside the group
            }

            const ggml_tensor * tap  = cgraph->nodes[k];
            const ggml_tensor * mul  = cgraph->nodes[k + 1];
            const ggml_tensor * term = cgraph->nodes[k + 2];
            const ggml_tensor * add  = cgraph->nodes[k + 3];
            if (tap->op != GGML_OP_VIEW || mul->op != GGML_OP_MUL || term->op != GGML_OP_RESHAPE || add->op != GGML_OP_ADD ||
                tap->view_src != dyn || tap->view_offs != dyn->view_offs + (size_t) lag*sizeof(float) || tap->ne[0] != 1 ||
                tap->ne[1] != n_heads || tap->nb[1] != dyn->nb[0]*K || tap->nb[2] != dyn->nb[1] ||
                wr->ne[0] != C/n_heads || wr->ne[1] != n_heads ||
                mul->src[0] != wr || mul->src[1] != tap || term->src[0] != mul || add->src[0] != out || add->src[1] != term) {
                return 0;
            }
            add_node(k + 1);
            add_node(k + 2);
            add_node(k + 3);
            k += 4;
            out = add;
        }
    }

    if (k + 2 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * res_add = cgraph->nodes[k];
    ggml_tensor *       sc      = cgraph->nodes[k + 1];
    if (res_add->op != GGML_OP_ADD || sc->op != GGML_OP_SCALE || res_add->src[0] != cur || res_add->src[1] != out ||
        sc->src[0] != res_add || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the residual add that follows the attention and FFN output convs
    ggml_tensor *       dst   = sc;
    const ggml_tensor * resid = nullptr;
    if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_ADD &&
        (cgraph->nodes[k]->src[0] == sc || cgraph->nodes[k]->src[1] == sc)) {
        ggml_tensor *       add = cgraph->nodes[k];
        const ggml_tensor * r   = add->src[0] == sc ? add->src[1] : add->src[0];
        if (r != sc && r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && ggml_are_same_shape(r, sc) &&
            ggml_is_contiguous(add) && add->type == GGML_TYPE_F32) {
            int     outs[] = { cpy_idx, k };
            add_node(k);
            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
                dst   = add;
                resid = r;
                k += 1;
            } else {
                n_sub--;
            }
        }
    }

    const int n      = k - i;
    const int outs[] = { cpy_idx, k - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
        return 0;
    }

    // the kernel reads past, cur, w, the taps and the residual and writes the state and dst. a thread reads the residual
    // and cur at a token right before it writes dst there, so dst may be either of them in place when one thread has
    // the whole sequence; any other overlap is rejected
    const bool cur_in_place = cur->data == dst->data;
    // one thread runs the whole sequence of a channel, so it reads all its inputs before it writes any output
    const bool one_run      = cur_in_place || Ts <= 8;
    // with the recurrent states read in place from the cache, past is the cell itself: a thread reads the K - 1 past
    // values of its channel into registers before it stores the new ones at the same addresses, so the exact alias is
    // safe when one thread has the whole sequence
    const bool past_is_cell = one_run && kw == 1 && past->data == cell->data &&
        past->nb[1] == (size_t) ch_s*sizeof(float) && past->nb[2] == (size_t) seq_s*sizeof(float);
    if ((cur_in_place && Ts > 64) || (!cur_in_place && ggml_cuda_tensors_overlap(cur, dst)) ||
        (resid && resid->data != dst->data && ggml_cuda_tensors_overlap(resid, dst)) ||
        ggml_cuda_tensors_overlap(cell, dst) || (resid && ggml_cuda_tensors_overlap(resid, cell))) {
        return 0;
    }
    for (const ggml_tensor * t : { cell, (const ggml_tensor *) dst }) {
        for (const ggml_tensor * src : { past, w, dyn }) {
            if (t == cell && src == past && past_is_cell) {
                continue;
            }
            if (src && ggml_cuda_tensors_overlap(t, src)) {
                return 0;
            }
        }
    }
    if (ggml_cuda_tensors_overlap(cell, cur)) {
        return 0;
    }

    ggml_cuda_short_conv_args args = {};
    args.past         = (const float *) past->data;
    args.past_s1      = past->nb[1]/sizeof(float);
    args.past_s2      = past->nb[2]/sizeof(float);
    args.cur          = (const float *) cur->data;
    args.w            = (const float *) w->data;
    args.dyn          = dyn ? (const float *) dyn->data : nullptr;
    args.dyn_s1       = dyn ? dyn->nb[1]/sizeof(float) : 0;
    args.n_heads      = n_heads;
    args.res          = resid ? (const float *) resid->data : nullptr;
    args.dst          = (float *) dst->data;
    args.state        = (float *) cell->data;
    args.state_slot_s = slot_s;
    args.state_ch_s   = ch_s;
    args.state_seq_s  = seq_s;
    args.kw           = kw;
    args.run          = one_run ? Ts : 1;
    args.C            = C;
    args.K            = K;
    args.Ts           = Ts;
    args.S            = S;
    args.scale        = ggml_get_op_params_f32(sc, 0);
    args.bias         = ggml_get_op_params_f32(sc, 1);

    ggml_cuda_op_short_conv(*cuda_ctx, args);
    return n - 1;
}

// relative-position bias: PAD (zero rows after w) -> MUL_MAT(pad, r) -> SUB(one value per column)
static int ggml_cuda_try_fuse_rel_bias(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = { GGML_OP_PAD, GGML_OP_MUL_MAT, GGML_OP_SUB };
    const int out = i + 2;
    if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops, &out, 1)) {
        return 0;
    }

    const ggml_tensor * pad = cgraph->nodes[i];
    const ggml_tensor * mm  = cgraph->nodes[i + 1];
    ggml_tensor *       dst = cgraph->nodes[i + 2];
    const ggml_tensor * w   = pad->src[0];
    const ggml_tensor * r   = mm->src[1];
    const ggml_tensor * s   = dst->src[1];

    // accept only zero rows after w (rp1 >= 0, every other value 0); op params: lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3, circular
    for (int p = 0; p < 9; ++p) {
        const int32_t v = ggml_get_op_params_i32(pad, p);
        if (p == 3 ? v < 0 : v != 0) {
            return 0;
        }
    }
    // the chain must be pad -> mm -> dst with r and s from outside it, because the kernel never writes the PAD or MUL_MAT results
    if (mm->src[0] != pad || dst->src[0] != mm || r == pad || s == pad || s == mm ||
        ggml_get_src_scale(mm, 0) || ggml_get_src_scale(mm, 1) || ggml_is_empty(dst)) {
        return 0;
    }
    if (w->type != GGML_TYPE_F32 || r->type != GGML_TYPE_F32 || s->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(r) || !ggml_is_contiguous(s) || !ggml_is_contiguous(dst) ||
        w->ne[2] != 1 || w->ne[3] != 1 || w->ne[0] > GGML_CUDA_REL_BIAS_MAX_K ||
        s->ne[0] != 1 || s->ne[1] != dst->ne[1] || s->ne[2] != dst->ne[2] || s->ne[3] != dst->ne[3]) {
        return 0;
    }
    // the kernel indexes the rows with int, rounded up to its 64-thread blocks
    if (dst->ne[0] > INT32_MAX - 64) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(w, dst) || ggml_cuda_tensors_overlap(r, dst) || ggml_cuda_tensors_overlap(s, dst)) {
        return 0;
    }

    ggml_cuda_op_rel_bias(*cuda_ctx, w, r, s, dst);
    return 2;
}

static int ggml_cuda_try_fuse_inkling2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_CONCAT:
            if (int n = ggml_cuda_try_fuse_short_conv(cuda_ctx, cgraph, i)) {
                return n;
            }
            if (int n = ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i)) {
                return n;
            }
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_CONT:
            return ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i);
        case GGML_OP_RMS_NORM:
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_MUL:
        case GGML_OP_L2_NORM:
            return ggml_cuda_try_fuse_l2_clip(cuda_ctx, cgraph, i);
        case GGML_OP_SCALE:
            return ggml_cuda_try_fuse_situ(cuda_ctx, cgraph, i);
        case GGML_OP_PAD:
            return ggml_cuda_try_fuse_rel_bias(cuda_ctx, cgraph, i);
        default:
            return 0;
    }
}

// MUL -> ADD -> SIGMOID -> SCALE of the hyper-connection pre/post weights (deepseek4, glm5-next)
static int ggml_cuda_try_fuse_hc_weights(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_op ops[4] = { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE };
    int idxs[4];

    // the view of the base weights can be between the MUL and the ADD
    int j = i;
    for (int k = 0; k < 4; ++k, ++j) {
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops[k]) {
            return 0;
        }
        idxs[k] = j;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, &idxs[3], 1)) {
        return 0;
    }

    const ggml_tensor * mul      = cgraph->nodes[idxs[0]];
    const ggml_tensor * add      = cgraph->nodes[idxs[1]];
    const ggml_tensor * sigmoid  = cgraph->nodes[idxs[2]];
    ggml_tensor *       dst      = cgraph->nodes[idxs[3]];
    const ggml_tensor * x        = mul->src[0];
    const ggml_tensor * scale_in = mul->src[1];
    const ggml_tensor * base     = add->src[1];

    // the fused kernel does not write the MUL output, so it cannot be the base
    if (add->src[0] != mul || base == mul || sigmoid->src[0] != add || dst->src[0] != sigmoid ||
        ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    for (const ggml_tensor * t : { x, scale_in, base, (const ggml_tensor *) dst }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    if (!ggml_is_matrix(x) || !ggml_are_same_shape(x, dst) || !ggml_is_scalar(scale_in) ||
        !ggml_is_vector(base) || base->ne[0] != x->ne[0]) {
        return 0;
    }

    const bool x_in_place = x->data == dst->data && x->nb[1] == dst->nb[1];
    if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || ggml_cuda_tensors_overlap(scale_in, dst) ||
        ggml_cuda_tensors_overlap(base, dst)) {
        return 0;
    }

    ggml_cuda_op_dsv4_hc_weights(*cuda_ctx, x, scale_in, base, dst);
    return idxs[3] - i;
}

// try and fuse nodes and return the number of nodes to skip

// p100-series: the SET_ROWS (via a flattening VIEW) of nodes[i_src]'s result a few nodes later, when nothing between reads or writes
// that cache and the source / view have no other users -> a fusion at i_src may write the cache rows itself and defer-skip the
// SET_ROWS (ctx->fuse_skip). Returns the SET_ROWS index or -1. GGML_CUDA_FUSE_SETROWS_AHEAD=0 disables.
static int ggml_cuda_find_set_rows_ahead(const ggml_cgraph * cgraph, const int i_src, const int i_from, int * i_view) {
    static const bool on = [] { const char * s = getenv("GGML_CUDA_FUSE_SETROWS_AHEAD"); return !s || atoi(s) != 0; }();
    if (!on) {
        return -1;
    }
    const ggml_tensor * src = cgraph->nodes[i_src];
    if (ggml_node_get_use_count(cgraph, i_src) != 1 || (src->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return -1;
    }
    for (int j = i_from; j < cgraph->n_nodes && j < i_from + 12; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_VIEW && t->src[0] == src) {
            if (ggml_node_get_use_count(cgraph, j) != 1 || j + 1 >= cgraph->n_nodes) {
                return -1;
            }
            // the SET_ROWS reading this view: the next non-view node that has it as src[0]
            for (int k = j + 1; k < cgraph->n_nodes && k < j + 6; ++k) {
                const ggml_tensor * sr = cgraph->nodes[k];
                if (sr->op == GGML_OP_SET_ROWS && sr->src[0] == t && (sr->flags & GGML_TENSOR_FLAG_COMPUTE) && sr->view_src != nullptr) {
                    const ggml_tensor * cache = sr->view_src;
                    // nodes i_src+1 .. k-1 must not read or write the cache (or the set_rows result)
                    for (int m = i_src + 1; m < k; ++m) {
                        const ggml_tensor * u = cgraph->nodes[m];
                        if (u == cache || u->view_src == cache) {
                            return -1;
                        }
                        for (int q = 0; q < GGML_MAX_SRC; ++q) {
                            const ggml_tensor * v = u->src[q];
                            if (v && (v == cache || v->view_src == cache || v == sr)) {
                                return -1;
                            }
                        }
                    }
                    *i_view = j;
                    return k;
                }
                if (sr->op != GGML_OP_VIEW && sr->op != GGML_OP_RESHAPE && sr->op != GGML_OP_SET_ROWS) {
                    return -1;
                }
            }
            return -1;
        }
    }
    return -1;
}

// p100-series: shared-expert gate tail. Nodes i.. = SIGMOID(g) [g: 1 x T], MUL(s, sig) [N x T, broadcast], ADD(a, mul) (moe_out +),
// ADD(add1, r) (+ residual), optionally RMS_NORM(add2) + MUL(w). The sigmoid, the gated product and moe_out + shexp are elided
// (single use, not outputs); add2 (the next residual) and the norm product are written. Returns the nodes fused (6, 4) or 0.
// GGML_CUDA_SHEXP_GATE=0 off, =2 without the norm (A/B attribution).
static int ggml_cuda_shexp_gate_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    static const int mode = [] { const char * e = getenv("GGML_CUDA_SHEXP_GATE"); return e ? atoi(e) : 1; }();
    // a concurrent-stream region could put the moe / shexp branches on different streams with add1 as the join
    if (mode == 0 || i + 3 >= cgraph->n_nodes || !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }
    ggml_tensor * sig  = cgraph->nodes[i];
    ggml_tensor * mul  = cgraph->nodes[i + 1];
    ggml_tensor * add1 = cgraph->nodes[i + 2];
    ggml_tensor * add2 = cgraph->nodes[i + 3];
    auto other = [](const ggml_tensor * n, const ggml_tensor * x) -> const ggml_tensor * {
        return n->src[0] == x ? n->src[1] : (n->src[1] == x ? n->src[0] : nullptr);
    };
    if (mul->op != GGML_OP_MUL || add1->op != GGML_OP_ADD || add2->op != GGML_OP_ADD) {
        return 0;
    }
    const ggml_tensor * g = sig->src[0];
    const ggml_tensor * s = other(mul, sig);
    const ggml_tensor * a = other(add1, mul);
    const ggml_tensor * r = other(add2, add1);
    if (s == nullptr || a == nullptr || r == nullptr || s == sig || a == mul || r == add1) {
        return 0;
    }
    const int64_t N = add2->ne[0], T = add2->ne[1];
    auto rows_f32 = [&](const ggml_tensor * t) {   // N x T, contiguous rows
        return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->ne[0] == N && t->ne[1] == T && t->ne[2] == 1 &&
            t->ne[3] == 1 && t->nb[1] % sizeof(float) == 0;
    };
    if (!rows_f32(s) || !rows_f32(a) || !rows_f32(r) || !rows_f32(mul) || !rows_f32(add1) || !rows_f32(add2) ||
            sig->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || g->ne[0] != 1 || g->ne[1] != T || g->ne[2] != 1 ||
            g->ne[3] != 1 || !ggml_are_same_shape(sig, g) || g->nb[1] % sizeof(float) != 0 || T > 65535) {
        return 0;
    }
    for (int k = 0; k < 3; ++k) {   // elided: one consumer, not an output
        const ggml_tensor * t = cgraph->nodes[i + k];
        if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, i + k) != 1) {
            return 0;
        }
    }
    for (int k = 0; k < 4; ++k) {
        if (!(cgraph->nodes[i + k]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return 0;
        }
    }
    // outputs vs inputs: a written row may alias an input row exactly (each thread reads its columns before writing them, a block
    // only writes its own row); never a partial overlap, and never g (every block reads its row's gate)
    auto range_overlap = [](const ggml_tensor * x, const ggml_tensor * y) {
        const char * x0 = (const char *) x->data, * y0 = (const char *) y->data;
        return x0 < y0 + ggml_nbytes(y) && y0 < x0 + ggml_nbytes(x);
    };
    auto same = [](const ggml_tensor * x, const ggml_tensor * y) { return x->data == y->data && x->nb[1] == y->nb[1]; };
    auto out_ok = [&](const ggml_tensor * o) {
        for (const ggml_tensor * in : { a, s, r }) {
            if (range_overlap(o, in) && !same(o, in)) {
                return false;
            }
        }
        return !range_overlap(o, g);
    };
    if (!out_ok(add2)) {
        return 0;
    }
    ggml_cuda_shexp_gate p;
    p.a = (const float *) a->data;  p.sa = a->nb[1]/sizeof(float);
    p.s = (const float *) s->data;  p.ss = s->nb[1]/sizeof(float);
    p.g = (const float *) g->data;  p.sg = g->nb[1]/sizeof(float);
    p.r = (const float *) r->data;  p.sr = r->nb[1]/sizeof(float);
    p.sum_out = (float *) add2->data; p.so = add2->nb[1]/sizeof(float);
    p.ncols = N; p.nrows = T;

    if (mode == 1 && i + 5 < cgraph->n_nodes) {
        ggml_tensor * rms  = cgraph->nodes[i + 4];
        ggml_tensor * mul2 = cgraph->nodes[i + 5];
        const ggml_tensor * w = mul2->op == GGML_OP_MUL ? other(mul2, rms) : nullptr;
        if (rms->op == GGML_OP_RMS_NORM && rms->src[0] == add2 && w != nullptr && w != rms && rows_f32(rms) && rows_f32(mul2) &&
                (rms->flags & GGML_TENSOR_FLAG_COMPUTE) && (mul2->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                !(rms->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cgraph, i + 4) == 1 &&
                out_ok(mul2) && !range_overlap(mul2, add2) && !range_overlap(mul2, w) && !range_overlap(add2, w) &&
                // an ADD of the norm product is left to rms_norm_mul_add (its FMA rounding; as the residual add+norm fusion does)
                !(i + 6 < cgraph->n_nodes && cgraph->nodes[i + 6]->op == GGML_OP_ADD &&
                  (cgraph->nodes[i + 6]->src[0] == mul2 || cgraph->nodes[i + 6]->src[1] == mul2))) {
            if (ggml_cuda_mmvq_h1_shexp_gate_rms_norm_mul_try(ctx, cgraph, i + 4, p) ||
                    ggml_cuda_op_shexp_gate_rms_norm_mul(ctx, p, rms, mul2)) {
                return 6;
            }
        }
    }
    ggml_cuda_op_shexp_gate_add(ctx, p);
    return 4;
}

// p100-series (phase CVT): see the caller. Runs both matmuls through the normal dispatch with their output conversion deferred; when
// both GEMMs left fp16 results, one kernel computes SWIGLU from them, else the deferred one is converted and SWIGLU runs as usual.
// GGML_CUDA_CUBLAS_GLU_F16=0 off.
static __global__ void swiglu_f16in_f32(const half * gate, const half * up, float * dst, const int64_t n) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = ggml_cuda_op_silu_single(__half2float(gate[i])) * __half2float(up[i]);   // = the unfused unary_gated_op_kernel
    }
}

static bool ggml_cuda_cublas_glu_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_CUBLAS_GLU_F16"); return !e || atoi(e) != 0; }();
    if (!on || i + 2 >= cgraph->n_nodes || !ctx.stream_context().concurrent_events.empty()) {
        return false;
    }
    ggml_tensor * m0  = cgraph->nodes[i];
    ggml_tensor * m1  = cgraph->nodes[i + 1];
    ggml_tensor * glu = cgraph->nodes[i + 2];
    if (m1->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU ||
            ggml_get_op_params_i32(glu, 1) != 0 || glu->src[1] == nullptr) {
        return false;
    }
    ggml_tensor * g = glu->src[0];   // silu(g) * u
    ggml_tensor * u = glu->src[1];
    if (!((g == m0 && u == m1) || (g == m1 && u == m0))) {
        return false;
    }
    for (const ggml_tensor * t : { (const ggml_tensor *) m0, (const ggml_tensor *) m1, (const ggml_tensor *) glu }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !ggml_are_same_shape(t, glu) || !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return false;
        }
    }
    if (m0->src[1]->ne[1] < 32 || (m0->flags & GGML_TENSOR_FLAG_OUTPUT) || (m1->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1) {
        return false;   // decode / verify batches stay with the matvec fusions; the GEMM results must have no other reader
    }
    ctx.cublas_defer[0] = g;  ctx.cublas_defer[1] = u;
    ctx.cublas_deferred[0] = ctx.cublas_deferred[1] = false;
    const bool ok0 = ggml_cuda_compute_forward(ctx, m0);
    const bool ok1 = ggml_cuda_compute_forward(ctx, m1);
    ctx.cublas_defer[0] = ctx.cublas_defer[1] = nullptr;
    GGML_ASSERT(ok0 && ok1);
    const int64_t n = ggml_nelements(glu);
    if (ctx.cublas_deferred[0] && ctx.cublas_deferred[1]) {
        swiglu_f16in_f32<<<(unsigned) ((n + 255)/256), 256, 0, ctx.stream()>>>(
            (const half *) ctx.cublas_defer_buf[0], (const half *) ctx.cublas_defer_buf[1], (float *) glu->data, n);
        CUDA_CHECK(cudaGetLastError());
    } else {
        const to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_F16);
        for (int k = 0; k < 2; ++k) {
            if (ctx.cublas_deferred[k]) {
                to_fp32(ctx.cublas_defer_buf[k], (float *) (k == 0 ? g : u)->data, n, ctx.stream());
            }
        }
        GGML_ASSERT(ggml_cuda_compute_forward(ctx, glu));
    }
    ctx.cublas_deferred[0] = ctx.cublas_deferred[1] = false;
    return true;
}

int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (int n = ggml_cuda_try_fuse_inkling2(cuda_ctx, cgraph, i)) {
        return n;
    }

    ggml_tensor * node = cgraph->nodes[i];

    // a scaled matmul only takes part in the gate/up/GLU fusion, which passes its weight scale on
    const bool scaled_mm = (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && ggml_get_src_scale(node, 0);
    // p100-series: the gate/up/down LRU fills of a layer (same fill list, consecutive) in one launch
    if (node->op == GGML_OP_LRU_FILL && i + 2 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_LRU_FILL && cgraph->nodes[i + 1]->src[0] == node->src[0] &&
            cgraph->nodes[i + 2]->op == GGML_OP_LRU_FILL && cgraph->nodes[i + 2]->src[0] == node->src[0]) {
        ggml_cuda_lru_fill_n(*cuda_ctx, &cgraph->nodes[i], 3);
        return 2;
    }

    // p100-series: GLU read only by an h1s (fp16 short-K) MUL_MAT_ID: no launch, the matvec computes it
    if (node->op == GGML_OP_GLU && ggml_cuda_mmvq_h1s_glu_defer(*cuda_ctx, cgraph, i)) {
        return -1;
    }

    // p100-series: GEGLU feeding an integer-path MUL_MAT_ID also writes the matvec's q8_1 activation (one launch less)
    if (node->op == GGML_OP_GLU && ggml_cuda_geglu_q8_1_try(*cuda_ctx, cgraph, i)) {
        return -1;
    }

    // p100-series: flash attention feeding an h1 matvec: let the combine kernel write the h1 prep (FA itself runs normally)
    if (node->op == GGML_OP_FLASH_ATTN_EXT) {
        ggml_cuda_mmvq_h1_fa_wants(*cuda_ctx, cgraph, i);
    }

    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            // p100-series: the fused kernel reads only experts, expert_scale and weights (the elided mul / views / adds may alias
            // dst freely). dst must never overlap experts; for one token the kernel stages weights + expert_scale in shared memory
            // before writing, so those may alias dst (their buffer is reused once the unfused graph's mul has read them)
            auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
                const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
                return a0 < b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b) && b0 < a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
            };
            const ggml_tensor * dst = cgraph->nodes[output_idx];
            const bool one_token = match.experts->ne[2] * match.experts->ne[3] == 1;
            const bool mem_ok = !overlaps(dst, match.experts) &&
                (one_token || (!overlaps(dst, match.weights) && (match.expert_scale == nullptr || !overlaps(dst, match.expert_scale))));
            if (mem_ok) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
            if (ggml_cuda_fuse_trace()) {
                fprintf(stderr, "fuse-trace moe_wr refused: graph %d nodes, node %d, T %lld, dst overlaps experts %d weights %d scale %d\n",
                        cgraph->n_nodes, i, (long long) (match.experts->ne[2] * match.experts->ne[3]), (int) overlaps(dst, match.experts),
                        (int) overlaps(dst, match.weights), match.expert_scale ? (int) overlaps(dst, match.expert_scale) : -1);
            }
        }
    }

    // p100-series: shared-expert tail (qwen35moe / qwen4exp): SIGMOID(gate) -> MUL(shexp, broadcast) -> ADD(moe_out) -> ADD(residual)
    // [-> RMS_NORM -> MUL(w), the next pre-norm] in one launch instead of 3 (+ the norm's), same roundings as unfused
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID) {
        const int n_fused = ggml_cuda_shexp_gate_try(*cuda_ctx, cgraph, i);
        if (n_fused > 0) {
            return n_fused - 1;
        }
    }

    // p100-series diagnostic: GGML_CUDA_GDN_DEBUG=<n> prints the nodes around the first n gated_delta_net nodes that reach this
    // point unfused with <= 8 tokens (the fusions consume a matched gdn before it gets here): the node order the matchers get
    {
        static const int gdn_debug = [] { const char * e = getenv("GGML_CUDA_GDN_DEBUG"); return e ? atoi(e) : 0; }();
        static int gdn_debug_n = 0;
        if (gdn_debug > 0 && node->op == GGML_OP_GATED_DELTA_NET && node->src[2]->ne[2] <= 8 && gdn_debug_n < gdn_debug) {
            gdn_debug_n++;
            GGML_LOG_INFO("GDN_DEBUG dev %d graph %p n_nodes %d: unfused gdn at node %d (n_tokens %lld)\n", cuda_ctx->device, (void *) cgraph,
                    cgraph->n_nodes, i, (long long) node->src[2]->ne[2]);
            for (int j = std::max(0, i - 24); j < std::min(cgraph->n_nodes, i + 8); ++j) {
                const ggml_tensor * t = cgraph->nodes[j];
                char srcs[256] = "";
                for (int k = 0; k < GGML_MAX_SRC && t->src[k]; ++k) {
                    const size_t l = strlen(srcs);
                    snprintf(srcs + l, sizeof(srcs) - l, "%s%s", k ? "," : "", t->src[k]->name);
                }
                GGML_LOG_INFO("GDN_DEBUG %c%5d %-14s %s%-36s ne=[%lld,%lld,%lld,%lld] nb1=%zu uses=%d vsrc=%s offs=%zu flags=%d data=%p srcs=%s\n",
                        j == i ? '>' : ' ', j, ggml_op_desc(t), ggml_is_empty(t) ? "(empty) " : "", t->name,
                        (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], t->nb[1],
                        ggml_node_get_use_count(cgraph, j), t->view_src ? t->view_src->name : "-", t->view_offs, t->flags, t->data, srcs);
            }
        }
    }

    // p100-series: GGML_CUDA_GDN_FUSE=0 turns the GDN decode-chain fusions off (A/B in one binary);
    // GGML_CUDA_PASS_AB=gdnfuse turns them off in arm B
    static const bool gdn_fuse    = [] { const char * e = getenv("GGML_CUDA_GDN_FUSE"); return !e || atoi(e) != 0; }();
    static const bool gdn_fuse_ab = ggml_cuda_ab_listed("gdnfuse");
    // GGML_CUDA_GDN_FUSE_MASK (bisect aid, default all): 1 GDN pre-op, 2 gated norm, 4 conv state, 8 conv replay, 16 GDN state,
    // 32 = the pre-op fusion reads its state through the get_rows copy (not from the cache), 64 = it refuses (instead of stashing
    // the input) when a node it still runs (gathers, its own output) overlaps its inputs (allocator reuse), 128 = it stashes all
    // four inputs even without an overlap (test aid: op tests never overlap)
    static const int  gdn_mask    = [] { const char * e = getenv("GGML_CUDA_GDN_FUSE_MASK"); return e ? atoi(e) : 31; }();

    if (gdn_fuse && (node->op == GGML_OP_RMS_NORM || node->op == GGML_OP_GET_ROWS || node->op == GGML_OP_CONCAT) && gdn_fuse_ab &&
            ggml_cuda_ab_arm() == 1) {
        // arm B: unfused
    } else if (gdn_fuse && node->op == GGML_OP_RMS_NORM) {
        int nodes_to_skip = (gdn_mask & 1) ? ggml_cuda_try_gdn_fusion(cuda_ctx, cgraph, i) : 0;
        if (nodes_to_skip == 0 && (gdn_mask & 2)) {
            nodes_to_skip = ggml_cuda_try_rms_norm_mul_gated_fusion(cuda_ctx, cgraph, i);
        }
        if (nodes_to_skip > 0) {
            return nodes_to_skip;
        }
    } else if (gdn_fuse && node->op == GGML_OP_GET_ROWS) {
        int nodes_to_skip = (gdn_mask & 4) ? ggml_cuda_try_ssm_conv_state_fusion(cuda_ctx, cgraph, i) : 0;
        if (nodes_to_skip == 0 && (gdn_mask & 8)) {
            nodes_to_skip = ggml_cuda_try_ssm_conv_replay_fusion(cuda_ctx, cgraph, i);
        }
        if (nodes_to_skip == 0 && (gdn_mask & 16)) {
            nodes_to_skip = ggml_cuda_try_gdn_state_fusion(cuda_ctx, cgraph, i);
        }
        if (nodes_to_skip > 0) {
            return nodes_to_skip;
        }
    } else if (gdn_fuse && node->op == GGML_OP_CONCAT && (gdn_mask & 4)) {
        // #30139: the conv state is read from the cache, so the conv-state chain starts at its concat
        const int nodes_to_skip = ggml_cuda_try_ssm_conv_state_fusion(cuda_ctx, cgraph, i);
        if (nodes_to_skip > 0) {
            return nodes_to_skip;
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * denom   = nullptr;
            const ggml_tensor * scale   = nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                ops.push_back(GGML_OP_RESHAPE);
                if (args.prob_bias) {
                    ops.push_back(GGML_OP_ADD);
                    bias = cgraph->nodes[i + ops.size() - 1]->src[1];
                }
                if (args.n_groups > 0) {
                    for (const auto & p : topk_moe_group_pattern) {
                        ops.push_back(p.op);
                    }
                }
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                out_nodes[0] = i + ops.size() - 2;
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                            GGML_OP_DIV, GGML_OP_RESHAPE });
                    denom = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_topk_moe_fused_or_staged(*cuda_ctx, cgraph, i, ops.size(), out_nodes, logits, weights, ids, denom, scale, bias, args)) {
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_topk_moe_fused_or_staged(*cuda_ctx, cgraph, i, ops.size(), out_nodes, logits, weights, ids, denom, scale, bias, args)) {
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up_n->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            // Pascal, q4_0 / q8_0, one column: gate + up + GLU in one h1 launch (bit-identical to the three; mmvq-h1.cu)
            if (ggml_cuda_mmvq_h1_glu_ok(up, gate, glu)) {
                ggml_cuda_mmvq_h1_glu_try(*cuda_ctx, src0, src1, gate->src[0], ggml_get_glu_op(glu), glu);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1  = ggml_prec_get_src(up, 1);

                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // p100-series: one token of MUL_MAT_ID with a per-expert weight scale (#28898: the scale is the matmul's src scale) followed by
    // the weighted expert sum -> the scale goes into the sum kernel (expert_scale[ids[slot]], the same single multiply before the
    // router weight as ggml_cuda_op_mul_mat_scale -> same bits): one launch less per MoE layer (gemma4 decode).
    // GGML_CUDA_FUSE_MOE_SCALE=0 disables.
    if (node->op == GGML_OP_MUL_MAT_ID && scaled_mm && ggml_cuda_info().devices[cuda_ctx->device].cc == GGML_CUDA_CC_PASCAL) {
        static const bool wr_scale = [] { const char * s = getenv("GGML_CUDA_FUSE_MOE_SCALE"); return !s || atoi(s) != 0; }();
        const ggml_tensor * scale = ggml_get_src_scale(node, 0);
        const ggml_tensor * ids   = node->src[2];
        ggml_cuda_moe_weighted_reduction_match wr;
        if (wr_scale && node->ne[2] == 1 && node->ne[3] == 1 && i + 1 < cgraph->n_nodes &&
                scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) && ggml_nelements(scale) == node->src[0]->ne[2] &&
                node->type == GGML_TYPE_F32 && node->nb[0] == sizeof(float) && ids->type == GGML_TYPE_I32 &&
                ids->ne[0] == node->ne[1] && ids->ne[1] == node->ne[2] &&
                ggml_cuda_match_moe_weighted_reduction(cgraph, i + 1, wr) && wr.experts == node && wr.expert_scale == nullptr &&
                ggml_node_get_use_count(cgraph, i) == 1 && !(node->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                (cgraph->nodes[i + 1]->flags & GGML_TENSOR_FLAG_COMPUTE) && ggml_is_contiguous(node)) {
            const ggml_tensor * wdst = cgraph->nodes[i + wr.node_count];
            auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
                const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
                return a0 < b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b) && b0 < a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
            };
            // dst must not overlap the experts (node); weights / scale / ids are staged in shared memory first (1 token)
            if (!overlaps(wdst, node)) {
                const bool folded = ggml_cuda_mul_mat_id(*cuda_ctx, node);
                ggml_cuda_op_moe_weighted_reduction(*cuda_ctx, node, folded ? nullptr : scale, wr.weights, wr.dst, folded ? nullptr : ids);
                return wr.node_count;
            }
        }
    }

    if (scaled_mm) {
        return 0;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // p100-series: residual ADD -> RMS_NORM -> MUL(w) (the next pre-norm) in one launch; with the h1 activation cache entry when an h1
    // matvec reads the norm. The sum stays a graph output of its own (the next residual), so this is not a plain chain for
    // ggml_can_fuse: the norm must have no other consumer, and an ADD right after the MUL is left to rms_norm_mul_add.
    // GGML_CUDA_FUSE_ADD_NORM=0 disables.
    if (node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes) {
        static const bool add_norm_on = [] {
            const char * s = getenv("GGML_CUDA_FUSE_ADD_NORM");
            return s == nullptr || atoi(s) != 0;
        }();
        ggml_tensor * rms = cgraph->nodes[i + 1];
        ggml_tensor * mul = cgraph->nodes[i + 2];
        if (add_norm_on && rms->op == GGML_OP_RMS_NORM && rms->src[0] == node &&
                mul->op == GGML_OP_MUL && (mul->src[0] == rms || mul->src[1] == rms) &&
                (rms->flags & GGML_TENSOR_FLAG_COMPUTE) && (mul->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                !(rms->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cgraph, i + 1) == 1 &&
                !(i + 3 < cgraph->n_nodes && cgraph->nodes[i + 3]->op == GGML_OP_ADD &&
                  (cgraph->nodes[i + 3]->src[0] == mul || cgraph->nodes[i + 3]->src[1] == mul))) {
            if (ggml_cuda_mmvq_h1_add_rms_norm_mul_try(*cuda_ctx, cgraph, i) || ggml_cuda_op_add_rms_norm_mul(*cuda_ctx, node, rms, mul)) {
                return 2;
            }
        }
    }

    // p100-series (GGML_CUDA_HC_FUSE bit 2): qwen4exp hc_post output -> RMS_NORM * gamma + the down matmul's GP100 activations;
    // bit 16 adds 2..8 tokens (h1 multi-column activations, bit-identical; GGML_CUDA_HC_FUSE=15 = one token only)
    if ((ggml_cuda_hc_fuse_mask() & 2) && node->op == GGML_OP_RMS_NORM) {
        if (int n = ggml_cuda_try_fuse_hc_norm(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    // p100-series: gemma4 layer tail + next attn_norm in one launch
    if (node->op == GGML_OP_RMS_NORM) {
        const int n_tail = ggml_cuda_layer_tail_try(*cuda_ctx, cgraph, i);
        if (n_tail > 0) {
            return n_tail;
        }
    }

    // p100-series: rms_norm -> mul -> rope whose SET_ROWS comes a few nodes later (gemma4 K: V's matvec and norm sit between)
    if (cuda_ctx->n_fuse_skip < 8 && ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {}) &&
            !ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        int i_view = -1;
        const int i_sr = ggml_cuda_find_set_rows_ahead(cgraph, i + 2, i + 3, &i_view);
        if (i_sr > 0 && ggml_cuda_should_fuse_rope_set_rows(cgraph->nodes[i + 2], cgraph->nodes[i_view], cgraph->nodes[i_sr])) {
            ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i_sr]);
            cuda_ctx->fuse_skip[cuda_ctx->n_fuse_skip++] = cgraph->nodes[i_sr];
            return 2;
        }
    }

    // p100-series: plain rms_norm whose SET_ROWS comes a few nodes later (gemma4 V)
    if (node->op == GGML_OP_RMS_NORM && cuda_ctx->n_fuse_skip < 8 && i + 1 < cgraph->n_nodes &&
            !(cgraph->nodes[i + 1]->op == GGML_OP_MUL && (cgraph->nodes[i + 1]->src[0] == node || cgraph->nodes[i + 1]->src[1] == node))) {
        int i_view = -1;
        const int i_sr = ggml_cuda_find_set_rows_ahead(cgraph, i, i + 1, &i_view);
        if (i_sr > 0 && ggml_cuda_rms_norm_set_rows_try(*cuda_ctx, node, cgraph->nodes[i_view], cgraph->nodes[i_sr])) {
            cuda_ctx->fuse_skip[cuda_ctx->n_fuse_skip++] = cgraph->nodes[i_sr];
            return -1;   // this node alone is done (its rows went to the cache, the view is a no-op)
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    // p100-series: GGML_CUDA_NORM_MUL_FUSE=0 turns the #32454 LayerNorm fusion off (in-model A/B in one binary)
    static const bool norm_mul_fuse = [] { const char * e = getenv("GGML_CUDA_NORM_MUL_FUSE"); return !(e && atoi(e) == 0); }();
    if (norm_mul_fuse && ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (norm_mul_fuse && ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        if (!ggml_cuda_mmvq_h1_rms_norm_mul_try(*cuda_ctx, cgraph, i)) {
            ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        }
        return 1;
    }

    // p100-series: rms_norm -> scale -> mul(w) in one launch (gemma4 MoE router input)
    if (ggml_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_MUL }) &&
            ggml_cuda_rms_norm_scale_mul_try(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    // p100-series (GGML_CUDA_HC_FUSE bit 4): the hc_mix tail SCALE -> SILU -> up matmul -> hc_pre in one launch; bit 8 adds the
    // 2..8-token form (one launch instead of five, bit-identical; GGML_CUDA_HC_FUSE=7 = one token only)
    if ((ggml_cuda_hc_fuse_mask() & 4) && node->op == GGML_OP_SCALE) {
        if (int n = ggml_cuda_try_fuse_hc_up(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    // p100-series (GGML_CUDA_HC_FUSE bit 32, with bits 1 and 2): the gated hc_post folded into the hc_norm launch that follows it
    // (GGML_CUDA_HC_FUSE=31 = hc_post and the norm in two launches, as before)
    if ((ggml_cuda_hc_fuse_mask() & 35) == 35 && (node->op == GGML_OP_SCALE || node->op == GGML_OP_UNARY)) {
        if (int n = ggml_cuda_try_fuse_hc_post_norm(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_MUL) {
        if (int n = ggml_cuda_try_fuse_hc_weights(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    // p100-series: GGML_CUDA_HC_FUSE (bit mask, default all) -- qwen4exp hyper-connection fusions, A/B in one binary:
    //   1 = SIGMOID -> SCALE -> HC_POST (upstream #33707)
    if ((ggml_cuda_hc_fuse_mask() & 1) &&
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 2], nullptr, cgraph->nodes[i + 1]);
        return 2;
    }
    if (node->op == GGML_OP_UNARY && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_SCALE &&
            cgraph->nodes[i + 2]->op == GGML_OP_DSV4_HC_POST && ggml_cuda_fuse_trace()) {
        const ggml_tensor * hp = cgraph->nodes[i + 2];
        fprintf(stderr, "fuse-trace hc gate refused: graph %d nodes, node %d, T %lld, hp %p a %p res %p\n", cgraph->n_nodes, i,
                (long long) hp->ne[2], hp->data, hp->src[0]->data, hp->src[1]->data);
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    // p100-series (phase CVT): prompt-size MUL_MAT(gate) + MUL_MAT(up) -> SWIGLU that nothing above fused: if both GEMMs take the
    // cuBLAS fp16 path, SWIGLU reads their fp16 results (no fp16 -> f32 conversion launches; exact, so bit-identical)
    if (node->op == GGML_OP_MUL_MAT && ggml_cuda_cublas_glu_try(*cuda_ctx, cgraph, i)) {
        return 2;
    }

    return 0;
}

// p100-series (bit 32): keep the inputs of the hc_post fold (block output a, residual, raw scatter weights) allocated until the MUL
// of the hc_norm that follows, so neither output (R', the MUL) can be placed on them: the slice blocks read whole input rows while
// the others store. EVERY matching chain in EVERY graph, whatever its token count (phase HPL): ggml_gallocr reuses its plan
// for any graph with the same node and leaf counts, so with the same topology all graphs -- prompt, decode, cropped -- run on
// the one worst-case plan made at reserve. Dependencies only in <= 8-token graphs added 79 dependency nodes there (5426 ->
// 5505 nodes for qwen4exp): every decode <-> prompt switch then re-planned (scheduler sync + host planning) and planned the
// prompt graph from its own shape, a layout where moe_weighted_reduction and the hc_post gate fusion refuse (served triage
// prompt +2.6 %). Also called through the meta backend (-sm tensor), which has no graph_optimize of its own
// (ggml_backend_graph_alloc_deps).
void ggml_cuda_hc_fold_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    // GGML_CUDA_HC_FOLD_DEPS (diagnostics): 0 = none (the fold then refuses wherever the allocator overlaps it), 1 = every chain
    // (default), 2 = only hc_post of <= 8 tokens (9564b99d4c), 3 = only in graphs whose every hc_post has <= 8 tokens (30d85d0057)
    static const int deps_mode = [] { const char * e = getenv("GGML_CUDA_HC_FOLD_DEPS"); return e ? atoi(e) : 1; }();
    if ((ggml_cuda_hc_fuse_mask() & 35) != 35 || deps_mode == 0) {
        return;
    }
    const int max_tok = (ggml_cuda_hc_fuse_mask() & 16) ? 8 : 1;
    ggml_tensor ** nd = cgraph->nodes;
    if (deps_mode == 3) {
        for (int i = 0; i < cgraph->n_nodes; i++) {
            if (nd[i]->op == GGML_OP_DSV4_HC_POST && nd[i]->ne[2] > max_tok) {
                return;
            }
        }
    }
    int n_deps = 0;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * hp = nd[i];
        if (hp->op != GGML_OP_DSV4_HC_POST || hp->src[3] != nullptr ||
                (deps_mode != 1 && (hp->ne[2] < 1 || hp->ne[2] > max_tok))) {
            continue;
        }
        int r = i + 1;
        while (r < cgraph->n_nodes && ggml_cuda_hc_noop(nd[r])) {
            r++;
        }
        if (r >= cgraph->n_nodes || nd[r]->op != GGML_OP_RMS_NORM || nd[r]->src[0] != hp) {
            continue;
        }
        int j = r + 1;
        while (j < cgraph->n_nodes && ggml_cuda_hc_noop(nd[j])) {
            j++;
        }
        if (j >= cgraph->n_nodes || nd[j]->op != GGML_OP_MUL || (nd[j]->src[0] != nd[r] && nd[j]->src[1] != nd[r])) {
            continue;
        }
        // raw post: hc_post <- SCALE(gate_out) <- SIGMOID <- [SCALE(gate_in) <-] raw
        ggml_tensor * g = hp->src[2];
        if (g == nullptr || g->op != GGML_OP_SCALE || g->src[0] == nullptr || g->src[0]->op != GGML_OP_UNARY) {
            continue;
        }
        ggml_tensor * raw = g->src[0]->src[0];
        if (raw != nullptr && raw->op == GGML_OP_SCALE && raw->src[0] != nullptr) {
            raw = raw->src[0];
        }
        for (ggml_tensor * t : { hp->src[0], hp->src[1], raw }) {
            if (t != nullptr) {
                params->add_alloc_dep(params->user_data, t, nd[j]);
            }
        }
        n_deps++;
        i = j;
    }
    if (n_deps > 0 && (ggml_cuda_fuse_trace() || ggml_cuda_hc_debug_line())) {
        fprintf(stderr, "hc-fuse fold deps: %d hc_post in a %d-node graph\n", n_deps, cgraph->n_nodes);
    }
}

void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_cuda_hc_fold_alloc_deps(cgraph, params);

    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    ggml_cuda_set_device(cuda_ctx->device);
    for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
            if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                continue;
            }
            // Group both outputs before allocation so the shared result cannot alias intervening nodes.
            std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
            ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
            params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
            params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
            i += 5;
            break;
        }
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
        if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];
            const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
            if (ok && ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device)) {
                add_alloc_deps(i, i + 2);
                i += 2;
                continue;
            }
        }

        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
            if (match.expert_scale != nullptr) {
                params->add_alloc_dep(
                    params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
            }
            i += match.node_count - 1;
        }

        if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
            ggml_cuda_topk_moe_args args;
            const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
            std::vector<ggml_op>    ops;
            ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

            const ggml_tensor * node = cgraph->nodes[i];

            if (can_fuse) {
                const ggml_tensor * logits  = node->src[0];
                ggml_tensor *       weights = nullptr;
                ggml_tensor *       ids     = nullptr;

                if (!args.delayed_softmax) {
                    int out_nodes[2];  // nodes which can't be elided

                    if (args.sigmoid) {
                        ops.insert(ops.end(), { GGML_OP_UNARY });
                    } else if (args.sqrt_softplus) {
                        ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                    } else {
                        ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                    }
                    const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                    if (args.prob_bias) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 4;
                    } else {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 3;
                    }
                    ids = cgraph->nodes[out_nodes[0]];

                    if (args.norm) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                                args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV,
                                                GGML_OP_RESHAPE });
                    }
                    if (args.scale) {
                        ops.insert(ops.end(), { GGML_OP_SCALE });
                    }

                    weights      = cgraph->nodes[i + ops.size() - 1];
                    out_nodes[1] = i + ops.size() - 1;

                    if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                            ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                        add_alloc_deps(i, i + ops.size());
                        i += ops.size() - 1;
                    }
                }
            }
        }
    }
}
