#include "ssm-conv-p100.cuh"
#include "gated-delta-net-p100.cuh"
// Extracted from fusion.cu (p100-series)

static int ggml_cuda_nc_fuse_mask();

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
        // p100-series (GGML_CUDA_NC_FUSE bit 1): a view or empty node in between that is no view of the concat or of the conv needs
        // nothing from the skipped launches (NemoChonk puts the views of the delta-net state between the store and the conv)
        if ((ggml_cuda_nc_fuse_mask() & 1) && ggml_cuda_is_view_or_noop(cgraph->nodes[jj]) && jj != i) {
            const ggml_tensor * root = cgraph->nodes[jj];
            while (root->view_src) { root = root->view_src; }
            if (root != concat && root != conv && root != silu) {
                continue;
            }
        }
        if (!ggml_cuda_uses_within(cgraph, jj, i + 1, last_idx)) {
            return 0;
        }
    }

    // in_cache: the kernel reads row 0 of st (ids nullptr)
    ggml_cuda_op_ssm_conv_state_p100(*cuda_ctx, x, w, in_cache ? st : rows->src[0], in_cache ? nullptr : rows->src[1], slot_dst[0], K,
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
    ggml_cuda_op_ssm_conv_replay_p100(*cuda_ctx, x, w, in_cache ? hist_base : rows->src[0], in_cache ? nullptr : rows->src[1],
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

static void ggml_cuda_gdn_set_state_rows(ggml_cuda_gated_delta_net_fused_cache_p100 & cache, const ggml_tensor * rows) {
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

    ggml_cuda_gated_delta_net_fused_cache_p100 cache;
    const int skip = ggml_cuda_try_gdn_cache_fusion(cgraph, g_idx, cache);
    for (int c = 0; c < gi; ++c) {
        ggml_cuda_compute_forward(*cuda_ctx, cgraph->nodes[nx[c]]);
    }
    ggml_cuda_gdn_dbg(cache.in_dst[0] ? "state-hit(in_dst)" : "state-hit(no in_dst)", __LINE__, gdn);
    ggml_cuda_gdn_set_state_rows(cache, cgraph->nodes[i]);
    ggml_cuda_op_gated_delta_net_fused_cache_p100(*cuda_ctx, gdn, cache);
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

    ggml_cuda_gated_delta_net_fused_cache_p100 cache;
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
    ggml_cuda_op_gated_delta_net_fused_cache_p100(*cuda_ctx, gdn, cache);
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
