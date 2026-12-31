// engine_rows.inl — several consecutive tokens in one pass over the blocks (Engine::step_rows / row_next / rows_end,
// engine.h). Part of engine.cpp (it uses the device model defined there).
//
// The order of the work is that of schedule D with the doorbell (engine.cpp step_impl), with B rows in every buffer.
// What is shared between the rows is the reading of the weights by the matrix products, the launches of the small
// kernels, the router readback, and the SSD reads of the experts (one provider step for all rows). What is NOT shared,
// because a kept row must have the bits of a single step:
//   * the GDP step: one launch per row, in order; the state behind every row but the last is copied (gdp_save);
//   * the attention step: one launch per row, so that every row is split into partial sums by its own context length;
//   * the routing, the experts' outputs, the routed sum and the output head: per row by definition.
// Rejected rows: the GDP state is restored from the copy behind the last kept row, the attention rows are dropped.
const LogitCands* Engine::step_rows(const int* toks, int B, f32 delta) {
    const ModelConfig& c = cfg_;
    Impl& m = *m_;
    const int H = c.dim, E = c.n_experts, L = c.latent, K = c.top_k;
    const f32 eps = c.norm_eps;
    if (rows_n_) die("engine: step_rows: a pass of several rows is still open");
    pair_close_("step_rows");
    if (m.mt) die("engine: step_rows with the MTP head in use (it follows single steps and pairs)");
    if (B < 1 || B > opt_.max_rows) die("engine: step_rows: %d rows (at most %d, EngineOptions::max_rows)", B, opt_.max_rows);
    if (!(delta <= 0.0f)) die("engine: step_rows delta = %g must be <= 0", (double)delta);
    if (pos_ + B > opt_.max_ctx) die("engine: context full (%d + %d tokens, max_ctx = %d)", pos_, B, opt_.max_ctx);
    if (opt_.sched != 1 || opt_.trace || opt_.time_attn || !opt_.rank_sum || !opt_.fuse || hook_ || !m.has_moe || !prov_ || !prov_->ranked() ||
        prov_->max_rows() < B || K > 32)
        die("engine: step_rows needs schedule D, the fused kernels, the rank-order sum and a provider built for %d rows", B);
    for (int r = 0; r < B; r++) if (toks[r] < 0 || toks[r] >= c.vocab) die("engine: token id %d out of range (vocabulary %d)", toks[r], c.vocab);
    const u64 launches0 = gpu::launch_count();
    logits_state_ = 0;
    m.hcur = m.hout = m.h;
    auto now = [] { return std::chrono::steady_clock::now(); };
    m.t_last = now();
    auto lap = [&](Phase ph) {
        auto t = now();
        stats_.sec[ph] += std::chrono::duration<double>(t - m.t_last).count();
        m.t_last = t;
    };
    auto at = [](dptr p, int row, size_t floats) { return p + (dptr)((size_t)row * floats * sizeof(f32)); };
    const size_t EL = (size_t)E + (size_t)L, KL = (size_t)K * (size_t)L;
    if (opt_.vram_floor) keep_floor();
    if (opt_.kv_grow) kv_commit(pos_ + B);
    const bool la_on = lookahead_active() && prov_->wants_prefetch();
    if (la_on) { m.stamp++; stats_.la_tokens++; }
    m.fold = la_on;
    m.la_folded = -1;
    m.la_step = la_on;
    for (int r = 0; r < B; r++) m.embedding(ck_, toks[r], opt_.emb_cache, m.emb_h + (size_t)r * (size_t)H);
    lap(PH_EMBED);
    const u32 gk_base = 0xE2000000u | ((u32)B << 12);
    gpu::GraphScope gs(opt_.graphs, gk_base);
    // Single-pass wrappers for B = 1..8 (FP8 MV + small.cpp kMaxB = 8; p12/BF16 MV & ffn_b chunk at 4).
    auto mv_b = [](const Mat& W, dptr x, dptr y, int rows_b) {
        const int max_c = (W.kind == MatKind::FP8) ? 8 : 4;
        if (rows_b <= max_c) { gpu::mv(W, x, y, rows_b); return; }
        for (int r0 = 0; r0 < rows_b; r0 += max_c) {
            const int cb = std::min(max_c, rows_b - r0);
            gpu::mv(W, x + (dptr)((size_t)r0 * (size_t)W.cols * sizeof(f32)), y + (dptr)((size_t)r0 * (size_t)W.rows * sizeof(f32)), cb);
        }
    };
    auto ffn_b = [](const Mat& W1, const Mat& W2, dptr x, dptr tmp, dptr y, int rows_b, f32 clamp) {
        for (int r0 = 0; r0 < rows_b; r0 += 4) {
            const int cb = std::min(4, rows_b - r0);
            gpu::ffn(W1, W2, x + (dptr)((size_t)r0 * (size_t)W1.cols * sizeof(f32)), tmp + (dptr)((size_t)r0 * (size_t)W1.rows * sizeof(f32)),
                     y + (dptr)((size_t)r0 * (size_t)W2.rows * sizeof(f32)), cb, clamp);
        }
    };
    auto layernorm_b = [](dptr x, dptr w, dptr b, dptr y, int rows_b, int width, f32 ln_eps) {
        for (int r0 = 0; r0 < rows_b; r0 += 4) {
            const int cb = std::min(4, rows_b - r0);
            gpu::layernorm(x + (dptr)((size_t)r0 * (size_t)width * sizeof(f32)), w, b, y + (dptr)((size_t)r0 * (size_t)width * sizeof(f32)), cb, width, ln_eps);
        }
    };
    auto streams_init_read_b = [](dptr S, dptr e, int rows_b, int width, const gpu::Read* reads, int n_r, f32 ln_eps) {
        if (rows_b <= 8) { gpu::streams_init_read(S, e, rows_b, width, reads, n_r, ln_eps); return; }
        for (int r0 = 0; r0 < rows_b; r0 += 8) {
            const int cb = std::min(8, rows_b - r0);
            gpu::Read rr[4];
            for (int i = 0; i < n_r; i++) { rr[i] = reads[i]; rr[i].out = reads[i].out + (dptr)((size_t)r0 * (size_t)width * sizeof(f32)); }
            gpu::streams_init_read(S + (dptr)((size_t)r0 * 3 * (size_t)width * sizeof(f32)), e + (dptr)((size_t)r0 * (size_t)width * sizeof(f32)), cb, width, rr, n_r, ln_eps);
        }
    };
    auto residual_n_b = [](dptr S, int rows_b, int width, dptr u, dptr u2, const f32* rw, const f32* rho, const gpu::Read* reads, int n_r, f32 ln_eps) {
        if (rows_b <= 8) { gpu::residual_n(S, rows_b, width, u, u2, rw, rho, reads, n_r, ln_eps); return; }
        for (int r0 = 0; r0 < rows_b; r0 += 8) {
            const int cb = std::min(8, rows_b - r0);
            gpu::Read rr[4];
            for (int i = 0; i < n_r; i++) { rr[i] = reads[i]; rr[i].out = reads[i].out + (dptr)((size_t)r0 * (size_t)width * sizeof(f32)); }
            gpu::residual_n(S + (dptr)((size_t)r0 * 3 * (size_t)width * sizeof(f32)), cb, width,
                            u ? u + (dptr)((size_t)r0 * (size_t)width * sizeof(f32)) : 0,
                            u2 ? u2 + (dptr)((size_t)r0 * (size_t)width * sizeof(f32)) : 0, rw, rho, rr, n_r, ln_eps);
        }
    };
    auto residual_b = [](dptr S, int rows_b, int width, dptr u, dptr u2, const f32* rw, const f32* rho, const gpu::Read* reads, int n_r, f32 ln_eps) {
        if (rows_b <= 8) { gpu::residual(S, rows_b, width, u, u2, rw, rho, reads, n_r, ln_eps); return; }
        for (int r0 = 0; r0 < rows_b; r0 += 8) {
            const int cb = std::min(8, rows_b - r0);
            gpu::Read rr[4];
            for (int i = 0; i < n_r; i++) { rr[i] = reads[i]; rr[i].out = reads[i].out + (dptr)((size_t)r0 * (size_t)width * sizeof(f32)); }
            gpu::residual(S + (dptr)((size_t)r0 * 3 * (size_t)width * sizeof(f32)), cb, width,
                          u ? u + (dptr)((size_t)r0 * (size_t)width * sizeof(f32)) : 0,
                          u2 ? u2 + (dptr)((size_t)r0 * (size_t)width * sizeof(f32)) : 0, rw, rho, rr, n_r, ln_eps);
        }
    };
    gpu::Read rd[4];
    int nr = next_reads(-1, true, rd);
    streams_init_read_b(m.S, m.emb_d, B, H, rd, nr, eps);

    const int ahm = opt_.gpu_ahead;
    const size_t ah_mix = (size_t)opt_.gpu_ahead_mix_mb << 20;
    auto ahead_mixer = [&](int b, size_t bytes) {
        if (b >= n_run_) return;
        const Blk& k = m.blk[(size_t)b];
        gpu::run_ahead_mat(k.spec.mixer == 'M' ? k.wqkvg : k.wqkv, bytes);
    };
    auto queue_mixer = [&](int b) {
        Blk& k = m.blk[(size_t)b];
        if (k.spec.mixer == 'M') {
            const gpu::GdpDims& d = gpu::gdp_dims(k.gdp);
            mv_b(k.wqkvg, m.x, m.qkvg, B);
            if (!k.db_fused) mv_b(k.wdb, m.x, m.db, B);
            const int qstr = k.wqkvg.rows;
            const int dstr = k.db_fused ? k.wqkvg.rows : k.wdb.rows;
            const dptr db_p = k.db_fused ? m.qkvg + (dptr)((size_t)d.qkvg_cols() * sizeof(f32)) : m.db;
            const dptr snap_p = B > 1 ? (m.gsnap + (dptr)(m.gsnap_off[(size_t)b] * sizeof(f32))) : 0;
            gpu::gdp_step_rows(k.gdp, m.qkvg, db_p, m.y, B, qstr, dstr, snap_p, m.gsnap_total);
            mv_b(k.wo, m.y, m.u, B);
        } else {
            const gpu::AttDims& d = gpu::attn_dims(k.att);
            mv_b(k.wqkv, m.x, m.qkv, B);
            mv_b(k.idx_wkw, m.x, m.ikw, B);
            if (pos_ + B > c.idx_topk) {
                layernorm_b(m.x, gpu::attn_qn_w(k.att), gpu::attn_qn_b(k.att), m.xn, B, H, c.idx_eps);
                mv_b(k.idx_wq, m.xn, m.iq, B);
            }
            for (int r0 = 0; r0 < B; r0 += 4) {
                const int cb = std::min(4, B - r0);
                const bool sp = pos_ + r0 + cb > c.idx_topk;
                gpu::attn_step(k.att, at(m.qkv, r0, (size_t)d.qkv_cols()), at(m.ikw, r0, (size_t)d.ikw_cols()),
                               sp ? at(m.iq, r0, (size_t)d.iq_cols()) : 0, at(m.o, r0, (size_t)d.out_cols()), cb, pos_ + r0);
            }
            mv_b(k.wo, m.o, m.u, B);
        }
    };
    const bool bl = opt_.bell && opt_.flush;
    auto u2_of = [&](const Blk& k) -> dptr { return bl ? m.u2_at(k.spec.moe_ord, H) : m.u2; };
    auto queue_plain = [&](int b) {
        Blk& k = m.blk[(size_t)b];
        queue_mixer(b);
        if (k.spec.ffn == 0) {
            nr = next_reads(b, true, rd);
            residual_n_b(m.S, B, H, m.u, 0, k.c_mix.w, k.c_mix.rho, rd, nr, eps);
            return;
        }
        gpu::Read rf;
        memcpy(rf.r, k.c_ffn.r, sizeof(rf.r));
        rf.gain = k.g_ffn;
        rf.out = m.f;
        residual_n_b(m.S, B, H, m.u, 0, k.c_mix.w, k.c_mix.rho, &rf, 1, eps);
        nr = next_reads(b, true, rd);
        ffn_b(k.w1, k.w2, m.f, m.ftmp, m.u2, B, c.act_clamp);
        residual_n_b(m.S, B, H, m.u2, 0, k.c_ffn.w, k.c_ffn.rho, rd, nr, eps);
    };
    // router (+ prediction for every row), readback, mixer, shared expert; readback layout: B router rows, then per
    // depth B rows of predicted logits
    auto queue_front = [&](int b, size_t* n_rd, u32* seq_out) {
        Blk& k = m.blk[(size_t)b];
        const u32 seq = ++m.seq;
        mv_b(k.gate_down, m.xs, m.gd, B);
        size_t n = (size_t)B * EL;
        if (la_on && k.la_tgt[0] >= 0) {
            gpu::Read lr[2];
            int nla = 0;
            for (; nla < opt_.lookahead_depth && k.la_tgt[nla] >= 0; nla++) {
                const Blk& t = m.blk[(size_t)k.la_tgt[nla]];
                memcpy(lr[nla].r, t.r_sc, sizeof(lr[nla].r));
                lr[nla].gain = t.g_sc;
                lr[nla].out = m.xla[nla];
            }
            if (m.la_folded != b) residual_b(m.S, B, H, 0, 0, nullptr, nullptr, lr, nla, eps);
            for (int i = 0; i < nla; i++, n += (size_t)B * (size_t)E)
                mv_b(m.blk[(size_t)k.la_tgt[i]].gate, m.xla[i], m.gd + (dptr)(n * sizeof(f32)), B);
        }
        if (ahm & 4) ahead_mixer(b, std::min(ah_mix, (size_t)8 << 20));
        gpu::to_host(m.gd, m.gd_d, (int)n, m.flag_d, seq);
        queue_mixer(b);
        gpu::Read rf;
        memcpy(rf.r, k.c_ffn.r, sizeof(rf.r));
        rf.gain = k.g_ffn;
        rf.out = m.f;
        if (ahm & 16) gpu::run_ahead_mat(k.sw1);
        residual_n_b(m.S, B, H, m.u, 0, k.c_mix.w, k.c_mix.rho, &rf, 1, eps);
        nr = next_reads(b, true, rd);
        ffn_b(k.sw1, k.sw2, m.f, m.ftmp, u2_of(k), B, c.act_clamp);
        *n_rd = n;
        *seq_out = seq;
    };
    // the MoE block that ends the gated batch of block b (engine.cpp step_impl next_moe)
    auto next_moe = [&](int b) {
        for (int t = b + 1; t < n_run_; t++) {
            if (m.blk[(size_t)t].spec.ffn == 'E') return t;
            if (m.blk[(size_t)t].spec.ffn != 0) return -1;
        }
        return -1;
    };
    int last_moe = -1;
    for (int t = 0; t < n_run_; t++) if (m.blk[(size_t)t].spec.ffn == 'E') last_moe = t;
    struct Pend { u32 g = 0; int b = -1; u32 mask[8] = {}; f32 w[8][32] = {}; gpu::Read rd[4]; int nr = 0; } bp;
    // Routed sum + latent norm of every row. g != 0: row 0 waits for doorbell g; the sums of the other rows follow it on
    // the stream with its outcome word as their doorbell (1 when the gate opened): they read the CPU rows as the gate
    // does, and do nothing when it gave up.
    auto sums = [&](int b, const u32* mask, const f32 (*w)[32], u32 g) {
        const Blk& k = m.blk[(size_t)b];
        const dptr yc = at(m.yc_d, k.spec.moe_ord, (size_t)m.rows * KL);
        if (!g) {
            gpu::moe_sum_rmsnorm_rows(m.yg, yc, B, mask, w, K, k.lnorm, m.zn, L, eps, nullptr, 0, 0);
        } else {
            gpu::Bell bell;
            bell.bell_d = m.bell_d;
            bell.run_d = m.brun_d;
            bell.res_d = m.bres_d;
            bell.limit_us = (u32)opt_.bell_limit_us;
            bell.sleep_ns = opt_.bell_sleep_ns;
            gpu::moe_sum_rmsnorm_rows(m.yg, yc, B, mask, w, K, k.lnorm, m.zn, L, eps, &bell, g,
                                      m.bspin_d + (dptr)((size_t)k.spec.moe_ord * sizeof(u32)));
        }
    };
    auto tail = [&](int b, const gpu::Read* r, int n) {
        const Blk& k = m.blk[(size_t)b];
        mv_b(k.up, m.zn, m.routed, B);
        residual_n_b(m.S, B, H, m.routed, u2_of(k), k.c_ffn.w, k.c_ffn.rho, r, n, eps);
    };
    std::vector<f32> pk((size_t)std::max(E, 1));
    std::vector<int> pid;
    int skip_to = -1, pre_b = -1;
    size_t n_rd = 0;
    u32 seq = 0;
    for (int b = 0; b < n_run_; b++) {
        if (b < skip_to) continue;
        Blk& k = m.blk[(size_t)b];
        if (k.spec.ffn != 'E') { queue_plain(b); continue; }
        if (pre_b == b) {
            pre_b = -1;
            if (wait_flag_bell(m.flag_h, seq, m.bres_h, bp.g)) {
                stats_.bell.spin_us += (double)((volatile u32*)m.bspin_h)[m.blk[(size_t)bp.b].spec.moe_ord];
            } else {                                          // the gate gave up: the same kernels again, without it
                lap(PH_SYNC_A);
                stats_.bell.given_up++;
                sums(bp.b, bp.mask, bp.w, 0);
                tail(bp.b, bp.rd, bp.nr);
                for (int t = bp.b + 1; t < b; t++) queue_plain(t);
                queue_front(b, &n_rd, &seq);
                gpu::flush();
                lap(PH_QUEUE);
                wait_flag(m.flag_h, seq);
            }
            bp.g = 0;
        } else {
            gpu::graph_key(gk_base | (u32)(b * 4 + 1));
            queue_front(b, &n_rd, &seq);
            lap(PH_QUEUE);
            gpu::flush();
            wait_flag(m.flag_h, seq);
        }
        memcpy(m.h_gd.data(), m.gd_h, n_rd * sizeof(f32));
        lap(PH_SYNC_A);
        // routing of every row, one provider step
        u32 mask[8] = {};
        f32 w[8][32] = {};
        const f32* rin[8] = {};
        for (int r = 0; r < B; r++) {
            const f32* row = m.h_gd.data() + (size_t)r * EL;
            rin[r] = row + E;
            route_topk(row, k.rbias.empty() ? nullptr : k.rbias.data(), E, K, c.routed_scale, c.bias_in_score_space, m.r_ids.data() + (size_t)r * (size_t)K,
                       w[r], nullptr, opt_.host_trim);
        }
        prov_->begin_rows(k.spec.moe_ord, m.r_ids.data(), K, B, m.g_slots, m.g_ranks);
        const bool cpu = prov_->has_cpu_work();
        f32* yrow = m.yc_h + (size_t)k.spec.moe_ord * (size_t)m.rows * KL;
        if (cpu) prov_->start_rows(rin, B, yrow);
        stats_.moe_blocks++;
        stats_.ranked_blocks++;
        stats_.gpu_pairs += m.g_slots.size();
        stats_.cpu_pairs += (u64)(B * K) - m.g_slots.size();
        if (cpu) stats_.cpu_blocks++;
        lap(PH_ROUTE);
        // Deduplicated multi-row GPU expert execution: reads each unique VRAM expert's W1 ONCE across all B rows!
        if (!m.g_slots.empty()) {
            const size_t np = m.g_slots.size();
            std::vector<int> sl(np), in_b(np), rk(np);
            int ng = 0;
            for (size_t i = 0; i < np; i++) {
                const int q = m.g_ranks[i];
                const int r = q / K;
                const int k_idx = q % K;
                mask[r] |= 1u << k_idx;
                sl[ng] = m.g_slots[i];
                in_b[ng] = r;
                rk[ng] = q; // output row in m.yg is r*K + k_idx == q!
                ng++;
            }
            if (ng) {
                gpu::GraphPause gp(true);
                gpu::experts_run_y_batch(slab_, m.gd + (dptr)((size_t)E * sizeof(f32)), (int)EL,
                                         m.yg, B, ng, sl.data(), in_b.data(), rk.data(), c.act_clamp);
            }
        }
        const int nb = bl && cpu ? next_moe(b) : -1;
        const int nr_b = nr;
        gpu::Read rd_b[4];
        for (int i = 0; i < nr; i++) rd_b[i] = rd[i];
        auto predict = [&] {                                  // reads for the block(s) ahead: the best of every row, by rank
            if (!la_on) return;
            lap(PH_QUEUE);
            const f32* lg = m.h_gd.data() + (size_t)B * EL;
            for (int d = 0; d < opt_.lookahead_depth && k.la_tgt[d] >= 0; d++, lg += (size_t)B * (size_t)E) {
                const Blk& t = m.blk[(size_t)k.la_tgt[d]];
                const int pd = d == 0 ? opt_.lookahead : opt_.lookahead2;
                pid.assign((size_t)(B * pd), 0);
                for (int r = 0; r < B; r++) {
                    for (int e = 0; e < E; e++) {
                        const f32 x = lg[(size_t)r * (size_t)E + (size_t)e];
                        const f32 v = (c.bias_in_score_space ? sigmoidf(x) : x) + (t.rbias.empty() ? 0.0f : t.rbias[(size_t)e]);
                        pk[(size_t)e] = v != v ? INFINITY : v;
                    }
                    top_p_ids(pk.data(), E, pd, m.la_ids.data(), m.la_tmp);
                    for (int i = 0; i < pd; i++) pid[(size_t)(i * B + r)] = m.la_ids[(size_t)i];
                }
                prov_->prefetch(t.spec.moe_ord, pid.data(), B * pd);
                stats_.la_ids += (u64)(B * pd);
            }
            lap(PH_LOOKAHEAD);
        };
        if (nb >= 0) {
            predict();
            const u32 g = ++m.bseq;
            if (g == 0x7FFFFFFFu) m.bseq = 0;
            gpu::graph_key(gk_base | (u32)(b * 4 + 2));
            {
                gpu::RunIfScope ri(m.brun_d);
                if ((ahm & 1) && (prov_->pending_misses() > 0 || B * K - (int)m.g_slots.size() >= opt_.gpu_ahead_min_cpu)) {
                    gpu::run_ahead_mat(k.up);
                    if (m.blk[(size_t)b + 1].spec.ffn == 'E') gpu::run_ahead_mat(m.blk[(size_t)b + 1].gate_down);
                    ahead_mixer(b + 1, ah_mix);
                }
                sums(b, mask, w, g);
                tail(b, rd_b, nr_b);
                bp.g = g;
                bp.b = b;
                memcpy(bp.mask, mask, sizeof mask);
                memcpy(bp.w, w, sizeof w);
                for (int i = 0; i < nr_b; i++) bp.rd[i] = rd_b[i];
                bp.nr = nr_b;
                for (int t = b + 1; t < nb; t++) queue_plain(t);
                queue_front(nb, &n_rd, &seq);
            }
            pre_b = skip_to = nb;
            gpu::flush();
            stats_.bell.gates++;
            lap(PH_QUEUE);
            prov_->finish_rows(rin, B, yrow);
            std::atomic_thread_fence(std::memory_order_release);
            *(volatile u32*)m.bell_h = g;
            lap(PH_FINISH);
            continue;
        }
        if (cpu && opt_.flush) gpu::flush();
        predict();
        if (cpu) {
            lap(PH_QUEUE);
            prov_->finish_rows(rin, B, yrow);
            lap(PH_FINISH);
        }
        if (b == last_moe) prov_->moe_done();
        gpu::graph_key(gk_base | (u32)(b * 4 + 3));
        sums(b, mask, w, 0);
        tail(b, rd_b, nr_b);
    }
    if (pre_b >= 0 || bp.g) die("engine: internal error: a doorbell gate is still pending at the end of the pass");
    gpu::graph_key(gk_base | 4095u);
    rows_n_ = B;
    rows_kept_ = 1;
    pos_ += 1;
    stats_.row_passes++;
    stats_.row_rows += (u64)B;
    stats_.row_kept++;
    lap(PH_QUEUE);
    for (int r = 0; r < 8; ++r) m.rows_batch_ok[r] = false;
    const LogitCands* cd = nullptr;
    if (h2_on_ && h2_skip_ == 0 && B > 1 && B <= 8) {
        const auto th0 = std::chrono::steady_clock::now();
        const int first = std::min(opt_.cand_cap, 254);
        const size_t full_stride = (gpu::cand_out_bytes(opt_.cand_cap) + 63) & ~(size_t)63;
        const size_t np = gpu::head2_part_count(cfg_.vocab);
        if (m.rows_head_cap < B) {
            if (m.rows_u_d) gpu::release(m.rows_u_d);
            if (m.rows_part_d) gpu::release(m.rows_part_d);
            if (m.rows_cand_out_d) gpu::release(m.rows_cand_out_d);
            m.rows_head_cap = std::max(B, m.rows);
            m.rows_cand_stride = full_stride;
            m.rows_u_d = gpu::alloc_n<f32>((size_t)m.rows_head_cap * (size_t)cfg_.vocab);
            m.rows_part_d = gpu::alloc((size_t)m.rows_head_cap * np * sizeof(u64));
            m.rows_cand_out_d = gpu::alloc((size_t)m.rows_head_cap * m.rows_cand_stride);
        }
        gpu::head2_select_batch(m.h2, m.h, B, delta, m.rows_u_d, m.rows_part_d, m.h2_scr, m.h2_cap2,
                                m.rows_cand_out_d, m.rows_cand_stride, opt_.cand_cap);
        const size_t stride_u32 = m.rows_cand_stride / 4;
        const size_t first_bytes = gpu::cand_out_bytes(first);
        m.rows_h_cand.resize((size_t)B * stride_u32);
        // Download all B rows' headers+first candidates in one sync (only when stride is small, or contiguous copy)
        if (B * m.rows_cand_stride <= 262144) {
            gpu::download(m.rows_h_cand.data(), m.rows_cand_out_d, (size_t)B * m.rows_cand_stride);
        } else {
            for (int r = 0; r < B; ++r) {
                gpu::download(m.rows_h_cand.data() + (size_t)r * stride_u32,
                              m.rows_cand_out_d + (dptr)((size_t)r * m.rows_cand_stride), first_bytes);
            }
        }
        m.rows_batch_delta = delta;
        for (int r = 0; r < B; ++r) {
            u32* hc = m.rows_h_cand.data() + (size_t)r * stride_u32;
            if (hc[2] != 0) continue; // void or over cap2 -> fallback to row_head_ on demand
            const u32 total = hc[0];
            if (total > (u32)opt_.cand_cap) continue;
            if (B * m.rows_cand_stride > 262144 && total > (u32)first) {
                gpu::download(hc + 4 + 2 * (size_t)first,
                              m.rows_cand_out_d + (dptr)((size_t)r * m.rows_cand_stride + 16 + 8 * (size_t)first),
                              8 * ((size_t)total - (size_t)first));
            }
            m.h2_pairs.resize(total);
            for (u32 i = 0; i < total; ++i) m.h2_pairs[i] = {hc[4 + 2 * (size_t)i], hc[5 + 2 * (size_t)i]};
            std::sort(m.h2_pairs.begin(), m.h2_pairs.end());
            m.rows_cand_id[r].resize(total);
            m.rows_cand_val[r].resize(total);
            for (u32 i = 0; i < total; ++i) {
                m.rows_cand_id[r][i] = (int)m.h2_pairs[i].first;
                memcpy(&m.rows_cand_val[r][i], &m.h2_pairs[i].second, 4);
            }
            LogitCands lc;
            lc.n = (int)total;
            memcpy(&lc.max, &hc[1], 4);
            lc.id = m.rows_cand_id[r].data();
            lc.val = m.rows_cand_val[r].data();
            m.rows_cands[r] = lc;
            m.rows_batch_ok[r] = true;
            stats_.h2_steps++;
            stats_.h2_rows += hc[3];
            stats_.cand_steps++;
            stats_.logit_steps++;
            stats_.cand_total += total;
            stats_.cand_fit++;
        }
        stats_.sec[PH_LOGITS] += std::chrono::duration<double>(std::chrono::steady_clock::now() - th0).count();
        if (m.rows_batch_ok[0]) {
            h2_partial_ = true;
            logits_state_ = 2;
            h2_backoff_ = 0;
            cd = &m.rows_cands[0];
        }
    } else if (!h2_on_ && m.out.w && B > 1 && B <= 8) {
        // Fast batched MXFP8 / Mat verify head: ONE mv_b pass reads 0.83 GB lm_head ONCE for all B rows (~1.05 ms)!
        const auto th0 = std::chrono::steady_clock::now();
        const int first = std::min(opt_.cand_cap, 254);
        const size_t full_stride = (gpu::cand_out_bytes(opt_.cand_cap) + 63) & ~(size_t)63;
        if (m.rows_logits_cap < B) {
            if (m.rows_logits_d) gpu::release(m.rows_logits_d);
            if (m.rows_cand_out_d) gpu::release(m.rows_cand_out_d);
            m.rows_logits_cap = std::max(B, m.rows);
            m.rows_cand_stride = full_stride;
            m.rows_logits_d = gpu::alloc_n<f32>((size_t)m.rows_logits_cap * (size_t)cfg_.vocab);
            m.rows_cand_out_d = gpu::alloc((size_t)m.rows_logits_cap * m.rows_cand_stride);
        }
        mv_b(m.out, m.h, m.rows_logits_d, B);
        if (delta == 0.0f) {
            // Fast greedy argmax path: 2 batched launches + 8*B bytes download (saves 10 launches + 256 KB PCIe!)
            gpu::logits_argmax_rows(m.rows_logits_d, B, cfg_.vocab, m.cand_scr, m.rows_cand_out_d);
            u32 am[16] = {};
            gpu::download(am, m.rows_cand_out_d, (size_t)B * 8);
            m.rows_batch_delta = delta;
            for (int r = 0; r < B; ++r) {
                m.rows_cand_id[r].assign(1, (int)am[2 * r]);
                f32 v = 0.0f;
                memcpy(&v, &am[2 * r + 1], 4);
                m.rows_cand_val[r].assign(1, v);
                LogitCands lc;
                lc.n = 1;
                lc.max = v;
                lc.id = m.rows_cand_id[r].data();
                lc.val = m.rows_cand_val[r].data();
                m.rows_cands[r] = lc;
                m.rows_batch_ok[r] = true;
                stats_.cand_steps++;
                stats_.logit_steps++;
                stats_.cand_total += 1;
                stats_.cand_fit++;
            }
        } else {
            for (int r = 0; r < B; ++r) {
                gpu::logits_cand(m.rows_logits_d + (dptr)((size_t)r * (size_t)cfg_.vocab * sizeof(f32)),
                                 cfg_.vocab, delta, m.cand_scr,
                                 m.rows_cand_out_d + (dptr)((size_t)r * m.rows_cand_stride), opt_.cand_cap);
            }
            const size_t stride_u32 = m.rows_cand_stride / 4;
            const size_t first_bytes = gpu::cand_out_bytes(first);
            m.rows_h_cand.resize((size_t)B * stride_u32);
            if (B * m.rows_cand_stride <= 262144) {
                gpu::download(m.rows_h_cand.data(), m.rows_cand_out_d, (size_t)B * m.rows_cand_stride);
            } else {
                for (int r = 0; r < B; ++r) {
                    gpu::download(m.rows_h_cand.data() + (size_t)r * stride_u32,
                                  m.rows_cand_out_d + (dptr)((size_t)r * m.rows_cand_stride), first_bytes);
                }
            }
            m.rows_batch_delta = delta;
            for (int r = 0; r < B; ++r) {
                u32* hc = m.rows_h_cand.data() + (size_t)r * stride_u32;
                const u32 total = hc[0];
                if (total > (u32)opt_.cand_cap) continue;
                if (B * m.rows_cand_stride > 262144 && total > (u32)first) {
                    gpu::download(hc + 4 + 2 * (size_t)first,
                                  m.rows_cand_out_d + (dptr)((size_t)r * m.rows_cand_stride + 16 + 8 * (size_t)first),
                                  8 * ((size_t)total - (size_t)first));
                }
                m.h2_pairs.resize(total);
                for (u32 i = 0; i < total; ++i) m.h2_pairs[i] = {hc[4 + 2 * (size_t)i], hc[5 + 2 * (size_t)i]};
                std::sort(m.h2_pairs.begin(), m.h2_pairs.end());
                m.rows_cand_id[r].resize(total);
                m.rows_cand_val[r].resize(total);
                for (u32 i = 0; i < total; ++i) {
                    m.rows_cand_id[r][i] = (int)m.h2_pairs[i].first;
                    memcpy(&m.rows_cand_val[r][i], &m.h2_pairs[i].second, 4);
                }
                LogitCands lc;
                lc.n = (int)total;
                memcpy(&lc.max, &hc[1], 4);
                lc.id = m.rows_cand_id[r].data();
                lc.val = m.rows_cand_val[r].data();
                m.rows_cands[r] = lc;
                m.rows_batch_ok[r] = true;
                stats_.cand_steps++;
                stats_.logit_steps++;
                stats_.cand_total += total;
                stats_.cand_fit++;
            }
        }
        stats_.sec[PH_LOGITS] += std::chrono::duration<double>(std::chrono::steady_clock::now() - th0).count();
        if (m.rows_batch_ok[0]) {
            h2_partial_ = false;
            logits_state_ = 2;
            cd = &m.rows_cands[0];
        }
    }
    if (!cd) cd = row_head_(delta);
    stats_.launches += gpu::launch_count() - launches0;
    return cd;
}

const LogitCands* Engine::row_next(f32 delta) {
    if (!rows_n_ || rows_kept_ >= rows_n_) die("engine: row_next: no row left (%d of %d returned)", rows_kept_, rows_n_);
    const u64 launches0 = gpu::launch_count();
    const int idx = rows_kept_++;
    m_->hcur = m_->h + (dptr)((size_t)idx * (size_t)cfg_.dim * sizeof(f32));
    pos_ += 1;
    stats_.row_kept++;
    if (idx < 8 && m_->rows_batch_ok[idx] && delta == m_->rows_batch_delta) {
        h2_partial_ = h2_on_;
        logits_state_ = 2;
        return &m_->rows_cands[idx];
    }
    const LogitCands* cd = row_head_(delta);
    stats_.launches += gpu::launch_count() - launches0;
    return cd;
}

void Engine::rows_end() {
    if (!rows_n_) return;
    Impl& m = *m_;
    if (rows_kept_ < rows_n_)
        for (int b = 0; b < n_run_; b++) {
            Blk& k = m.blk[(size_t)b];
            if (k.gdp) gpu::gdp_load(k.gdp, m.gsnap + (dptr)(((size_t)(rows_kept_ - 1) * m.gsnap_total + m.gsnap_off[(size_t)b]) * sizeof(f32)));
            if (k.att) gpu::attn_truncate(k.att, pos_);
        }
    rows_n_ = 0;
    const auto t0 = std::chrono::steady_clock::now();
    prov_->end_token();
    stats_.sec[PH_END] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    stats_.tokens++;
}

// The candidates of the row whose hidden state is m.hcur (engine.cpp step_impl's candidate mode): the two-pass head, else the full pass.
const LogitCands* Engine::row_head_(f32 delta) {
    Impl& m = *m_;
    const auto t0 = std::chrono::steady_clock::now();
    auto done = [&] { stats_.sec[PH_LOGITS] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    const dptr h = m.hcur;
    bool two = false;
    if (h2_on_ && h2_skip_ > 0) { h2_skip_--; stats_.h2_skipped++; }
    else if (h2_on_) {
        gpu::head2_select(m.h2, h, delta, m.logits, m.h2_scr, m.h2_cap2, m.cand_out, opt_.cand_cap);
        two = true;
        stats_.h2_steps++;
    }
    const int first = std::min(opt_.cand_cap, 254);
    if (two) {
        gpu::download(m.h_cand.data(), m.cand_out, gpu::cand_out_bytes(first));
        if (m.h_cand[2] != 0) {                               // no selection: the full pass, and a pause of the coarse one
            two = false;
            (m.h_cand[2] == 1 ? stats_.h2_full_flag : stats_.h2_full_cap)++;
            h2_backoff_ = h2_backoff_ ? std::min(2 * h2_backoff_, 32) : 1;
            h2_skip_ = h2_backoff_;
            h2_skip_delta_ = delta;
        } else stats_.h2_rows += m.h_cand[3];
    }
    if (!two) {
        head_full_();
        gpu::logits_cand(m.logits, cfg_.vocab, delta, m.cand_scr, m.cand_out, opt_.cand_cap);
        gpu::download(m.h_cand.data(), m.cand_out, gpu::cand_out_bytes(first));
    }
    h2_partial_ = two;
    logits_state_ = 2;
    stats_.cand_steps++;
    stats_.logit_steps++;
    const u32 total = m.h_cand[0];
    cands_ = LogitCands();
    if (total > (u32)opt_.cand_cap) {
        cands_.n = -1;
        done();
        return nullptr;                                       // fetch_logits() gives the whole row
    }
    memcpy(&cands_.max, &m.h_cand[1], 4);
    if (total > (u32)first) gpu::download(m.h_cand.data() + 4 + 2 * (size_t)first, m.cand_out + 16 + 8 * (dptr)first, 8 * ((size_t)total - (size_t)first));
    m.h2_pairs.resize(total);
    for (u32 i = 0; i < total; i++) m.h2_pairs[i] = {m.h_cand[4 + 2 * (size_t)i], m.h_cand[5 + 2 * (size_t)i]};
    std::sort(m.h2_pairs.begin(), m.h2_pairs.end());
    for (u32 i = 0; i < total; i++) { m.cand_id[i] = (int)m.h2_pairs[i].first; memcpy(&m.cand_val[i], &m.h2_pairs[i].second, 4); }
    cands_.n = (int)total;
    cands_.id = m.cand_id.data();
    cands_.val = m.cand_val.data();
    stats_.cand_total += total;
    stats_.cand_fit++;
    if (two) h2_backoff_ = 0;
    done();
    return &cands_;
}
