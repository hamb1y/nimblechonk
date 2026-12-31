// ckpt.cpp — safetensors shard headers, name -> TensorInfo map, positional thread-safe reads (docs/spec/01 §0).
#include "ckpt.h"

#include <algorithm>
#include <string_view>
#include <unordered_map>

#include "platform/fs.h"
#include "platform/io.h"
#include "platform/mem.h"
#include "platform/platform.h"

namespace nc {

const char* dtype_name(DType d) {
    switch (d) {
    case DType::BF16: return "BF16";
    case DType::F32: return "F32";
    case DType::U8: return "U8";
    case DType::OTHER: return "OTHER";
    }
    return "?";
}

struct Checkpoint::Impl {
    std::string dir;
    std::vector<std::string> paths;     // full path per shard
    std::vector<std::string> files;     // file name per shard
    std::vector<plat::FileHandle> handles; // O_DIRECT / FILE_FLAG_NO_BUFFERING
    std::vector<u64> aligns;            // alignment of the reads of each shard
    std::vector<u64> sizes;
    std::vector<TensorInfo> tensors;
    std::unordered_map<std::string_view, u32> by_name;   // views into tensors[i].name (the vector is never resized after open)

    ~Impl() {
        for (plat::FileHandle& h : handles)
            if (h) plat::close_file(h);
    }
};

namespace {

constexpr u64 kMinAlign = 4096;
constexpr size_t kPiece = (size_t)2 << 20; // bytes per request; a long range keeps kSlots requests in flight
constexpr int kSlots = 2;

struct TlsReader {
    u8* buf[kSlots] = {};
    size_t cap[kSlots] = {};
    ~TlsReader() {
        for (u8* p : buf) if (p) plat::vm_free(p);
    }
    u8* room(int i, size_t n) {
        if (cap[i] < n) {
            if (buf[i]) plat::vm_free(buf[i]);
            cap[i] = (std::max(n, (size_t)65536) + 65535) & ~(size_t)65535;
            buf[i] = static_cast<u8*>(plat::vm_alloc(cap[i]));
            if (!buf[i]) die("checkpoint: out of memory for a read buffer of %zu bytes", cap[i]);
        }
        return buf[i];
    }
};

// [offset, offset + n) of the file into dst (any address). `align`: a power of two, a multiple of the sector size.
void pread_all(plat::FileHandle h, const char* path, u64 align, u64 offset, u64 n, void* dst) {
    if (n == 0) return;
    thread_local TlsReader tls;
    const u64 a0 = offset & ~(align - 1), a1 = (offset + n + align - 1) & ~(align - 1);
    const size_t piece = std::max<size_t>(kPiece, (size_t)align);
    for (u64 at = a0; at < a1;) {
        const u32 len = (u32)std::min<u64>(piece, a1 - at);
        u8* b = tls.room(0, len);
        u32 got = 0;
        u32 err = 0;
        plat::IoStatus st = plat::pread_exact(h, at, b, len, &got, &err);
        if (st == plat::IoStatus::Error) {
            die("read error in %s at offset %llu (%u bytes, %s)", path, (unsigned long long)at, len, plat::error_string(err).c_str());
        }
        if (st == plat::IoStatus::Eof) {
            die("unexpected end of file in %s at offset %llu", path, (unsigned long long)at);
        }
        const u64 lo = std::max(at, offset), hi = std::min(at + len, offset + n);
        if (at + got < hi) die("unexpected end of file in %s at offset %llu", path, (unsigned long long)(at + got));
        memcpy((u8*)dst + (lo - offset), b + (lo - at), (size_t)(hi - lo));
        at += len;
    }
}

u64 sector_align(plat::FileHandle h) {
    const u64 a = std::max<u64>(kMinAlign, plat::storage_sector_size(h));
    return (a & (a - 1)) || a > kPiece ? kMinAlign : a;
}

bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}
bool starts_with(std::string_view s, std::string_view prefix) { return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0; }

} // namespace

// ------------------------------------------------------------------------------------------------ open
Checkpoint Checkpoint::open(const std::string& dir_in, const std::string& params_override) {
    Checkpoint ck;
    ck.impl = std::make_shared<Impl>();
    Impl& im = *ck.impl;
    im.dir = dir_in;
    while (im.dir.size() > 1 && (im.dir.back() == '/' || im.dir.back() == '\\')) im.dir.pop_back();
    if (im.dir.empty()) die("checkpoint: empty directory name");
    if (!plat::is_directory(im.dir)) die("checkpoint: %s is not a directory", im.dir.c_str());

    // ---- list the shards
    {
        for (const plat::DirEntry& de : plat::list_dir(im.dir, "*.safetensors")) {
            if (de.is_dir) continue;
            if (ends_with(de.name, ".safetensors")) im.files.push_back(de.name);
        }
        if (im.files.empty()) die("checkpoint: no *.safetensors file in %s", im.dir.c_str());
        std::sort(im.files.begin(), im.files.end());
    }

    // ---- headers
    u64 total_bytes = 0;
    for (size_t s = 0; s < im.files.size(); s++) {
        std::string path = im.dir + "/" + im.files[s];
        uint32_t err = 0;
        plat::FileHandle h = plat::open_file(path, plat::OPEN_READ | plat::OPEN_EXISTING | plat::OPEN_DIRECT | plat::OPEN_ASYNC, nullptr, &err);
        if (!h) die("checkpoint: cannot open %s (%s)", path.c_str(), plat::error_string(err).c_str());
        uint64_t fsize = 0;
        if (!plat::file_size(h, &fsize)) {
            plat::close_file(h);
            die("checkpoint: cannot get the size of %s (%s)", path.c_str(), plat::error_string(plat::last_error()).c_str());
        }
        im.paths.push_back(path);
        im.handles.push_back(h);
        im.sizes.push_back(fsize);
        const u64 al = sector_align(h);
        im.aligns.push_back(al);
        if (fsize < 8) die("checkpoint: %s is too small to be a safetensors file", path.c_str());
        u8 lenb[8];
        pread_all(h, path.c_str(), al, 0, 8, lenb);
        u64 hlen = 0;
        for (int k = 7; k >= 0; k--) hlen = (hlen << 8) | lenb[k];
        if (hlen < 2 || hlen > ((u64)1 << 30) || 8 + hlen > fsize)
            die("checkpoint: %s has an implausible header length %llu (file size %llu)", path.c_str(), (unsigned long long)hlen, (unsigned long long)fsize);
        std::vector<char> hbuf((size_t)hlen);
        pread_all(h, path.c_str(), al, 8, hlen, hbuf.data());
        Json hdr = Json::parse(hbuf.data(), hbuf.size());
        if (!hdr.is_object()) die("checkpoint: the header of %s is not a JSON object", path.c_str());
        u64 data0 = 8 + hlen;
        im.tensors.reserve(im.tensors.size() + hdr.size());
        for (size_t k = 0; k < hdr.size(); k++) {
            const std::string& name = hdr.key(k);
            if (name == "__metadata__") continue;
            const Json& e = hdr.at(k);
            if (!e.is_object()) die("checkpoint: %s: entry \"%s\" is not an object", path.c_str(), name.c_str());
            TensorInfo t;
            t.name = name;
            const std::string& dt = e.at("dtype").as_string();
            u64 esize = 0;
            if (dt == "BF16") { t.dtype = DType::BF16; esize = 2; }
            else if (dt == "F32") { t.dtype = DType::F32; esize = 4; }
            else if (dt == "U8") { t.dtype = DType::U8; esize = 1; }
            else t.dtype = DType::OTHER;
            const Json& shp = e.at("shape");
            if (!shp.is_array()) die("checkpoint: %s: \"%s\" has no shape array", path.c_str(), name.c_str());
            u64 numel = 1;
            for (size_t d = 0; d < shp.size(); d++) {
                i64 v = shp.at(d).as_i64();
                if (v < 0) die("checkpoint: %s: \"%s\" has a negative dimension", path.c_str(), name.c_str());
                t.shape.push_back(v);
                // bound 2^60: numel * element size (<= 4) below must not wrap around 2^64, or a corrupt header whose
                // shape multiplies to 2^62 would pass the byte-count check with an empty data range
                if (v != 0 && numel > ((u64)1 << 60) / (u64)v) die("checkpoint: %s: \"%s\" has an overflowing shape", path.c_str(), name.c_str());
                numel *= (u64)v;
            }
            const Json& off = e.at("data_offsets");
            if (!off.is_array() || off.size() != 2) die("checkpoint: %s: \"%s\" has no data_offsets pair", path.c_str(), name.c_str());
            i64 b0 = off.at(0).as_i64(), b1 = off.at(1).as_i64();
            if (b0 < 0 || b1 < b0 || data0 + (u64)b1 > fsize)
                die("checkpoint: %s: \"%s\" has data_offsets [%lld, %lld) outside the file (data section of %llu bytes) — truncated download?",
                    path.c_str(), name.c_str(), (long long)b0, (long long)b1, (unsigned long long)(fsize - data0));
            t.shard = (int)s;
            t.offset = data0 + (u64)b0;
            t.nbytes = (u64)(b1 - b0);
            if (esize && t.nbytes != numel * esize)
                die("checkpoint: %s: \"%s\" (%s) has %llu bytes but its shape needs %llu", path.c_str(), name.c_str(), dt.c_str(),
                    (unsigned long long)t.nbytes, (unsigned long long)(numel * esize));
            total_bytes += t.nbytes;
            im.tensors.push_back(std::move(t));
        }
    }
    im.by_name.reserve(im.tensors.size() * 2);
    for (size_t k = 0; k < im.tensors.size(); k++) {
        auto ins = im.by_name.emplace(std::string_view(im.tensors[k].name), (u32)k);
        if (!ins.second)
            die("checkpoint: tensor \"%s\" appears twice (%s and %s)", im.tensors[k].name.c_str(),
                im.files[(size_t)im.tensors[ins.first->second].shard].c_str(), im.files[(size_t)im.tensors[k].shard].c_str());
    }

    // ---- shard index (optional): every tensor must be where the index says, and nothing may be missing
    {
        std::string ipath = im.dir + "/consolidated.safetensors.index.json";
        std::vector<char> buf;
        if (read_file(ipath, buf)) {
            Json idx = Json::parse(buf.data(), buf.size());
            const Json* wm = idx.find("weight_map");
            if (!wm || !wm->is_object()) die("checkpoint: %s has no weight_map object", ipath.c_str());
            for (size_t k = 0; k < wm->size(); k++) {
                const std::string& name = wm->key(k);
                std::string file = wm->at(k).as_string();
                size_t sl = file.find_last_of("/\\");
                if (sl != std::string::npos) file = file.substr(sl + 1);
                auto it = im.by_name.find(std::string_view(name));
                if (it == im.by_name.end())
                    die("checkpoint: tensor \"%s\" is listed in the shard index (file %s) but is in no shard header — missing or incomplete shard?",
                        name.c_str(), file.c_str());
                const std::string& actual = im.files[(size_t)im.tensors[it->second].shard];
                if (actual != file)
                    die("checkpoint: tensor \"%s\" is in %s but the shard index says %s", name.c_str(), actual.c_str(), file.c_str());
            }
            if (wm->size() != im.tensors.size())
                die("checkpoint: the shard index lists %zu tensors but the shard headers contain %zu", wm->size(), im.tensors.size());
            if (const Json* md = idx.find("metadata"); md && md->is_object()) {
                if (const Json* ts = md->find("total_size"); ts && ts->is_number() && (u64)ts->as_i64() != total_bytes)
                    die("checkpoint: the shard index states total_size %lld but the headers describe %llu bytes", (long long)ts->as_i64(),
                        (unsigned long long)total_bytes);
            }
        }
    }

    // ---- params
    {
        std::string ppath = im.dir + "/params.json";
        if (!file_exists(ppath)) {
            if (params_override.empty())
                die("checkpoint: %s has no params.json and no params override file was given", im.dir.c_str());
            if (!file_exists(params_override))
                die("checkpoint: %s has no params.json and the params override %s does not exist", im.dir.c_str(), params_override.c_str());
            ppath = params_override;
        }
        ck.params = Json::parse_file(ppath);
        ck.cfg = ModelConfig::from_params(ck.params);
    }

    // ---- which optional families carry FP8 scales (reference rule fp8_scales.py: all or none per family)
    {
        auto family = [&](bool mtp, std::initializer_list<const char*> members, const char* what) {
            size_t n = 0, scaled = 0;
            std::string example_scaled, example_plain;
            for (const TensorInfo& t : im.tensors) {
                if (starts_with(t.name, "mtp_") != mtp) continue;
                bool match = false;
                for (const char* m : members)
                    if (ends_with(t.name, std::string(".") + m + ".weight")) { match = true; break; }
                if (!match) continue;
                n++;
                std::string base = t.name.substr(0, t.name.size() - 6);       // strip "weight"
                if (im.by_name.count(std::string_view(base + "qscale_weight")) || im.by_name.count(std::string_view(base + "weight_scale"))) {
                    scaled++;
                    example_scaled = t.name;
                } else {
                    example_plain = t.name;
                }
            }
            if (scaled != 0 && scaled != n)
                die("checkpoint: %s weights must all carry FP8 scales or none: %zu of %zu do (scaled: %s, unscaled: %s)", what, scaled, n,
                    example_scaled.c_str(), example_plain.c_str());
            return scaled != 0;
        };
        ck.gdp_fp8 = family(false, {"attention.wo_gate", "attention.w_beta", "attention.w_decay"}, "GDP (wo_gate / w_beta / w_decay)");
        ck.latent_fp8 = family(false, {"routed_expert_down_proj", "routed_expert_up_proj"}, "latent projection");
        ck.mtp_latent_fp8 = family(true, {"routed_expert_down_proj", "routed_expert_up_proj"}, "MTP latent projection");
        for (const TensorInfo& t : im.tensors)
            if (ends_with(t.name, "qscale_weight")) { ck.any_qscale = true; break; }
    }

    // ---- NimbleChonkXModel (.ncxmodel) manifest detection
    {
        const std::string mpath = im.dir + "/manifest.ncxmodel";
        std::vector<char> mbuf;
        if (read_file(mpath, mbuf)) {
            Json mf = Json::parse(mbuf.data(), mbuf.size());
            if (!mf.is_object()) die("checkpoint: %s is not a JSON object", mpath.c_str());
            std::string ef2_name = mf.string_or("experts2", "experts2.ncx");
            std::string ef2_path = im.dir + "/" + ef2_name;
            if (!file_exists(ef2_path))
                die("checkpoint: .ncxmodel manifest %s requires %s, which does not exist", mpath.c_str(), ef2_path.c_str());
            ck.is_ncxmodel = true;
            ck.ncx_expfile2_path = ef2_path;
            std::string id_hex = mf.string_or("ident_full", "");
            if (!id_hex.empty()) {
                ck.ncx_ident_full = (u64)std::strtoull(id_hex.c_str(), nullptr, 16);
            }
        }
    }
    return ck;
}

// ------------------------------------------------------------------------------------------------ lookup
const TensorInfo* Checkpoint::find(const std::string& name) const {
    auto it = impl->by_name.find(std::string_view(name));
    return it == impl->by_name.end() ? nullptr : &impl->tensors[it->second];
}
bool Checkpoint::has(const std::string& name) const { return find(name) != nullptr; }
const TensorInfo& Checkpoint::get(const std::string& name) const {
    const TensorInfo* t = find(name);
    if (!t) die("checkpoint: tensor \"%s\" not found in %s", name.c_str(), impl->dir.c_str());
    return *t;
}
const std::vector<TensorInfo>& Checkpoint::tensors() const { return impl->tensors; }
int Checkpoint::n_shards() const { return (int)impl->paths.size(); }
const std::string& Checkpoint::shard_path(int shard) const {
    if (shard < 0 || shard >= (int)impl->paths.size()) die("checkpoint: shard index %d out of range", shard);
    return impl->paths[(size_t)shard];
}
u64 Checkpoint::shard_size(int shard) const {
    if (shard < 0 || shard >= (int)impl->sizes.size()) die("checkpoint: shard index %d out of range", shard);
    return impl->sizes[(size_t)shard];
}
const std::string& Checkpoint::dir() const { return impl->dir; }

std::string Checkpoint::slot_name(int slot, const char* leaf) const { return strf("layers.%d.%s", slot, leaf); }

std::string Checkpoint::find_block_name(int block, const char* leaf) const {
    if (block < 0 || block >= cfg.n_blocks) die("checkpoint: block index %d out of range (0..%d)", block, cfg.n_blocks - 1);
    const BlockSpec& b = cfg.blocks[(size_t)block];
    std::string a = slot_name(b.mixer_slot, leaf);
    bool ha = has(a);
    if (b.ffn_slot >= 0) {
        std::string f = slot_name(b.ffn_slot, leaf);
        bool hf = has(f);
        if (ha && hf) die("checkpoint: block %d has \"%s\" under both of its slots (%s and %s)", block, leaf, a.c_str(), f.c_str());
        if (hf) return f;
    }
    return ha ? a : std::string();
}

std::string Checkpoint::block_name(int block, const char* leaf) const {
    std::string n = find_block_name(block, leaf);
    if (n.empty()) {
        const BlockSpec& b = cfg.blocks[(size_t)block];
        if (b.ffn_slot >= 0)
            die("checkpoint: block %d has no tensor \"%s\" (looked for layers.%d.%s and layers.%d.%s)", block, leaf, b.mixer_slot, leaf, b.ffn_slot, leaf);
        die("checkpoint: block %d has no tensor \"%s\" (looked for layers.%d.%s)", block, leaf, b.mixer_slot, leaf);
    }
    return n;
}

// ------------------------------------------------------------------------------------------------ reads
void Checkpoint::read_bytes(int shard, u64 offset, u64 n, void* dst) const {
    if (shard < 0 || shard >= (int)impl->handles.size()) die("checkpoint: shard index %d out of range", shard);
    u64 fsize = impl->sizes[(size_t)shard];
    if (offset > fsize || n > fsize - offset)
        die("checkpoint: read of %llu bytes at offset %llu is outside %s (%llu bytes)", (unsigned long long)n, (unsigned long long)offset,
            impl->paths[(size_t)shard].c_str(), (unsigned long long)fsize);
    if (n == 0) return;
    pread_all(impl->handles[(size_t)shard], impl->paths[(size_t)shard].c_str(), impl->aligns[(size_t)shard], offset, n, dst);
}

void Checkpoint::read(const TensorInfo& t, void* dst) const { read_bytes(t.shard, t.offset, t.nbytes, dst); }

std::vector<f32> Checkpoint::read_f32(const std::string& name) const {
    const TensorInfo& t = get(name);
    size_t n = (size_t)t.numel();
    std::vector<f32> out(n);
    if (t.dtype == DType::F32) {
        read(t, out.data());
    } else if (t.dtype == DType::BF16) {
        std::vector<u16> tmp(n);
        read(t, tmp.data());
        for (size_t k = 0; k < n; k++) out[k] = bf16_to_f32(tmp[k]);
    } else {
        die("checkpoint: read_f32(\"%s\"): dtype %s is neither BF16 nor F32", name.c_str(), dtype_name(t.dtype));
    }
    return out;
}

} // namespace nc
