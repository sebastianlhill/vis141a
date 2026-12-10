#pragma once
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

struct TokenFrame {
    int64_t seq    = 0;
    int64_t n_past = 0;
    std::vector<int32_t> ids;
    std::vector<float>   vecs;   // ids.size() * n_embd, token-major
};

struct VizFrame {
    int32_t kind    = 0;   // 1 = wte + wpe, 2 = residual stream
    int32_t layer   = 0;   // -1 = input embedding
    int32_t n_embd  = 0;
    int32_t n_vocab = 0;
    std::vector<TokenFrame> frames;

    int64_t token_count() const {
        int64_t n = 0;
        for (const TokenFrame& fr : frames) n += (int64_t)fr.ids.size();
        return n;
    }
};

inline bool load_tok_embd(const char* path, VizFrame& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "cannot open " << path << '\n';
        return false;
    }

    f.seekg(0, std::ios::end);
    const std::streamoff file_size = f.tellg();
    f.seekg(0, std::ios::beg);
    if (file_size < 32) {
        std::cerr << path << ": file too small for header\n";
        return false;
    }

    uint32_t magic    = 0;
    uint32_t version  = 0;
    int32_t  kind     = 0;
    int32_t  layer    = 0;
    int32_t  n_embd   = 0;
    int32_t  n_vocab  = 0;
    int32_t  dtype    = 0;
    int32_t  reserved = 0;

    f.read(reinterpret_cast<char*>(&magic),    sizeof(magic));
    f.read(reinterpret_cast<char*>(&version),  sizeof(version));
    f.read(reinterpret_cast<char*>(&kind),     sizeof(kind));
    f.read(reinterpret_cast<char*>(&layer),    sizeof(layer));
    f.read(reinterpret_cast<char*>(&n_embd),   sizeof(n_embd));
    f.read(reinterpret_cast<char*>(&n_vocab),  sizeof(n_vocab));
    f.read(reinterpret_cast<char*>(&dtype),    sizeof(dtype));
    f.read(reinterpret_cast<char*>(&reserved), sizeof(reserved));
    if (!f) {
        std::cerr << path << ": short file header\n";
        return false;
    }
    if (magic != 0x5255454Eu) {          // "NEUR" little-endian
        std::cerr << path << ": bad magic 0x" << std::hex << magic << std::dec << '\n';
        return false;
    }
    if (version != 2) {
        std::cerr << path << ": unsupported version " << version << '\n';
        return false;
    }
    if ((kind != 1 && kind != 2) || dtype != 0) {
        std::cerr << path << ": unsupported kind/dtype " << kind << "/" << dtype << '\n';
        return false;
    }
    if (n_embd <= 0 || n_vocab <= 0) {
        std::cerr << path << ": bad n_embd/n_vocab\n";
        return false;
    }
    (void)reserved;

    out.kind    = kind;
    out.layer   = layer;
    out.n_embd  = n_embd;
    out.n_vocab = n_vocab;
    out.frames.clear();

    while (f.peek() != std::ifstream::traits_type::eof()) {
        int64_t seq            = 0;
        int64_t n_past         = 0;
        int32_t n_tokens       = 0;
        int32_t frame_reserved = 0;
        int64_t payload        = 0;

        f.read(reinterpret_cast<char*>(&seq),            sizeof(seq));
        f.read(reinterpret_cast<char*>(&n_past),         sizeof(n_past));
        f.read(reinterpret_cast<char*>(&n_tokens),       sizeof(n_tokens));
        f.read(reinterpret_cast<char*>(&frame_reserved), sizeof(frame_reserved));
        f.read(reinterpret_cast<char*>(&payload),        sizeof(payload));
        if (!f) {
            std::cerr << path << ": truncated frame header, keeping "
                      << out.frames.size() << " complete frame(s)\n";
            break;
        }
        (void)frame_reserved;

        if (n_tokens <= 0 || n_tokens > (1 << 24) || n_embd > (1 << 20)) {
            std::cerr << path << ": bad frame dimensions\n";
            return false;
        }

        const int64_t expected = (int64_t)n_tokens *
            (int64_t)(sizeof(int32_t) + (int64_t)n_embd * sizeof(float));
        if (payload != expected) {
            std::cerr << path << ": frame payload mismatch: " << payload
                      << " != " << expected << '\n';
            return false;
        }

        const std::streamoff pos       = f.tellg();
        const std::streamoff remaining = file_size - pos;
        if (pos < 0 || payload < 0 || payload > remaining) {
            std::cerr << path << ": incomplete trailing frame, keeping "
                      << out.frames.size() << " complete frame(s)\n";
            break;
        }

        TokenFrame fr;
        fr.seq    = seq;
        fr.n_past = n_past;
        fr.ids.resize((size_t)n_tokens);
        fr.vecs.resize((size_t)n_tokens * (size_t)n_embd);

        f.read(reinterpret_cast<char*>(fr.ids.data()),
               (std::streamsize)fr.ids.size() * (std::streamsize)sizeof(int32_t));
        f.read(reinterpret_cast<char*>(fr.vecs.data()),
               (std::streamsize)fr.vecs.size() * (std::streamsize)sizeof(float));
        if (!f) {
            std::cerr << path << ": truncated frame payload, keeping "
                      << out.frames.size() << " complete frame(s)\n";
            break;
        }
        out.frames.push_back(std::move(fr));
    }

    return true;
}

// Live reader: keeps a file offset and appends complete frames as they arrive.
struct NeuronStream {
    std::string path;
    std::ifstream file;
    std::streamoff offset = 0;
    std::streamoff last_size = 0;
    bool header_ready = false;
    int32_t kind = 0, layer = 0, n_embd = 0, n_vocab = 0;

    bool open(const char* p) {
        path = p;
        file.open(path, std::ios::binary);
        return file.is_open();
    }

    bool at_end() const { return last_size > 0 && offset >= last_size; }

    void rewind() {
        file.clear();
        offset = 0;
        header_ready = false;
    }

    // Appends new frames to viz. Returns the number added. `reset` is true when
    // the stream restarted or a new prompt session began, so the caller should
    // rebuild the scene from viz.frames from scratch.
    int poll(VizFrame& viz, bool& reset) {
        reset = false;
        if (!file.is_open()) {
            file.clear();
            file.open(path, std::ios::binary);
            if (!file.is_open()) return 0;
        }

        file.clear();
        file.seekg(0, std::ios::end);
        const std::streamoff size = file.tellg();
        if (size < 0) return 0;
        last_size = size;

        if (size < 32) {
            if (!viz.frames.empty()) {
                viz.frames.clear();
                reset = true;
            }
            offset = 0;
            header_ready = false;
            return 0;
        }

        file.seekg(0);
        uint32_t magic = 0, version = 0;
        int32_t f_kind = 0, f_layer = 0, f_ne = 0, f_nv = 0, f_dtype = 0, f_reserved = 0;
        file.read(reinterpret_cast<char*>(&magic),    sizeof(magic));
        file.read(reinterpret_cast<char*>(&version),  sizeof(version));
        file.read(reinterpret_cast<char*>(&f_kind),   sizeof(f_kind));
        file.read(reinterpret_cast<char*>(&f_layer),  sizeof(f_layer));
        file.read(reinterpret_cast<char*>(&f_ne),     sizeof(f_ne));
        file.read(reinterpret_cast<char*>(&f_nv),     sizeof(f_nv));
        file.read(reinterpret_cast<char*>(&f_dtype),  sizeof(f_dtype));
        file.read(reinterpret_cast<char*>(&f_reserved), sizeof(f_reserved));
        if (!file) return 0;
        if (magic != 0x5255454Eu || version != 2 ||
            (f_kind != 1 && f_kind != 2) || f_dtype != 0 ||
            f_ne <= 0 || f_nv <= 0) {
            return 0;
        }

        if (!header_ready || f_kind != kind || f_layer != layer ||
            f_ne != n_embd || f_nv != n_vocab) {
            viz.frames.clear();
            viz.kind = f_kind;
            viz.layer = f_layer;
            viz.n_embd = f_ne;
            viz.n_vocab = f_nv;
            kind = f_kind;
            layer = f_layer;
            n_embd = f_ne;
            n_vocab = f_nv;
            header_ready = true;
            offset = 32;
            reset = true;
        }

        if (offset < 32 || offset > size) {
            viz.frames.clear();
            offset = 32;
            reset = true;
        }

        file.seekg(offset);
        int added = 0;

        while (offset + 32 <= size) {
            int64_t seq = 0, n_past = 0, payload = 0;
            int32_t n_tokens = 0, frame_reserved = 0;
            file.read(reinterpret_cast<char*>(&seq),            sizeof(seq));
            file.read(reinterpret_cast<char*>(&n_past),         sizeof(n_past));
            file.read(reinterpret_cast<char*>(&n_tokens),       sizeof(n_tokens));
            file.read(reinterpret_cast<char*>(&frame_reserved), sizeof(frame_reserved));
            file.read(reinterpret_cast<char*>(&payload),        sizeof(payload));
            if (!file) { file.clear(); break; }

            const int64_t expected = (int64_t)n_tokens *
                (int64_t)(sizeof(int32_t) + (int64_t)n_embd * sizeof(float));
            if (n_tokens <= 0 || n_tokens > (1 << 24) || payload != expected) {
                file.clear();
                break;
            }
            if (offset + 32 + payload > size) { file.clear(); break; }

            TokenFrame fr;
            fr.seq    = seq;
            fr.n_past = n_past;
            fr.ids.resize((size_t)n_tokens);
            fr.vecs.resize((size_t)n_tokens * (size_t)n_embd);
            file.read(reinterpret_cast<char*>(fr.ids.data()),
                      (std::streamsize)fr.ids.size() * (std::streamsize)sizeof(int32_t));
            file.read(reinterpret_cast<char*>(fr.vecs.data()),
                      (std::streamsize)fr.vecs.size() * (std::streamsize)sizeof(float));
            if (!file) { file.clear(); break; }

            // n_past == 0 starts a new prompt; drop the previous session.
            if (fr.n_past == 0 && !viz.frames.empty()) {
                viz.frames.clear();
                reset = true;
                added = 0;
            }
            viz.frames.push_back(std::move(fr));
            offset += 32 + payload;
            ++added;
        }

        file.clear();
        return added;
    }
};
