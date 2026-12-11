#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include <iostream>
#include <cstring> 
#include <algorithm> 
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <poll.h>
#include <string>
#include <utility>
#include <vector>

#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "cluster.h"
#include "renderer.h"
#include "window_manager.h"

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"

#include "viz_data.h"

static volatile sig_atomic_t g_sigint = 0;
static bool g_verbose = false;

namespace {
class NullBuffer : public std::streambuf {
protected:
    int overflow(int c) override { return c; }
};
NullBuffer g_null_buffer;
}

static void show_input_prompt() {
    const ssize_t n = write(STDOUT_FILENO, "> ", 2);
    (void)n;
}

static void handle_sigint(int) {
    g_sigint = 1;
}

static bool shared_prologue(ClusterContext& cluster);

static int run_display(ClusterContext& cluster);
static int run_compute(ClusterContext& cluster);
static int run_builder(ClusterContext& cluster);

static void error_callback(int error, const char* description) {
    std::cerr << "glfw error " << error << " : " << description << '\n';
}

int main(int argc, char** argv) {
    g_verbose = std::getenv("VIZ_VERBOSE") != nullptr;
    if (!g_verbose) std::cout.rdbuf(&g_null_buffer);

    ClusterContext cluster = ClusterContext::init(argc, argv);

    std::cout << "Hello from process " << cluster.rank
              << " of " << cluster.size
              << " role=" << (cluster.role == Role::Display ? "display" : "compute") 
              << '\n';
    // we do this on every process instead of in run display,
    // so that we can use glfw checks in shared setup
    if (cluster.role == Role::Display) {
      glfwSetErrorCallback(error_callback);
      if (!glfwInit()) {cluster.finalize();return -1; }
    }

    
    int exit_code = 0; 
    if (!shared_prologue(cluster)) {
      exit_code = -1; 
    } else {
      switch (cluster.role) {
        case Role::Display: exit_code = run_display(cluster); break; 
        case Role::Compute: exit_code = run_compute(cluster); break;
      }
    }
    if (cluster.role == Role::Display) glfwTerminate();
    cluster.finalize();

    return exit_code;
}


static bool shared_prologue(ClusterContext& cluster) {
  int tile_w = 0, tile_h = 0; 

  const char* env_w = std::getenv("VIZ_TILE_W");
  const char* env_h = std::getenv("VIZ_TILE_H");
  if (env_w && env_h) {
    tile_w = std::atoi(env_w);
    tile_h = std::atoi(env_h);
  } else if (cluster.role == Role::Display) {
    GLFWmonitor* monitor = glfwGetPrimaryMonitor();
    if (monitor && cluster.grid_cols == 1 && cluster.grid_rows == 1) {
      int wx = 0, wy = 0, ww = 0, wh = 0;
      glfwGetMonitorWorkarea(monitor, &wx, &wy, &ww, &wh);
      if (ww > 0 && wh > 0) {
        tile_w = ww;
        tile_h = wh;
      }
    }
    if (tile_w <= 0 || tile_h <= 0) {
      const GLFWvidmode* mode = glfwGetVideoMode(monitor);
      if (mode) {
        tile_w = mode->width;
        tile_h = mode->height;
      }
    }
  }
  cluster.share_tile_dimensions(tile_w, tile_h);
  return cluster.all_true(cluster.tile_width > 0 && cluster.tile_height > 0);
}


static void build_knn_edges(const std::vector<float>& X, int n, int d, int k,
                            std::vector<uint32_t>& edges) {
    edges.clear();
    if (n < 2 || d <= 0 || (int)X.size() != n * d) return;

    // mean-center and L2-normalize so dot products are cosine similarity
    std::vector<float> Z = X;
    std::vector<double> mean((size_t)d, 0.0);
    for (int i = 0; i < n; ++i)
        for (int q = 0; q < d; ++q) mean[(size_t)q] += Z[(size_t)i*d + q];
    for (int q = 0; q < d; ++q) mean[(size_t)q] /= (double)n;

    for (int i = 0; i < n; ++i) {
        double norm = 0.0;
        for (int q = 0; q < d; ++q) {
            const float value = Z[(size_t)i*d + q] - (float)mean[(size_t)q];
            Z[(size_t)i*d + q] = value;
            norm += (double)value * (double)value;
        }
        const float inv = (norm > 1e-12) ? (float)(1.0 / std::sqrt(norm)) : 0.0f;
        for (int q = 0; q < d; ++q) Z[(size_t)i*d + q] *= inv;
    }

    const int kk = std::min(k, n - 1);
    std::vector<std::vector<int>> knn((size_t)n);
    std::vector<std::pair<float, int>> sims;
    sims.reserve((size_t)n - 1);

    for (int i = 0; i < n; ++i) {
        sims.clear();
        const float* zi = &Z[(size_t)i*d];
        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            const float* zj = &Z[(size_t)j*d];
            double dot = 0.0;
            for (int q = 0; q < d; ++q) dot += (double)zi[q] * (double)zj[q];
            sims.push_back({ (float)dot, j });
        }
        std::sort(sims.begin(), sims.end(),
                  [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                      if (a.first != b.first) return a.first > b.first;
                      return a.second < b.second;
                  });
        knn[(size_t)i].reserve((size_t)kk);
        for (int t = 0; t < kk; ++t) knn[(size_t)i].push_back(sims[(size_t)t].second);
    }

    std::vector<uint8_t> adj((size_t)n * (size_t)n, 0);
    auto add_edge = [&](int a, int b) {
        if (a == b) return;
        if (a > b) std::swap(a, b);
        if (adj[(size_t)a * n + b]) return;
        adj[(size_t)a * n + b] = 1;
        edges.push_back((uint32_t)a);
        edges.push_back((uint32_t)b);
    };

    // sequence backbone first, then mutual kNN
    for (int i = 0; i + 1 < n; ++i) add_edge(i, i + 1);
    for (int i = 0; i < n; ++i) {
        for (int j : knn[(size_t)i]) {
            if (std::find(knn[(size_t)j].begin(), knn[(size_t)j].end(), i) != knn[(size_t)j].end()) {
                add_edge(i, j);
            }
        }
    }
}

struct Pca3Result {
    std::vector<float> scores;          // n_tokens * 3
    std::vector<float> mean;            // d
    std::vector<float> basis;           // 3 * d
    float eigenvalues[3] = { 0.0f, 0.0f, 0.0f };
    float explained[3]   = { 0.0f, 0.0f, 0.0f };
};

// Top-3 PCA via the N x N Gram matrix: C = X^T X has the same non-zero
// eigenvalues as G = X X^T, and its unit eigenvectors are X^T v / sqrt(lambda).
static bool pca3_projection(const std::vector<float>& X, int n, int d, Pca3Result& out) {
    if (n < 3 || d <= 0 || (int)X.size() != n * d) return false;

    std::vector<float> c = X;
    std::vector<double> mean((size_t)d, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < d; ++k) mean[(size_t)k] += c[(size_t)i*d + k];
    }
    for (int k = 0; k < d; ++k) mean[(size_t)k] /= (double)n;
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < d; ++k) c[(size_t)i*d + k] -= (float)mean[(size_t)k];
    }

    std::vector<double> G((size_t)n * (size_t)n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            const float* a = &c[(size_t)i*d];
            const float* b = &c[(size_t)j*d];
            double s = 0.0;
            for (int k = 0; k < d; ++k) s += (double)a[k] * (double)b[k];
            G[(size_t)i*n + j] = s;
            G[(size_t)j*n + i] = s;
        }
    }

    double trace = 0.0;
    for (int i = 0; i < n; ++i) trace += G[(size_t)i*n + i];

    out.scores.assign((size_t)n * 3, 0.0f);
    out.mean.resize((size_t)d);
    out.basis.assign((size_t)3 * (size_t)d, 0.0f);
    for (int k = 0; k < d; ++k) out.mean[(size_t)k] = (float)mean[(size_t)k];

    for (int comp = 0; comp < 3; ++comp) {
        std::vector<double> v((size_t)n);
        for (int i = 0; i < n; ++i) {
            v[(size_t)i] = std::sin((double)(i + 1) * (comp + 1) * 0.73)
                         + std::cos((double)(i + 1) * (comp + 1) * 1.37);
        }
        double vn = 0.0;
        for (double x : v) vn += x * x;
        vn = std::sqrt(vn);
        if (vn < 1e-12) continue;
        for (double& x : v) x /= vn;

        for (int it = 0; it < 120; ++it) {
            std::vector<double> w((size_t)n, 0.0);
            for (int i = 0; i < n; ++i) {
                const double* row = &G[(size_t)i*n];
                double s = 0.0;
                for (int j = 0; j < n; ++j) s += row[j] * v[(size_t)j];
                w[(size_t)i] = s;
            }
            double wn = 0.0;
            for (double x : w) wn += x * x;
            wn = std::sqrt(wn);
            if (wn < 1e-14) { std::fill(v.begin(), v.end(), 0.0); break; }

            double dot = 0.0;
            for (int i = 0; i < n; ++i) {
                w[(size_t)i] /= wn;
                dot += w[(size_t)i] * v[(size_t)i];
            }
            v.swap(w);
            if (dot > 1.0 - 1e-12) break;
        }

        double lambda = 0.0;
        for (int i = 0; i < n; ++i) {
            const double* row = &G[(size_t)i*n];
            double s = 0.0;
            for (int j = 0; j < n; ++j) s += row[j] * v[(size_t)j];
            lambda += v[(size_t)i] * s;
        }
        if (lambda < 1e-12) lambda = 0.0;

        out.eigenvalues[comp] = (float)lambda;
        out.explained[comp]   = (trace > 1e-12) ? (float)(lambda / trace) : 0.0f;

        const double scale = std::sqrt(lambda);
        const double inv   = (lambda > 1e-12) ? (1.0 / scale) : 0.0;
        for (int dd = 0; dd < d; ++dd) {
            double s = 0.0;
            for (int i = 0; i < n; ++i) s += v[(size_t)i] * (double)c[(size_t)i*d + dd];
            out.basis[(size_t)comp*d + dd] = (float)(s * inv);
        }
        for (int i = 0; i < n; ++i) {
            out.scores[(size_t)i*3 + comp] = (float)(v[(size_t)i] * scale);
        }

        if (lambda > 0.0) {
            for (int i = 0; i < n; ++i) {
                const double vi = v[(size_t)i];
                double* row = &G[(size_t)i*n];
                for (int j = 0; j < n; ++j) row[j] -= lambda * vi * v[(size_t)j];
            }
        }
    }

    return true;
}

static void put_bytes(std::vector<uint8_t>& out, const void* data, size_t n) {
    if (n == 0) return;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    out.insert(out.end(), p, p + n);
}
static void put_i32(std::vector<uint8_t>& out, int32_t v) { put_bytes(out, &v, sizeof(v)); }
static void put_i64(std::vector<uint8_t>& out, int64_t v) { put_bytes(out, &v, sizeof(v)); }

struct PacketReader {
    const uint8_t* p;
    const uint8_t* end;
    bool ok = true;

    template <typename T>
    T get() {
        T v{};
        if (!ok || p + sizeof(T) > end) { ok = false; return v; }
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }

    bool read(void* dst, size_t n) {
        if (n == 0) return ok;
        if (!ok || p + n > end) { ok = false; return false; }
        std::memcpy(dst, p, n);
        p += n;
        return true;
    }
};

// Raw frames forwarded from the display root to the compute builder.
// Packet: reset, kind, layer, n_embd, n_vocab, count, then frames.
static std::vector<uint8_t> make_frame_packet(const VizFrame& viz,
                                              size_t from,
                                              bool reset) {
    std::vector<uint8_t> out;
    if (viz.n_embd <= 0) return out;
    if (from > viz.frames.size()) from = 0;

    const int32_t count = (int32_t)(viz.frames.size() - from);
    put_i32(out, reset ? 1 : 0);
    put_i32(out, viz.kind);
    put_i32(out, viz.layer);
    put_i32(out, viz.n_embd);
    put_i32(out, viz.n_vocab);
    put_i32(out, count);

    for (size_t i = from; i < viz.frames.size(); ++i) {
        const TokenFrame& fr = viz.frames[i];
        put_i64(out, fr.seq);
        put_i64(out, fr.n_past);
        put_i32(out, (int32_t)fr.ids.size());
        put_i32(out, 0);
        put_bytes(out, fr.ids.data(), fr.ids.size() * sizeof(int32_t));
        put_bytes(out, fr.vecs.data(), fr.vecs.size() * sizeof(float));
    }
    return out;
}

static int apply_frame_packet(const std::vector<uint8_t>& data,
                              VizFrame& viz, bool& reset) {
    reset = false;
    if (data.empty()) return 0;

    PacketReader r{ data.data(), data.data() + data.size() };
    const int32_t do_reset = r.get<int32_t>();
    const int32_t kind     = r.get<int32_t>();
    const int32_t layer    = r.get<int32_t>();
    const int32_t n_embd   = r.get<int32_t>();
    const int32_t n_vocab  = r.get<int32_t>();
    const int32_t count    = r.get<int32_t>();
    if (!r.ok || n_embd <= 0 || count < 0 || count > (1 << 20)) return 0;

    if (do_reset) {
        viz.frames.clear();
        reset = true;
    }
    viz.kind = kind;
    viz.layer = layer;
    viz.n_embd = n_embd;
    viz.n_vocab = n_vocab;

    int added = 0;
    for (int i = 0; i < count; ++i) {
        TokenFrame fr;
        fr.seq    = r.get<int64_t>();
        fr.n_past = r.get<int64_t>();
        const int32_t n_tokens = r.get<int32_t>();
        (void)r.get<int32_t>();
        if (!r.ok || n_tokens <= 0 || n_tokens > (1 << 24)) break;

        fr.ids.resize((size_t)n_tokens);
        fr.vecs.resize((size_t)n_tokens * (size_t)n_embd);
        if (!r.read(fr.ids.data(), fr.ids.size() * sizeof(int32_t))) break;
        if (!r.read(fr.vecs.data(), fr.vecs.size() * sizeof(float))) break;

        if (fr.n_past == 0 && !viz.frames.empty()) {
            viz.frames.clear();
            reset = true;
            added = 0;
        }
        viz.frames.push_back(std::move(fr));
        ++added;
    }
    return added;
}

// Scene output (positions + edges) built once on the display root and shared
// with every display.
struct SceneData {
    bool reset   = false;   // new prompt: clear feedback history, restart reveal
    bool changed = false;   // positions/edges were rebuilt this frame
    std::vector<float>   rgba;     // n_tokens * 4
    std::vector<uint32_t> edges;   // pairs of token indices
};

static std::vector<uint8_t> make_scene_packet(const SceneData& s) {
    std::vector<uint8_t> out;
    put_i32(out, s.reset ? 1 : 0);
    put_i32(out, s.changed ? 1 : 0);
    put_i32(out, (int32_t)(s.rgba.size() / 4));
    put_i32(out, (int32_t)s.edges.size());
    put_bytes(out, s.rgba.data(), s.rgba.size() * sizeof(float));
    put_bytes(out, s.edges.data(), s.edges.size() * sizeof(uint32_t));
    return out;
}

static bool parse_scene_packet(const std::vector<uint8_t>& data, SceneData& s) {
    PacketReader r{ data.data(), data.data() + data.size() };
    const int32_t reset    = r.get<int32_t>();
    const int32_t changed  = r.get<int32_t>();
    const int32_t n_tokens = r.get<int32_t>();
    const int32_t n_edges  = r.get<int32_t>();
    if (!r.ok || n_tokens < 0 || n_edges < 0) return false;

    s.reset   = reset != 0;
    s.changed = changed != 0;
    s.rgba.resize((size_t)n_tokens * 4);
    s.edges.resize((size_t)n_edges);
    if (!r.read(s.rgba.data(), s.rgba.size() * sizeof(float))) return false;
    if (!r.read(s.edges.data(), s.edges.size() * sizeof(uint32_t))) return false;
    return true;
}

static std::vector<uint8_t> make_prompt_log_packet(const std::vector<std::string>& log) {
    std::vector<uint8_t> out;
    put_i32(out, (int32_t)log.size());
    for (const std::string& msg : log) {
        put_i32(out, (int32_t)msg.size());
        put_bytes(out, msg.data(), msg.size());
    }
    return out;
}

static bool apply_prompt_log_packet(const std::vector<uint8_t>& data,
                                    std::vector<std::string>& log) {
    PacketReader r{ data.data(), data.data() + data.size() };
    const int32_t n = r.get<int32_t>();
    if (!r.ok || n < 0 || n > 10000) return false;

    std::vector<std::string> next;
    next.reserve((size_t)n);
    for (int32_t i = 0; i < n; ++i) {
        const int32_t len = r.get<int32_t>();
        if (!r.ok || len < 0 || len > (1 << 20)) return false;
        std::string msg;
        msg.resize((size_t)len);
        if (len > 0 && !r.read(msg.data(), (size_t)len)) return false;
        next.push_back(std::move(msg));
    }
    log = std::move(next);
    return true;
}

// Size-prefixed broadcast of a byte packet over MPI_COMM_WORLD. `is_root`
// supplies the payload; everyone else receives it.
static std::vector<uint8_t> bcast_packet(ClusterContext& cluster,
                                         const std::vector<uint8_t>& root_packet,
                                         int root_rank,
                                         bool is_root) {
    int32_t size = (int32_t)root_packet.size();
    cluster.broadcast_world_bytes(&size, sizeof(size), root_rank);
    if (size < 0 || size > (1 << 26)) return {};

    std::vector<uint8_t> packet((size_t)size);
    if (size > 0) {
        if (is_root) std::memcpy(packet.data(), root_packet.data(), (size_t)size);
        cluster.broadcast_world_bytes(packet.data(), size, root_rank);
    }
    return packet;
}

// Broadcasts the scene from the builder to all world ranks (displays consume
// it, idle compute ranks discard it). The builder's own copy is returned
// unchanged; other ranks parse the broadcast.
static SceneData distribute_scene(ClusterContext& cluster,
                                  const SceneData& root_scene,
                                  bool is_builder) {
    std::vector<uint8_t> root_packet;
    if (is_builder) root_packet = make_scene_packet(root_scene);

    std::vector<uint8_t> packet = bcast_packet(cluster, root_packet,
                                               cluster.builder_rank, is_builder);
    if (is_builder) return root_scene;

    SceneData s;
    parse_scene_packet(packet, s);
    return s;
}

// Broadcasts raw frames from the display root to all world ranks; only the
// builder consumes them (everyone else discards). Called every frame while a
// remote builder exists so all ranks stay in collective lockstep.
static std::vector<uint8_t> broadcast_frames(ClusterContext& cluster,
                                             const std::vector<uint8_t>& root_packet) {
    return bcast_packet(cluster, root_packet,
                        cluster.display_root_rank, cluster.is_display_root());
}

static VizFrame make_fake_viz(int n_tokens) {
    if (n_tokens < 3) n_tokens = 3;

    VizFrame viz;
    viz.kind = 2;
    viz.layer = 8;
    viz.n_embd = 768;
    viz.n_vocab = 50257;

    TokenFrame fr;
    fr.seq = 0;
    fr.n_past = 0;
    fr.ids.resize((size_t)n_tokens);
    fr.vecs.resize((size_t)n_tokens * 768);

    for (int i = 0; i < n_tokens; ++i) {
        fr.ids[(size_t)i] = i % viz.n_vocab;

        const float u = (float)i / (float)(n_tokens - 1) * 6.2831853f;
        float* v = &fr.vecs[(size_t)i * 768];

        // Large Lissajous curve so the shape spans the whole wall.
        v[0] = std::sin(3.0f * u + 0.3f);
        v[1] = std::sin(2.0f * u + 1.1f);
        v[2] = std::sin(5.0f * u + 2.0f);

        // Tiny deterministic noise in the other 765 dims, so PCA/kNN still
        // behave like real 768-d residuals instead of exact 3-d points.
        for (int d = 3; d < 768; ++d) {
            v[d] = 0.01f * std::sin((float)(i + 1) * 0.37f + (float)d * 1.13f);
        }
    }

    viz.frames.push_back(std::move(fr));
    return viz;
}

struct SceneBasis {
    std::vector<float> mean;
    std::vector<float> basis;   // 3 * n_dim
    float minv[3] = { 0.0f, 0.0f, 0.0f };
    float maxv[3] = { 0.0f, 0.0f, 0.0f };
    bool valid = false;
    bool pca_pending = false;
};

static int max_tokens() {
    if (const char* s = std::getenv("VIZ_MAX_TOKENS")) {
        const int v = std::atoi(s);
        if (v > 0) return v;
    }
    return 600;
}

static void build_scene(const VizFrame& viz,
                        std::vector<float>& rgba,
                        std::vector<uint32_t>& edges,
                        SceneBasis& basis,
                        bool recompute_pca,
                        bool verbose,
                        int max_tokens) {
    rgba.clear();
    edges.clear();

    int n_tokens = (int)viz.token_count();
    const int n_dim = viz.n_embd;
    if (n_tokens <= 0 || n_dim <= 0) {
        if (recompute_pca) basis.pca_pending = true;
        return;
    }

    std::vector<float> X((size_t)n_tokens * (size_t)n_dim);
    std::vector<float> times((size_t)n_tokens);
    int64_t max_pos = 0;
    size_t row = 0;

    for (const TokenFrame& fr : viz.frames) {
        for (size_t t = 0; t < fr.ids.size(); ++t, ++row) {
            const float* v = fr.vecs.data() + t * (size_t)n_dim;
            std::memcpy(&X[row * (size_t)n_dim], v, (size_t)n_dim * sizeof(float));
            times[row] = (float)(fr.n_past + (int64_t)t);
            max_pos = std::max(max_pos, fr.n_past + (int64_t)t);
        }
    }

    // Sliding window: drop the oldest tokens so the O(n^2) kNN/PCA work and
    // the scene broadcast stay bounded.
    if (n_tokens > max_tokens) {
        const int drop = n_tokens - max_tokens;
        X.erase(X.begin(), X.begin() + (size_t)drop * (size_t)n_dim);
        times.erase(times.begin(), times.begin() + (size_t)drop);
        n_tokens = max_tokens;
    }

    build_knn_edges(X, n_tokens, n_dim, 4, edges);

    if (recompute_pca) basis.pca_pending = true;

    // Wait for a populated window before fitting a new basis, otherwise a
    // reset that lands mid-stream locks in a basis from only a few tokens.
    const int min_pca_tokens = std::min(64, std::max(3, max_tokens));
    if ((basis.pca_pending || !basis.valid) && n_tokens >= min_pca_tokens) {
        Pca3Result pca;
        const bool have_pca = pca3_projection(X, n_tokens, n_dim, pca);

        if (have_pca) {
            basis = SceneBasis{};
            basis.mean  = pca.mean;
            basis.basis = pca.basis;
            basis.valid = true;
        }

        if (verbose) {
            std::cout << "Edges: " << (edges.size() / 2)
                      << " (sequence backbone + mutual kNN k=4)\n";
            if (have_pca) {
                std::cout << "PCA3:";
                for (int k = 0; k < 3; ++k) {
                    std::cout << " e" << k << "=" << pca.eigenvalues[k]
                              << " (" << (100.0f * pca.explained[k]) << "%)";
                }
                std::cout << '\n';
            } else {
                std::cout << "PCA3: not enough tokens, using first 3 dims\n";
            }
        }
    }

    // Keep the axes from the last PCA solve, but follow the current window's
    // mean and extent so new tokens do not drift into one side of the box.
    if (basis.valid) {
        std::fill(basis.mean.begin(), basis.mean.end(), 0.0f);
        for (int i = 0; i < n_tokens; ++i) {
            const float* v = &X[(size_t)i * (size_t)n_dim];
            for (int k = 0; k < n_dim; ++k) basis.mean[(size_t)k] += v[k];
        }
        for (int k = 0; k < n_dim; ++k) basis.mean[(size_t)k] /= (float)n_tokens;
    }

    auto value_at = [&](int i, int d) -> float {
        if (!basis.valid) return X[(size_t)i*n_dim + d];
        const float* v = &X[(size_t)i*n_dim];
        double s = 0.0;
        for (int k = 0; k < n_dim; ++k) {
            s += ((double)v[k] - (double)basis.mean[(size_t)k]) *
                 (double)basis.basis[(size_t)d*n_dim + k];
        }
        return (float)s;
    };

    std::vector<float> scores((size_t)n_tokens * 3);
    for (int i = 0; i < n_tokens; ++i) {
        for (int d = 0; d < 3; ++d) {
            scores[(size_t)i*3 + d] = value_at(i, d);
        }
    }

    std::vector<float> col((size_t)n_tokens);
    for (int d = 0; d < 3; ++d) {
        for (int i = 0; i < n_tokens; ++i) col[(size_t)i] = scores[(size_t)i*3 + d];
        const size_t lo = (size_t)std::floor(0.01f * (float)(n_tokens - 1));
        const size_t hi = (size_t)std::ceil (0.99f * (float)(n_tokens - 1));
        std::nth_element(col.begin(), col.begin() + lo, col.end());
        basis.minv[d] = col[lo];
        std::nth_element(col.begin(), col.begin() + hi, col.end());
        basis.maxv[d] = col[hi];
    }

    const float rt = (max_pos > 0) ? (float)max_pos : 1.0f;

    rgba.reserve((size_t)n_tokens * 4);
    for (int i = 0; i < n_tokens; ++i) {
        for (int d = 0; d < 3; ++d) {
            const float value = scores[(size_t)i*3 + d];
            const float range = (basis.maxv[d] > basis.minv[d])
                ? (basis.maxv[d] - basis.minv[d]) : 1.0f;
            const float normalized = ((value - basis.minv[d]) / range) * 2.0f - 1.0f;
            rgba.push_back(std::max(-1.0f, std::min(1.0f, normalized)));
        }
        rgba.push_back(times[(size_t)i] / rt);
    }
}

static int run_display(ClusterContext& cluster) {
        signal(SIGPIPE, SIG_IGN);
        signal(SIGINT, handle_sigint);

        const char* local_wall_env = std::getenv("VIZ_LOCAL_WALL");
        const bool local_wall_mode = local_wall_env && std::atoi(local_wall_env) != 0;

        std::string window_title = "video wall";

        WindowManager wm(cluster.tile_width, cluster.tile_height,
                         window_title.c_str(), /*fullscreen*/ false);
        GLFWwindow* window = wm.getWindow();
        if (!window) {
            return -1;
        }

        if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
            std::cerr << "Failed to initialise GLAD\n";
            return -1;
        }
        glEnable(GL_MULTISAMPLE);

        const char* tile_env_w = std::getenv("VIZ_TILE_W");
        const char* tile_env_h = std::getenv("VIZ_TILE_H");
        if (!(tile_env_w && tile_env_h) &&
            cluster.grid_cols == 1 && cluster.grid_rows == 1) {
            if (std::getenv("VIZ_NO_FULLSCREEN")) {
                glfwMaximizeWindow(window);
                for (int i = 0; i < 100 && !glfwGetWindowAttrib(window, GLFW_MAXIMIZED); ++i) {
                    glfwWaitEventsTimeout(0.005);
                }
            } else {
                GLFWmonitor* monitor = glfwGetPrimaryMonitor();
                const GLFWvidmode* mode = monitor ? glfwGetVideoMode(monitor) : nullptr;
                if (mode) {
                    int before_fw = 0, before_fh = 0;
                    glfwGetFramebufferSize(window, &before_fw, &before_fh);
                    glfwSetWindowMonitor(window, monitor, 0, 0,
                                         mode->width, mode->height, mode->refreshRate);
                    for (int i = 0; i < 100; ++i) {
                        glfwWaitEventsTimeout(0.005);
                        int fw = 0, fh = 0;
                        glfwGetFramebufferSize(window, &fw, &fh);
                        if (fw != before_fw || fh != before_fh) break;
                    }
                }
            }
            int fw = 0, fh = 0;
            glfwGetFramebufferSize(window, &fw, &fh);
            if (fw > 0 && fh > 0) {
                cluster.tile_width = fw;
                cluster.tile_height = fh;
                cluster.global_width = fw;
                cluster.global_height = fh;
            }
        }

        // UI font scale must be set BEFORE the default font is built
        // (ImGui_ImplOpenGL3_Init builds it), or the bitmap-vs-vector heuristic
        // changes between init and the first frame and trips an assertion.
        float ui_font_scale = 2.0f;
        float ui_test_scale = 2.0f;
        if (const char* s = std::getenv("VIZ_UI_SCALE")) {
            const float v = std::atof(s);
            if (v > 0.0f) ui_test_scale = v;
        }

        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
        io.IniFilename = nullptr;
        ImGui::StyleColorsDark();
        ImGui::GetStyle().ScaleAllSizes(ui_test_scale);
        ImGui::GetStyle().FontScaleMain = ui_font_scale * ui_test_scale;
        if (!ImGui_ImplGlfw_InitForOpenGL(window, true) ||
            !ImGui_ImplOpenGL3_Init("#version 330")) {
            std::cerr << "Failed to initialise Dear ImGui\n";
            return -1;
        }

        int fbWidth = 0, fbHeight = 0;
        glfwGetFramebufferSize(window, &fbWidth, &fbHeight);
        glViewport(0, 0, fbWidth, fbHeight);

        if (local_wall_mode) {
            wm.setPosition(cluster.tile_offset_x(), cluster.tile_offset_y());
        }

        // tile display does processes for 
        TileInfo tile;
        tile.tile_width   = cluster.tile_width;
        tile.tile_height  = cluster.tile_height;
        tile.global_width  = cluster.global_width;
        tile.global_height = cluster.global_height;
        tile.offset_x      = cluster.tile_offset_x();
        tile.offset_y      = cluster.tile_offset_y();
        tile.tile_col      = cluster.tile_col();
        tile.tile_row      = cluster.tile_row();
        tile.grid_cols     = cluster.grid_cols;
        tile.grid_rows     = cluster.grid_rows;
        // tile for sending to gpu 

        std::cout << "Display rank " << cluster.rank
              << " (display_rank " << cluster.display_rank << ")"
              << " tile (" << tile.tile_col << "," << tile.tile_row << ")"
              << " offset=(" << tile.offset_x << "," << tile.offset_y << ")"
              << " tile=" << tile.tile_width << "x" << tile.tile_height
              << " global=" << tile.global_width << "x" << tile.global_height << '\n';
       

        const bool display_root = (cluster.display_rank == 0);
        const bool replay = (std::getenv("VIZ_REPLAY") != nullptr);
        const bool fake_tokens = (std::getenv("VIZ_FAKE_TOKENS") != nullptr);
        const char* bounds_env = std::getenv("VIZ_SHOW_BOUNDS");
        const bool show_bounds = !bounds_env || std::atoi(bounds_env) != 0;

        VizParams viz_params;
        viz_params.show_bounds = show_bounds ? 1 : 0;
        viz_params.reveal_seconds = 2.5f;

        NeuronStream stream;
        if (display_root && !fake_tokens) {
            stream.open("resid_l8.bin");
            if (!replay) stream.ignore_existing();
        }

        VizFrame viz;

        if (fake_tokens) {
            if (display_root) {
                int n = 200;
                if (const char* s = std::getenv("VIZ_FAKE_COUNT")) n = std::atoi(s);
                viz = make_fake_viz(n);
                std::cout << "Fake token test: " << viz.token_count()
                          << " tokens in a Lissajous shape\n";
            } else {
                std::cout << "Display node " << cluster.display_rank
                          << " waiting for fake stream from display rank 0\n";
            }
        } else if (display_root) {
            bool reset_ignored = false;
            stream.poll(viz, reset_ignored);

            if (stream.header_ready) {
                std::cout << "Streaming " << (viz.kind == 1 ? "tok_embd" : "residual")
                          << " layer=" << viz.layer
                          << " n_embd=" << viz.n_embd
                          << " n_vocab=" << viz.n_vocab
                          << " frames=" << viz.frames.size()
                          << " tokens=" << viz.token_count() << '\n';
            } else {
                std::cout << "Waiting for resid_l8.bin ...\n";
            }
        } else {
            std::cout << "Display node " << cluster.display_rank
                      << " waiting for stream from display rank 0\n";
        }

        std::vector<float> rgba;
        std::vector<uint32_t> edges;
        SceneBasis basis;

        Renderer renderer;
        if (!renderer.initQuad()) {
            return -1;
        }
        if (!renderer.initTokenPass(
                           "shaders/tokens.vert",
                           "shaders/tokens.frag")) {
            renderer.shutdown();
            return -1;
        }
        if (!renderer.initPathPass(
                           "shaders/path.vert",
                           "shaders/path.frag")) {
            renderer.shutdown();
            return -1;
        }
        if (!renderer.initPostProcess(
                           "shaders/fullscreen.vert",
                           "shaders/post.frag",
                           "shaders/feedback.frag",
                           tile.tile_width, tile.tile_height, 24,
                           fbWidth, fbHeight)) {
            renderer.shutdown();
            return -1;
        }
        if (!renderer.initBoundsPass(
                           "shaders/bounds.vert",
                           "shaders/bounds.frag")) {
            renderer.shutdown();
            return -1;
        }
        renderer.uploadTokens(rgba);
        renderer.uploadEdges(edges);
        renderer.setParams(viz_params);

        int prompt_write_fd = -1;
        pid_t gpt2_pid = -1;
        if (!fake_tokens && display_root && std::getenv("VIZ_NO_GPT2") == nullptr) {
            const bool backend_log = g_verbose || std::getenv("VIZ_BACKEND_LOG") != nullptr;
            int prompt_pipe[2] = { -1, -1 };
            if (pipe(prompt_pipe) != 0) {
                std::cerr << "Failed to create prompt pipe\n";
            } else {
                gpt2_pid = fork();
                if (gpt2_pid == 0) {
                    close(prompt_pipe[1]);
                    if (dup2(prompt_pipe[0], STDIN_FILENO) < 0) _exit(127);
                    close(prompt_pipe[0]);

                    if (!backend_log) {
                        const int devnull = open("/dev/null", O_WRONLY);
                        if (devnull >= 0) {
                            dup2(devnull, STDOUT_FILENO);
                            dup2(devnull, STDERR_FILENO);
                            close(devnull);
                        }
                    }

                    if (chdir("neurons/ggml") != 0) {
                        std::cerr << "gpt2 child: cannot chdir to neurons/ggml\n";
                        _exit(127);
                    }
                    execl("./build/bin/gpt-2-backend", "gpt-2-backend",
                          "-m", "build/models/gpt-2-117M/ggml-model.bin",
                          "-i", "-n", "100", "-b", "32",
                          (char*)nullptr);
                    std::cerr << "gpt2 child: execl failed\n";
                    _exit(127);
                } else if (gpt2_pid > 0) {
                    close(prompt_pipe[0]);
                    prompt_write_fd = prompt_pipe[1];
                    std::cout << "Spawned gpt-2-backend pid " << gpt2_pid
                              << "; type prompts in the ImGui box"
                              << (backend_log ? "" : " (set VIZ_BACKEND_LOG=1 to show its output)")
                              << '\n';
                } else {
                    close(prompt_pipe[0]);
                    close(prompt_pipe[1]);
                    std::cerr << "Failed to fork gpt-2-backend\n";
                }
            }
        }

        std::vector<std::string> prompt_log;

        auto submit_prompt = [&](const std::string& text) -> bool {
            if (prompt_write_fd < 0 || text.empty()) return false;

            std::string line = text;
            line.push_back('\n');
            size_t off = 0;
            while (off < line.size()) {
                ssize_t n = write(prompt_write_fd, line.data() + off, line.size() - off);
                if (n <= 0) {
                    close(prompt_write_fd);
                    prompt_write_fd = -1;
                    return false;
                }
                off += (size_t)n;
            }

            prompt_log.push_back(text);
            if (prompt_log.size() > 100) prompt_log.erase(prompt_log.begin());
            return true;
        };

        // Terminal prompt input reads stdin as a plain byte stream (no TTY or
        // raw-mode tricks) so it works over SSH + MPI stdin forwarding, where
        // rank 0's stdin is a pipe rather than a TTY.
        std::string line_buf;
        if (display_root && prompt_write_fd >= 0) {
            if (g_verbose) {
                std::cerr << "Terminal prompt input enabled: type a line, Enter to submit.\n";
            }
            show_input_prompt();
        }

        //auto now = std::chrono::steady_clock::now().time_since_epoch();
        //float t = std::chrono::duration<float>(now).count();
        const float start_time = (float)glfwGetTime();

        bool   stream_dirty = true;   // first frame always broadcasts the scene
        bool   pending_reset = false;
        size_t frame_cursor = 0;      // frames already forwarded to the builder
        float  last_rebuild = -1.0f;
        float  reveal_start = 0.0f;
        float  last_replay = -1.0f;

        while (true) {
            if (g_sigint) {
                glfwSetWindowShouldClose(window, GLFW_TRUE);
                g_sigint = 0;
            }
            // Any display closing its window stops the whole wall: every rank
            // reports its local "still running" state and the world-wide MIN is
            // the shared answer (compute ranks always report true).
            if (!cluster.all_true(!wm.shouldClose())) break; 

            wm.pollEvents();

            int curFbW = 0, curFbH = 0;
            glfwGetFramebufferSize(window, &curFbW, &curFbH);
            if (curFbW > 0 && curFbH > 0 &&
                (curFbW != fbWidth || curFbH != fbHeight)) {
                fbWidth = curFbW;
                fbHeight = curFbH;
                renderer.setWindowSize(curFbW, curFbH);
            }

            glClear(GL_COLOR_BUFFER_BIT);

            const float t = (float)glfwGetTime() - start_time;

            {
                std::vector<uint8_t> prompt_packet;
                if (display_root) prompt_packet = make_prompt_log_packet(prompt_log);
                int32_t prompt_size = (int32_t)prompt_packet.size();
                cluster.broadcast_bytes(&prompt_size, sizeof(prompt_size), 0);
                if (prompt_size > 0 && prompt_size <= (1 << 26)) {
                    std::vector<uint8_t> recv((size_t)prompt_size);
                    if (display_root) {
                        std::memcpy(recv.data(), prompt_packet.data(), (size_t)prompt_size);
                    }
                    cluster.broadcast_bytes(recv.data(), prompt_size, 0);
                    if (!display_root) apply_prompt_log_packet(recv, prompt_log);
                } else if (!display_root) {
                    prompt_log.clear();
                }
            }

            ImGui_ImplOpenGL3_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            const ImVec2 ds = ImGui::GetIO().DisplaySize;
            const float wall_w = (tile.grid_cols == 1) ? ds.x : (float)tile.global_width;
            const float wall_h = (tile.grid_rows == 1) ? ds.y : (float)tile.global_height;
            ImGui::NewFrame();
            ImGui::GetStyle().FontScaleMain = ui_font_scale * ui_test_scale;

            if (tile.tile_width > 0) {
                const ImVec4 panel_bg(252.0f / 255.0f, 252.0f / 255.0f, 252.0f / 255.0f, 1.0f);
                ImGui::PushStyleColor(ImGuiCol_WindowBg, panel_bg);
                ImGui::PushStyleColor(ImGuiCol_ChildBg, panel_bg);
                ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0.86f, 0.86f, 0.86f, 1.0f));
                ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.12f, 0.12f, 0.12f, 1.0f));
                ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(0.93f, 0.93f, 0.93f, 1.0f));
                ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, ImVec4(0.88f, 0.88f, 0.88f, 1.0f));
                ImGui::PushStyleColor(ImGuiCol_FrameBgActive, ImVec4(0.84f, 0.84f, 0.84f, 1.0f));
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.90f, 0.90f, 0.90f, 1.0f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.84f, 0.84f, 0.84f, 1.0f));
                ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.78f, 0.78f, 0.78f, 1.0f));
                ImGui::PushStyleColor(ImGuiCol_ScrollbarBg, panel_bg);
                ImGui::PushStyleColor(ImGuiCol_ScrollbarGrab, ImVec4(0.80f, 0.80f, 0.80f, 1.0f));
                ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);

                const float ui_margin = 12.0f * ui_test_scale;
                const float ui_right_margin = 36.0f * ui_test_scale;
                const float ui_w = std::min(570.0f * ui_test_scale, std::max(0.0f, wall_w - ui_margin - ui_right_margin));
                const float ui_h = std::max(0.0f, wall_h - 2.0f * ui_margin);
                const float ui_x = std::max(ui_margin, wall_w - ui_w - ui_right_margin);
                const float ui_y = ui_margin;

                ImGui::SetNextWindowPos(ImVec2(ui_x - (float)tile.offset_x,
                                               ui_y - (float)tile.offset_y), ImGuiCond_Always);
                ImGui::SetNextWindowSize(ImVec2(ui_w, ui_h), ImGuiCond_Always);
                ImGuiWindowFlags prompt_flags =
                    ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoMove |
                    ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse |
                    ImGuiWindowFlags_NoSavedSettings;
                if (!display_root) prompt_flags |= ImGuiWindowFlags_NoInputs;
                ImGui::Begin("Prompt", nullptr, prompt_flags);

                const float input_h = 42.0f * ui_test_scale;
                const float input_gap = 10.0f * ui_test_scale;
                ImGui::BeginChild("prompt_log", ImVec2(0, -(input_h + input_gap)),
                                    0, ImGuiWindowFlags_NoScrollbar);
                const float pad  = 9.0f * ui_test_scale;
                const float gap  = 48.0f * ui_test_scale;
                const float tail = 7.0f * ui_test_scale;
                const float rounding = 12.0f * ui_test_scale;
                const float shadow = 2.0f * ui_test_scale;
                const ImU32 bubble_col = IM_COL32(0, 122, 255, 255);
                const ImU32 bubble_text = IM_COL32(255, 255, 255, 255);
                const float max_w = ImGui::GetContentRegionAvail().x * 0.78f;
                ImDrawList* draw = ImGui::GetWindowDrawList();
                for (const std::string& msg : prompt_log) {
                    const float wrap_w = max_w - 2.0f * pad;
                    const ImVec2 text_sz = ImGui::CalcTextSize(msg.c_str(), nullptr, false, wrap_w);
                    const float bw = std::min(max_w, text_sz.x + 2.0f * pad);
                    const float bh = text_sz.y + 2.0f * pad;
                    const ImVec2 cur = ImGui::GetCursorScreenPos();
                    const float avail_w = ImGui::GetContentRegionAvail().x;
                    const ImVec2 p1(cur.x + avail_w, cur.y + bh);
                    const ImVec2 p0(p1.x - bw, cur.y);

                    draw->AddRectFilled(ImVec2(p0.x, p0.y + shadow), ImVec2(p1.x, p1.y + shadow),
                                        IM_COL32(0, 0, 0, 16), rounding);
                    draw->AddRectFilled(p0, p1, bubble_col, rounding);
                    draw->AddTriangleFilled(ImVec2(p1.x - 18.0f * ui_test_scale, p1.y - 1.0f),
                                            ImVec2(p1.x - 6.0f * ui_test_scale, p1.y - 1.0f),
                                            ImVec2(p1.x - 3.0f * ui_test_scale, p1.y + tail),
                                            bubble_col);
                    draw->AddText(ImGui::GetFont(), ImGui::GetFontSize(),
                                  ImVec2(p0.x + pad, p0.y + pad),
                                  bubble_text,
                                  msg.c_str(), nullptr, wrap_w);
                    ImGui::Dummy(ImVec2(avail_w, bh + tail + gap));
                }
                ImGui::SetScrollHereY(1.0f);
                ImGui::EndChild();

                {
                    ImDrawList* panel_draw = ImGui::GetWindowDrawList();
                    const ImVec2 cur = ImGui::GetCursorScreenPos();
                    const float avail_w = ImGui::GetContentRegionAvail().x;
                    const ImVec2 p1(cur.x + avail_w, cur.y + input_h);
                    const ImVec2 p0(p1.x - max_w, cur.y);
                    panel_draw->AddRectFilled(p0, p1, IM_COL32(255, 255, 255, 255), input_h * 0.5f);
                    panel_draw->AddRect(p0, p1, IM_COL32(190, 190, 190, 255),
                                        input_h * 0.5f, 0, 1.5f * ui_test_scale);
                    panel_draw->AddText(ImGui::GetFont(), ImGui::GetFontSize(),
                                  ImVec2(p0.x + pad, p0.y + (input_h - ImGui::GetFontSize()) * 0.5f),
                                  IM_COL32(140, 140, 140, 255),
                                  "Type a prompt...");
                }

                ImGui::End();
                ImGui::PopStyleVar();
                ImGui::PopStyleColor(12);
            }

            // Read terminal prompts from stdin. Works whether stdin is a TTY
            // or a pipe (SSH + mpiexec forwarding). Lines are submitted on
            // newline; the SSH terminal handles editing/echo locally.
            if (display_root && prompt_write_fd >= 0) {
                unsigned char buf[256];
                struct pollfd pfd;
                pfd.fd = STDIN_FILENO;
                pfd.events = POLLIN;

                while (poll(&pfd, 1, 0) > 0 && (pfd.revents & (POLLIN | POLLHUP))) {
                    const ssize_t n = read(STDIN_FILENO, buf, sizeof(buf));
                    if (n <= 0) break;   // 0 = EOF, -1 = error

                    for (ssize_t i = 0; i < n; ++i) {
                        const char c = (char)buf[i];
                        if (c == '\n' || c == '\r') {
                            if (!line_buf.empty()) {
                                submit_prompt(line_buf);
                                line_buf.clear();
                            }
                            show_input_prompt();
                        } else if (line_buf.size() < 512) {
                            line_buf.push_back(c);
                        }
                    }
                }
            }

            cluster.broadcast_bytes(&viz_params, (int)sizeof(viz_params), 0);
            renderer.setParams(viz_params);

            // 1. Display root reads the stream. If there is a remote compute
            //    builder it forwards raw frames over the world; otherwise it
            //    builds the scene itself (fallback).
            bool scene_reset = false;
            bool scene_changed = false;
            std::vector<uint8_t> frame_packet;

            if (display_root) {
                bool reset = false;
                int added = 0;
                if (!fake_tokens) {
                    if (replay && stream.at_end() && (t - last_replay > 1.5f)) {
                        stream.rewind();
                        last_replay = t;
                    }
                    added = stream.poll(viz, reset);
                }

                if (cluster.has_remote_builder()) {
                    if (reset || added > 0 || (fake_tokens && frame_cursor < viz.frames.size())) {
                        if (reset) frame_cursor = 0;
                        frame_packet = make_frame_packet(viz, frame_cursor, reset);
                        frame_cursor = viz.frames.size();
                    }
                } else {
                    if (reset) pending_reset = true;
                    if (reset || added > 0) stream_dirty = true;
                    if (stream_dirty && (t - last_rebuild > 0.25f)) {
                        build_scene(viz, rgba, edges, basis, pending_reset, false, max_tokens());
                        scene_reset = pending_reset;
                        scene_changed = true;
                        pending_reset = false;
                        stream_dirty = false;
                        last_rebuild = t;
                    }
                }
            }

            // Frame broadcast: every rank participates when a remote builder
            // exists (root = display root; only the builder consumes).
            if (cluster.has_remote_builder()) {
                const std::vector<uint8_t> frames = broadcast_frames(cluster, frame_packet);
                (void)frames;   // displays never consume raw frames
            }

            // 2. Share the scene with every world rank (root = builder).
            {
                SceneData sd;
                sd.reset   = scene_reset;
                sd.changed = scene_changed;
                sd.rgba    = rgba;
                sd.edges   = edges;
                SceneData scene = distribute_scene(cluster, sd, cluster.is_builder());

                if (scene.changed) {
                    rgba  = std::move(scene.rgba);
                    edges = std::move(scene.edges);
                    renderer.uploadTokens(rgba);
                    renderer.uploadEdges(edges);
                }
                if (scene.reset) {
                    renderer.clearHistory();
                    reveal_start = t;
                }
            }

            renderer.setCamera(t, (float)tile.global_width / (float)tile.global_height);
            renderer.renderScene(tile, t - reveal_start);
            if (viz_params.show_bounds) renderer.renderBounds(tile);

            ImGui::Render();
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

            wm.swapBuffers();
        }

        if (prompt_write_fd >= 0) {
            close(prompt_write_fd);
            prompt_write_fd = -1;
        }

        if (gpt2_pid > 0) {
            int status = 0;
            if (waitpid(gpt2_pid, &status, WNOHANG) == 0) {
                kill(gpt2_pid, SIGTERM);
                waitpid(gpt2_pid, &status, 0);
            }
        }

        ImGui_ImplOpenGL3_Shutdown();
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();

        renderer.shutdown(); 

    return 0;

}

static int run_builder(ClusterContext& cluster) {
    VizFrame viz;
    SceneBasis basis;
    std::vector<float> rgba;
    std::vector<uint32_t> edges;
    bool stream_dirty = false;
    bool pending_reset = false;
    float last_rebuild = -1.0f;

    const auto t0 = std::chrono::steady_clock::now();

    while (cluster.all_true(true)) {
        // Receive raw frames broadcast by the display root.
        const std::vector<uint8_t> pkt = broadcast_frames(cluster, {});
        if (!pkt.empty()) {
            bool reset = false;
            const int added = apply_frame_packet(pkt, viz, reset);
            if (reset) pending_reset = true;
            if (reset || added > 0) stream_dirty = true;
        }

        const float t = std::chrono::duration<float>(std::chrono::steady_clock::now() - t0).count();

        bool scene_reset = false;
        bool scene_changed = false;
        if (stream_dirty && (t - last_rebuild > 0.25f)) {
            build_scene(viz, rgba, edges, basis, pending_reset, false, max_tokens());
            scene_reset = pending_reset;
            scene_changed = true;
            pending_reset = false;
            stream_dirty = false;
            last_rebuild = t;
        }

        SceneData sd;
        sd.reset = scene_reset;
        sd.changed = scene_changed;
        sd.rgba = rgba;
        sd.edges = edges;
        (void)distribute_scene(cluster, sd, true);
    }
    return 0;
}

static int run_compute(ClusterContext& cluster){
    if (cluster.is_builder()) return run_builder(cluster);

    // Non-builder compute ranks just keep the world collectives in step with
    // the displays, discarding both the frames and the scene.
    while (cluster.all_true(true)) {
        if (cluster.has_remote_builder()) {
            (void)broadcast_frames(cluster, {});
        }
        SceneData dummy;
        (void)distribute_scene(cluster, dummy, false);
    }
    return 0;
}
