#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include <iostream>
#include <cstring> 
#include <algorithm> 
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <string>
#include <utility>
#include <vector>

#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>

#include "cluster.h"
#include "renderer.h"
#include "window_manager.h"

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"

#include "viz_data.h"

static bool shared_prologue(ClusterContext& cluster);

static int run_display(ClusterContext& cluster);
static int run_compute(ClusterContext& cluster);

static void error_callback(int error, const char* description) {
    std::cerr << "glfw error " << error << " : " << description << '\n';
}

int main(int argc, char** argv) {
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
    const GLFWvidmode* mode = glfwGetVideoMode(monitor);
    if (mode) { 
      tile_w = mode->width;
      tile_h = mode->height;  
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
        if (!ok || p + n > end) { ok = false; return false; }
        std::memcpy(dst, p, n);
        p += n;
        return true;
    }
};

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

static std::vector<uint8_t> broadcast_frame_packet(ClusterContext& cluster,
                                                    const std::vector<uint8_t>& root_packet) {
#ifdef USE_MPI
    int32_t size = (int32_t)root_packet.size();
    cluster.broadcast_bytes(&size, sizeof(size), 0);
    if (size < 0 || size > (1 << 26)) return {};

    std::vector<uint8_t> packet((size_t)size);
    if (size > 0) {
        if (cluster.display_rank == 0) {
            std::memcpy(packet.data(), root_packet.data(), (size_t)size);
        }
        cluster.broadcast_bytes(packet.data(), size, 0);
    }
    return packet;
#else
    (void)cluster;
    return root_packet;
#endif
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
};

static void build_scene(const VizFrame& viz,
                        std::vector<float>& rgba,
                        std::vector<uint32_t>& edges,
                        SceneBasis& basis,
                        bool recompute_pca,
                        bool verbose) {
    rgba.clear();
    edges.clear();

    const int n_tokens = (int)viz.token_count();
    const int n_dim    = viz.n_embd;
    if (n_tokens <= 0 || n_dim <= 0) {
        if (recompute_pca) basis = SceneBasis{};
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

    build_knn_edges(X, n_tokens, n_dim, 4, edges);

    if (recompute_pca || !basis.valid) {
        Pca3Result pca;
        const bool have_pca = pca3_projection(X, n_tokens, n_dim, pca);
        basis = SceneBasis{};

        if (have_pca) {
            basis.mean  = pca.mean;
            basis.basis = pca.basis;
            basis.valid = true;
            for (int d = 0; d < 3; ++d) {
                basis.minv[d] = 1e30f;
                basis.maxv[d] = -1e30f;
                for (int i = 0; i < n_tokens; ++i) {
                    const float value = pca.scores[(size_t)i*3 + d];
                    basis.minv[d] = std::min(basis.minv[d], value);
                    basis.maxv[d] = std::max(basis.maxv[d], value);
                }
            }
        } else {
            for (int d = 0; d < 3; ++d) {
                basis.minv[d] = 1e30f;
                basis.maxv[d] = -1e30f;
                for (int i = 0; i < n_tokens; ++i) {
                    const float value = X[(size_t)i*n_dim + d];
                    basis.minv[d] = std::min(basis.minv[d], value);
                    basis.maxv[d] = std::max(basis.maxv[d], value);
                }
            }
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

    const float rt = (max_pos > 0) ? (float)max_pos : 1.0f;

    rgba.reserve((size_t)n_tokens * 4);
    for (int i = 0; i < n_tokens; ++i) {
        for (int d = 0; d < 3; ++d) {
            const float value = value_at(i, d);
            const float range = (basis.maxv[d] > basis.minv[d])
                ? (basis.maxv[d] - basis.minv[d]) : 1.0f;
            rgba.push_back(((value - basis.minv[d]) / range) * 2.0f - 1.0f);
        }
        rgba.push_back(times[(size_t)i] / rt);
    }
}

static int run_display(ClusterContext& cluster) {
        signal(SIGPIPE, SIG_IGN);

        const char* local_wall_env = std::getenv("VIZ_LOCAL_WALL");
        const bool local_wall_mode = local_wall_env && std::atoi(local_wall_env) != 0;

        std::string window_title = "video wall";
        if (local_wall_mode) {
            window_title = "dialog [" + std::to_string(cluster.tile_col()) + "," +
                           std::to_string(cluster.tile_row()) + "]";
        }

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

        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
        io.IniFilename = nullptr;
        ImGui::StyleColorsDark();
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
        const bool show_bounds = bounds_env && std::atoi(bounds_env) != 0;

        VizParams viz_params;
        viz_params.show_bounds = show_bounds ? 1 : 0;
        viz_params.reveal_seconds = 2.0f;

        NeuronStream stream;
        if (display_root && !fake_tokens) stream.open("resid_l8.bin");

        VizFrame viz;
        bool stream_reset = false;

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
            stream.poll(viz, stream_reset);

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
        build_scene(viz, rgba, edges, basis, true, true);

        Renderer renderer;
        if (!renderer.init(
                           "shaders/fullscreen.vert",
                           "shaders/background.frag")) {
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
            int prompt_pipe[2] = { -1, -1 };
            if (pipe(prompt_pipe) != 0) {
                std::cerr << "Failed to create prompt pipe\n";
            } else {
                gpt2_pid = fork();
                if (gpt2_pid == 0) {
                    close(prompt_pipe[1]);
                    if (dup2(prompt_pipe[0], STDIN_FILENO) < 0) _exit(127);
                    close(prompt_pipe[0]);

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
                              << "; type prompts in the ImGui box\n";
                } else {
                    close(prompt_pipe[0]);
                    close(prompt_pipe[1]);
                    std::cerr << "Failed to fork gpt-2-backend\n";
                }
            }
        }

        char prompt_buf[512] = "";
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

        bool terminal_reader = false;
        bool terminal_raw = false;
        int terminal_flags = -1;
        int esc_state = 0;
        struct termios terminal_saved {};

        if (display_root && prompt_write_fd >= 0) {
            if (isatty(STDIN_FILENO)) {
                if (tcgetattr(STDIN_FILENO, &terminal_saved) == 0) {
                    struct termios raw = terminal_saved;
                    raw.c_lflag &= ~(ICANON | ECHO | ISIG | IEXTEN);
                    raw.c_iflag &= ~(IXON | ICRNL);
                    raw.c_cc[VMIN]  = 0;
                    raw.c_cc[VTIME] = 0;

                    if (tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0) {
                        terminal_raw = true;
                        terminal_reader = true;
                        terminal_flags = fcntl(STDIN_FILENO, F_GETFL, 0);
                        if (terminal_flags != -1) {
                            fcntl(STDIN_FILENO, F_SETFL, terminal_flags | O_NONBLOCK);
                        }
                        std::cerr << "Terminal live input enabled: type in the terminal or ImGui.\n";
                    }
                }
            } else {
                std::cerr << "Terminal stdin is not a TTY; use the ImGui prompt box.\n";
            }
        }

        //auto now = std::chrono::steady_clock::now().time_since_epoch();
        //float t = std::chrono::duration<float>(now).count();
        const float start_time = (float)glfwGetTime();

        bool  stream_dirty = false;
        size_t broadcast_cursor = 0;
        float last_rebuild = -1.0f;
        float reveal_start = 0.0f;
        float last_replay = -1.0f;

        int running = 1;
        while (running) {
            running = !wm.shouldClose(); 
            // display process knows window liftime, so it tells compute process when to die 
            int flag = running; 
            cluster.broadcast_int(flag, 0);
            if (!flag) break; 

            wm.pollEvents();
            glClear(GL_COLOR_BUFFER_BIT);

            const float t = (float)glfwGetTime() - start_time;

            ImGui_ImplOpenGL3_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();

            if (display_root && prompt_write_fd >= 0) {
                ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_FirstUseEver);
                ImGui::SetNextWindowSize(ImVec2(380.0f, 260.0f), ImGuiCond_FirstUseEver);
                ImGui::Begin("Prompt");
                ImGui::BeginChild("prompt_log", ImVec2(0, -ImGui::GetFrameHeightWithSpacing()), true);
                for (const std::string& p : prompt_log) {
                    ImGui::TextWrapped("> %s", p.c_str());
                }
                ImGui::EndChild();

                bool enter = ImGui::InputTextWithHint("##prompt", "Type a prompt...",
                                                       prompt_buf, IM_ARRAYSIZE(prompt_buf),
                                                       ImGuiInputTextFlags_EnterReturnsTrue);
                ImGui::SameLine();
                bool send = ImGui::Button("Send");
                if ((enter || send) && prompt_buf[0] != '\0') {
                    if (submit_prompt(prompt_buf)) {
                        prompt_buf[0] = '\0';
                    }
                }
                ImGui::End();
            }

            if (display_root) {
                ImGui::SetNextWindowPos(ImVec2(400.0f, 10.0f), ImGuiCond_FirstUseEver);
                ImGui::Begin("Visual parameters");

                ImGui::Text("rank %d  tile (%d,%d)", cluster.rank, tile.tile_col, tile.tile_row);
                ImGui::Separator();
                ImGui::SliderFloat("Point size",       &viz_params.point_size,      0.0f, 30.0f);
                ImGui::SliderFloat("Token opacity",    &viz_params.token_opacity,   0.0f, 1.0f);
                ImGui::Separator();
                ImGui::SliderFloat("Path thick",       &viz_params.path_thick,      0.0f, 20.0f);
                ImGui::SliderFloat("Path thin",        &viz_params.path_thin,       0.0f, 10.0f);
                ImGui::SliderFloat("Path curvature",   &viz_params.path_curvature,  0.0f, 1.5f);
                ImGui::SliderFloat("Path opacity",     &viz_params.path_opacity,    0.0f, 1.0f);
                ImGui::SliderFloat("Path head glow",   &viz_params.path_head,       0.0f, 2.0f);
                ImGui::SliderFloat("Path fade",        &viz_params.path_fade,       0.0f, 0.2f);
                ImGui::Separator();
                ImGui::SliderFloat("Reveal seconds",   &viz_params.reveal_seconds,  0.1f, 30.0f);
                ImGui::SliderFloat("Feedback decay",   &viz_params.feedback_decay,  0.0f, 0.995f);
                ImGui::SliderFloat("Post blur",        &viz_params.blur_radius,     0.0f, 12.0f);
                ImGui::SliderFloat("Chromatic offset", &viz_params.chroma,          0.0f, 30.0f);
                ImGui::Separator();
                ImGui::SliderFloat("Scene zoom",       &viz_params.scene_zoom,      0.1f, 4.0f);
                ImGui::SliderFloat("Scene pan X",      &viz_params.scene_pan_x,    -0.5f, 0.5f);
                ImGui::SliderFloat("Scene pan Y",      &viz_params.scene_pan_y,    -0.5f, 0.5f);
                bool bounds = viz_params.show_bounds != 0;
                if (ImGui::Checkbox("Show bounds", &bounds)) {
                    viz_params.show_bounds = bounds ? 1 : 0;
                }
                if (ImGui::Button("Reset parameters")) {
                    viz_params = VizParams{};
                }
                ImGui::End();
            }

            if (terminal_reader) {
                if (prompt_write_fd < 0) {
                    terminal_reader = false;
                } else {
                    unsigned char buf[256];
                    for (;;) {
                        ssize_t n = read(STDIN_FILENO, buf, sizeof(buf));
                        if (n <= 0) {
                            if (n == 0) terminal_reader = false;
                            break;
                        }

                        for (ssize_t i = 0; i < n; ++i) {
                            const unsigned char ch = buf[i];
                            if (esc_state == 1) {
                                esc_state = (ch == '[') ? 2 : 0;
                                continue;
                            }
                            if (esc_state == 2) {
                                if (ch >= 0x40 && ch <= 0x7e) esc_state = 0;
                                continue;
                            }

                            if (ch == 0x1b) {
                                esc_state = 1;
                            } else if (ch == '\r' || ch == '\n') {
                                write(STDOUT_FILENO, "\r\n", 2);
                                if (prompt_buf[0] != '\0') {
                                    if (submit_prompt(prompt_buf)) prompt_buf[0] = '\0';
                                }
                            } else if (ch == 0x7f || ch == 0x08) {
                                size_t len = std::strlen(prompt_buf);
                                if (len > 0) {
                                    size_t i2 = len - 1;
                                    while (i2 > 0 && (static_cast<unsigned char>(prompt_buf[i2]) & 0xC0) == 0x80) --i2;
                                    prompt_buf[i2] = '\0';
                                    write(STDOUT_FILENO, "\b \b", 3);
                                }
                            } else if (ch == 0x03) {
                                write(STDOUT_FILENO, "^C\r\n", 4);
                                glfwSetWindowShouldClose(window, GLFW_TRUE);
                                terminal_reader = false;
                                break;
                            } else if (ch == 0x04) {
                                if (prompt_buf[0] == '\0') {
                                    glfwSetWindowShouldClose(window, GLFW_TRUE);
                                    terminal_reader = false;
                                    break;
                                }
                            } else if (ch >= 0x20) {
                                size_t len = std::strlen(prompt_buf);
                                if (len + 1 < sizeof(prompt_buf)) {
                                    prompt_buf[len] = (char)ch;
                                    prompt_buf[len + 1] = '\0';
                                    write(STDOUT_FILENO, &ch, 1);
                                }
                            }
                        }
                        if (!terminal_reader) break;
                    }
                    if (prompt_write_fd < 0) terminal_reader = false;
                }
            }

            cluster.broadcast_bytes(&viz_params, (int)sizeof(viz_params), 0);
            renderer.setParams(viz_params);

            std::vector<uint8_t> root_packet;
            int added = 0;
            bool reset = false;

            if (fake_tokens) {
                if (display_root && broadcast_cursor < viz.frames.size() && viz.n_embd > 0) {
                    root_packet = make_frame_packet(viz, broadcast_cursor, true);
                    broadcast_cursor = viz.frames.size();
                }
                const std::vector<uint8_t> packet = broadcast_frame_packet(cluster, root_packet);
                if (!display_root && !packet.empty()) {
                    added = apply_frame_packet(packet, viz, reset);
                }
            } else {
                if (display_root) {
                    if (replay && stream.at_end() && (t - last_replay > 1.5f)) {
                        stream.rewind();
                        last_replay = t;
                    }
                    added = stream.poll(viz, reset);
                    if (reset) broadcast_cursor = 0;
                    if (stream.header_ready) {
                        root_packet = make_frame_packet(viz, broadcast_cursor, reset);
                        broadcast_cursor = viz.frames.size();
                    }
                }

                const std::vector<uint8_t> packet = broadcast_frame_packet(cluster, root_packet);
                if (!display_root) {
                    added = apply_frame_packet(packet, viz, reset);
                }
            }

            stream_reset = reset;
            if (stream_reset || added > 0) stream_dirty = true;
            if (stream_dirty && (t - last_rebuild > 0.25f)) {
                build_scene(viz, rgba, edges, basis, stream_reset, false);
                renderer.uploadTokens(rgba);
                renderer.uploadEdges(edges);
                if (stream_reset) {
                    renderer.clearHistory();
                    reveal_start = t;
                }
                stream_reset = false;
                stream_dirty = false;
                last_rebuild = t;
            }

            renderer.setCamera(t, (float)tile.global_width / (float)tile.global_height);
            renderer.renderScene(tile, t - reveal_start);
            if (viz_params.show_bounds) renderer.renderBounds(tile);

            ImGui::Render();
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

            wm.swapBuffers();
        }

        if (terminal_raw) {
            tcsetattr(STDIN_FILENO, TCSANOW, &terminal_saved);
            terminal_raw = false;
        }
        if (terminal_flags != -1) {
            fcntl(STDIN_FILENO, F_SETFL, terminal_flags);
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

static int run_compute(ClusterContext& cluster){
  int running = 1;
  while (running) {
    cluster.broadcast_int(running, 0);
    if (!running) break;
  }
  return 0;
}
