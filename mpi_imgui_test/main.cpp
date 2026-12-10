#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include <mpi.h>

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static constexpr int kMargin = 16;

static std::string read_file(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "cannot open shader " << path << '\n';
        return {};
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static GLuint compile_shader(GLenum type, const std::string& src, const char* name) {
    GLuint shader = glCreateShader(type);
    const char* p = src.c_str();
    glShaderSource(shader, 1, &p, nullptr);
    glCompileShader(shader);

    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        GLint len = 0;
        glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &len);
        std::vector<char> log((size_t)(len > 1 ? len : 1));
        glGetShaderInfoLog(shader, len, nullptr, log.data());
        std::cerr << "shader compile failed (" << name << "):\n" << log.data() << '\n';
        glDeleteShader(shader);
        return 0;
    }
    return shader;
}

static GLuint link_program(const char* vert_path, const char* frag_path) {
    const std::string vs_src = read_file(vert_path);
    const std::string fs_src = read_file(frag_path);
    if (vs_src.empty() || fs_src.empty()) return 0;

    GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src, vert_path);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src, frag_path);
    if (vs == 0 || fs == 0) {
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        return 0;
    }

    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);

    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        GLint len = 0;
        glGetProgramiv(prog, GL_INFO_LOG_LENGTH, &len);
        std::vector<char> log((size_t)(len > 1 ? len : 1));
        glGetProgramInfoLog(prog, len, nullptr, log.data());
        std::cerr << "program link failed:\n" << log.data() << '\n';
        glDeleteProgram(prog);
        prog = 0;
    }

    glDetachShader(prog, vs);
    glDetachShader(prog, fs);
    glDeleteShader(vs);
    glDeleteShader(fs);
    return prog;
}

static GLuint make_quad() {
    const float verts[] = {
        -1.0f, -1.0f,   1.0f, -1.0f,   1.0f, 1.0f,
        -1.0f, -1.0f,   1.0f,  1.0f,  -1.0f, 1.0f,
    };

    GLuint vao = 0, vbo = 0;
    glGenVertexArrays(1, &vao);
    glGenBuffers(1, &vbo);
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(verts), verts, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    return vao;
}

static bool make_fbo(int w, int h, GLuint& fbo, GLuint& tex) {
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);

    const GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glBindTexture(GL_TEXTURE_2D, 0);
    return status == GL_FRAMEBUFFER_COMPLETE;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int cols = (int)std::ceil(std::sqrt((double)size));
    const int rows = (size + cols - 1) / cols;

    const int tile_w = std::atoi(std::getenv("TILE_W") ? std::getenv("TILE_W") : "480");
    const int tile_h = std::atoi(std::getenv("TILE_H") ? std::getenv("TILE_H") : "270");
    const int global_w = tile_w * cols;
    const int global_h = tile_h * rows;

    const int col = rank % cols;
    const int row = rank / cols;
    const int offset_x = col * tile_w;
    const int offset_y = row * tile_h;

    if (!glfwInit()) {
        std::cerr << "glfwInit failed\n";
        MPI_Finalize();
        return 1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_SCALE_TO_MONITOR, GLFW_FALSE);
    glfwWindowHint(GLFW_DECORATED, GLFW_TRUE);
    glfwWindowHintString(GLFW_WAYLAND_APP_ID, "mpi-test");
    glfwWindowHintString(GLFW_X11_CLASS_NAME, "mpi-test");
    glfwWindowHintString(GLFW_X11_INSTANCE_NAME, "mpi-test");

    char title[128];
    std::snprintf(title, sizeof(title), "mpi-test rank %d [%d,%d]", rank, col, row);

    GLFWwindow* window = glfwCreateWindow(tile_w, tile_h, title, nullptr, nullptr);
    if (!window) {
        std::cerr << "glfwCreateWindow failed\n";
        glfwTerminate();
        MPI_Finalize();
        return 1;
    }

    glfwSetWindowPos(window, offset_x, offset_y);

    int frame_l = 0, frame_t = 0, frame_r = 0, frame_b = 0;
    glfwGetWindowFrameSize(window, &frame_l, &frame_t, &frame_r, &frame_b);
    glfwSetWindowPos(window, offset_x - frame_l, offset_y - frame_t);

    int win_w = 0, win_h = 0, fb_w = 0, fb_h = 0;
    glfwGetWindowSize(window, &win_w, &win_h);
    glfwGetFramebufferSize(window, &fb_w, &fb_h);
    std::printf("rank %d: logical tile %dx%d window %dx%d framebuffer %dx%d frame %d,%d,%d,%d\n",
                rank, tile_w, tile_h, win_w, win_h, fb_w, fb_h,
                frame_l, frame_t, frame_r, frame_b);

    // Render in framebuffer pixels. On HiDPI/Wayland the framebuffer is often
    // larger than the logical window size, while glfwSetWindowPos uses logical
    // screen coordinates.
    const int render_w = fb_w;
    const int render_h = fb_h;
    const int render_global_w = render_w * cols;
    const int render_global_h = render_h * rows;
    const int render_offset_x = col * render_w;
    const int render_offset_y = row * render_h;

    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
        std::cerr << "gladLoadGLLoader failed\n";
        glfwDestroyWindow(window);
        glfwTerminate();
        MPI_Finalize();
        return 1;
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.IniFilename = nullptr;
    ImGui::StyleColorsDark();
    if (!ImGui_ImplGlfw_InitForOpenGL(window, true) ||
        !ImGui_ImplOpenGL3_Init("#version 330")) {
        std::cerr << "ImGui init failed\n";
        ImGui::DestroyContext();
        glfwDestroyWindow(window);
        glfwTerminate();
        MPI_Finalize();
        return 1;
    }

    GLuint scene_program = link_program("shaders/fullscreen.vert", "shaders/scene.frag");
    GLuint post_program  = link_program("shaders/fullscreen.vert", "shaders/post.frag");
    if (scene_program == 0 || post_program == 0) {
        std::cerr << "shader program creation failed\n";
        MPI_Finalize();
        return 1;
    }

    GLuint quad_vao = make_quad();

    const int scene_w = render_w + 2 * kMargin;
    const int scene_h = render_h + 2 * kMargin;
    GLuint scene_fbo = 0, scene_tex = 0;
    if (!make_fbo(scene_w, scene_h, scene_fbo, scene_tex)) {
        std::cerr << "FBO incomplete\n";
        MPI_Finalize();
        return 1;
    }

    const GLint u_scene_tile_offset = glGetUniformLocation(scene_program, "uTileOffset");
    const GLint u_scene_tile_size   = glGetUniformLocation(scene_program, "uTileSize");
    const GLint u_scene_global_size = glGetUniformLocation(scene_program, "uGlobalSize");
    const GLint u_scene_time        = glGetUniformLocation(scene_program, "uTime");

    const GLint u_post_scene         = glGetUniformLocation(post_program, "uScene");
    const GLint u_post_sample_origin = glGetUniformLocation(post_program, "uSampleOrigin");
    const GLint u_post_sample_scale  = glGetUniformLocation(post_program, "uSampleScale");
    const GLint u_post_texel         = glGetUniformLocation(post_program, "uTexel");
    const GLint u_post_chroma        = glGetUniformLocation(post_program, "uChroma");
    const GLint u_post_invert        = glGetUniformLocation(post_program, "uInvert");

    bool invert = false;
    float chroma = 0.0f;
    unsigned long long mpi_frame = 0;

    float ui_pos[2]  = { 320.0f, 80.0f };
    float ui_size[2] = { 560.0f, 340.0f };

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        if (rank == 0) ++mpi_frame;

        ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
        ImGui::Begin("MPI wall test");
        ImGui::Text("rank %d / %d", rank, size);
        ImGui::Text("tile (%d,%d)  window %dx%d", col, row, tile_w, tile_h);
        ImGui::Text("logical offset (%d,%d)  global %dx%d", offset_x, offset_y, global_w, global_h);
        ImGui::Text("render offset (%d,%d)  global %dx%d", render_offset_x, render_offset_y,
                    render_global_w, render_global_h);
        ImGui::Text("MPI frame: %llu", mpi_frame);
        ImGui::Text("FPS: %.1f", io.Framerate);
        ImGui::Separator();
        if (rank == 0) {
            ImGui::Checkbox("Invert post", &invert);
            ImGui::SliderFloat("Chromatic offset", &chroma, 0.0f, 20.0f);
            ImGui::DragFloat2("Shared UI pos", ui_pos, 1.0f, -1000.0f, 2000.0f);
            ImGui::DragFloat2("Shared UI size", ui_size, 1.0f, 100.0f, 2000.0f);
        } else {
            ImGui::Text("Controls come from rank 0");
        }
        ImGui::End();

        int invert_i = invert ? 1 : 0;
        MPI_Bcast(&mpi_frame, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
        MPI_Bcast(&invert_i, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(&chroma, 1, MPI_FLOAT, 0, MPI_COMM_WORLD);
        MPI_Bcast(ui_pos, 2, MPI_FLOAT, 0, MPI_COMM_WORLD);
        MPI_Bcast(ui_size, 2, MPI_FLOAT, 0, MPI_COMM_WORLD);
        invert = invert_i != 0;

        // One logical ImGui window spanning the whole wall. Each rank offsets
        // it by its tile origin, so the clipped portions line up.
        ImGui::SetNextWindowPos(
            ImVec2(ui_pos[0] - (float)offset_x, ui_pos[1] - (float)offset_y),
            ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(ui_size[0], ui_size[1]), ImGuiCond_Always);
        ImGui::Begin("Shared wall UI", nullptr,
                     ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
                     ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings);
        ImGui::Text("global pos %.0f,%.0f   size %.0f x %.0f",
                    ui_pos[0], ui_pos[1], ui_size[0], ui_size[1]);
        ImGui::Text("rank %d  tile (%d,%d)  offset (%d,%d)",
                    rank, col, row, offset_x, offset_y);
        ImGui::Text("MPI frame %llu", mpi_frame);
        ImGui::Separator();
        ImGui::Text("This window spans the wall. Each rank clips its own slice.");
        ImGui::End();

        // Scene pass: render an expanded tile into the FBO.
        glBindFramebuffer(GL_FRAMEBUFFER, scene_fbo);
        glViewport(0, 0, scene_w, scene_h);
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        glUseProgram(scene_program);
        glUniform2f(u_scene_tile_offset, (float)(render_offset_x - kMargin),
                                         (float)(render_offset_y - kMargin));
        glUniform2f(u_scene_tile_size,   (float)scene_w, (float)scene_h);
        glUniform2f(u_scene_global_size, (float)render_global_w, (float)render_global_h);
        glUniform1f(u_scene_time,        (float)glfwGetTime());
        glBindVertexArray(quad_vao);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glBindVertexArray(0);

        // Post pass: crop the centre tile and apply chromatic/invert.
        glBindFramebuffer(GL_FRAMEBUFFER, 0);

        // Use the real framebuffer size. On HiDPI/Wayland the framebuffer can
        // be larger than the requested window size; using tile_w/tile_h here
        // leaves the rest of the window untouched (black/previous frame).
        int fb_w_now = 0, fb_h_now = 0;
        glfwGetFramebufferSize(window, &fb_w_now, &fb_h_now);
        glViewport(0, 0, fb_w_now, fb_h_now);

        glUseProgram(post_program);
        glUniform1i(u_post_scene, 0);
        glUniform2f(u_post_sample_origin, (float)kMargin / (float)scene_w,
                                         (float)kMargin / (float)scene_h);
        glUniform2f(u_post_sample_scale,  (float)render_w / (float)scene_w,
                                         (float)render_h / (float)scene_h);
        glUniform2f(u_post_texel, 1.0f / (float)scene_w, 1.0f / (float)scene_h);
        glUniform1f(u_post_chroma, chroma);
        glUniform1i(u_post_invert, invert ? 1 : 0);

        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, scene_tex);
        glBindVertexArray(quad_vao);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glBindVertexArray(0);
        glBindTexture(GL_TEXTURE_2D, 0);
        glUseProgram(0);

        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        glfwSwapBuffers(window);
    }

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();

    glDeleteFramebuffers(1, &scene_fbo);
    glDeleteTextures(1, &scene_tex);
    glDeleteVertexArrays(1, &quad_vao);
    glDeleteProgram(scene_program);
    glDeleteProgram(post_program);

    glfwDestroyWindow(window);
    glfwTerminate();

    MPI_Finalize();
    return 0;
}
