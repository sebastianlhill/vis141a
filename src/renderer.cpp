#include "renderer.h"
#include "shader.h"   // shader methods 

#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include <cmath>
#include <cstring>
#include <iostream>

static constexpr int kPathSegments = 12;   // must match SEGMENTS in path.vert

static void mat4_mul(float out[16], const float a[16], const float b[16]) {
    float r[16];
    for (int c = 0; c < 4; ++c) {
        for (int row = 0; row < 4; ++row) {
            r[c * 4 + row] =
                a[0 * 4 + row] * b[c * 4 + 0] +
                a[1 * 4 + row] * b[c * 4 + 1] +
                a[2 * 4 + row] * b[c * 4 + 2] +
                a[3 * 4 + row] * b[c * 4 + 3];
        }
    }
    std::memcpy(out, r, sizeof(r));
}

static void mat4_perspective(float m[16], float fovy, float aspect, float znear, float zfar) {
    const float f = 1.0f / std::tan(fovy * 0.5f);
    std::memset(m, 0, 16 * sizeof(float));
    m[0]  = f / aspect;
    m[5]  = f;
    m[10] = (zfar + znear) / (znear - zfar);
    m[11] = -1.0f;
    m[14] = (2.0f * zfar * znear) / (znear - zfar);
}

static void mat4_look_at(float m[16], const float eye[3], const float center[3], const float up[3]) {
    float f[3] = { center[0] - eye[0], center[1] - eye[1], center[2] - eye[2] };
    const float fl = std::sqrt(f[0]*f[0] + f[1]*f[1] + f[2]*f[2]);
    f[0] /= fl; f[1] /= fl; f[2] /= fl;

    float s[3] = {
        f[1]*up[2] - f[2]*up[1],
        f[2]*up[0] - f[0]*up[2],
        f[0]*up[1] - f[1]*up[0],
    };
    const float sl = std::sqrt(s[0]*s[0] + s[1]*s[1] + s[2]*s[2]);
    s[0] /= sl; s[1] /= sl; s[2] /= sl;

    const float u[3] = {
        s[1]*f[2] - s[2]*f[1],
        s[2]*f[0] - s[0]*f[2],
        s[0]*f[1] - s[1]*f[0],
    };

    std::memset(m, 0, 16 * sizeof(float));
    m[0] = s[0]; m[4] = s[1]; m[8]  = s[2];
    m[12] = -(s[0]*eye[0] + s[1]*eye[1] + s[2]*eye[2]);
    m[1] = u[0]; m[5] = u[1]; m[9]  = u[2];
    m[13] = -(u[0]*eye[0] + u[1]*eye[1] + u[2]*eye[2]);
    m[2] = -f[0]; m[6] = -f[1]; m[10] = -f[2];
    m[14] = f[0]*eye[0] + f[1]*eye[1] + f[2]*eye[2];
    m[15] = 1.0f;
}

void Renderer::setCamera(float time_seconds, float aspect) {
    const float a = time_seconds * 0.00f;
    const float eye[3] = {
        3.2f ,
        0.9f,
        3.2f,
        //3.2f * std::cos(a),
        //0.9f + 0.2f * std::sin(time_seconds * 0.35f),
        //3.2f * std::sin(a),
    };
    const float center[3] = { 0.0f, 0.0f, 0.0f };
    const float up[3]     = { 0.0f, 1.0f, 0.0f };

    if (aspect <= 0.0f) aspect = 1.0f;

    float proj[16];
    mat4_look_at(view_, eye, center, up);
    float FOV = 40.0f;
    mat4_perspective(proj, FOV  * 3.14159265358979f / 180.0f, aspect, 0.1f, 40.0f);
    mat4_mul(viewProj_, proj, view_);
}

static void tile_rect(const TileInfo& t, float out[4]) {
    const float W = (float)t.global_width;
    const float H = (float)t.global_height;
    out[0] = (float)t.offset_x / W;
    out[1] = 1.0f - (float)(t.offset_y + t.tile_height) / H;
    out[2] = (float)t.tile_width / W;
    out[3] = (float)t.tile_height / H;
}

Renderer::~Renderer() {
    // Do NOT delete GL objects here: the context is usually gone by now.
    // Call shutdown() explicitly before the window is destroyed.
}

bool Renderer::init(
                    const std::string& vert_path,
                    const std::string& frag_path)
{
    const float quad_vertices[] = {
        -1.0f, -1.0f,   1.0f, -1.0f,   1.0f, 1.0f,
        -1.0f, -1.0f,   1.0f,  1.0f,  -1.0f, 1.0f,
    };
    glGenVertexArrays(1, &quad_vao_);
    glGenBuffers(1, &quad_vbo_);
    glBindVertexArray(quad_vao_);
    glBindBuffer(GL_ARRAY_BUFFER, quad_vbo_);
    glBufferData(GL_ARRAY_BUFFER, sizeof(quad_vertices), quad_vertices, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    shader_program_ = loadShaderProgram(vert_path, frag_path);
    if (shader_program_ == 0) {
        std::cerr << "Failed to load shader program\n";
        return false;
    }
    u_tileOffset_ = glGetUniformLocation(shader_program_, "uTileOffset");
    u_tileSize_   = glGetUniformLocation(shader_program_, "uTileSize");
    u_globalSize_ = glGetUniformLocation(shader_program_, "uGlobalSize");
    u_tileIndex_  = glGetUniformLocation(shader_program_, "uTileIndex");
    u_gridSize_   = glGetUniformLocation(shader_program_, "uGridSize");
    u_time_       = glGetUniformLocation(shader_program_, "u_time");
    return true;
}

bool Renderer::initTokenPass(
                    const std::string& vert_path,
                    const std::string& frag_path)
{
    token_program_ = loadShaderProgram(vert_path, frag_path);
    if (token_program_ == 0) {
        std::cerr << "Failed to load token shader program\n";
        return false;
    }

    u_tokens_          = glGetUniformLocation(token_program_, "uTokens");
    u_tokenViewProj_   = glGetUniformLocation(token_program_, "uViewProj");
    u_tokenView_       = glGetUniformLocation(token_program_, "uView");
    u_tokenTileRect_   = glGetUniformLocation(token_program_, "uTileRect");
    u_tokenPointSize_  = glGetUniformLocation(token_program_, "uPointSize");
    u_tokenOpacity_    = glGetUniformLocation(token_program_, "uTokenOpacity");
    u_tokenSceneZoom_  = glGetUniformLocation(token_program_, "uSceneZoom");
    u_tokenScenePan_   = glGetUniformLocation(token_program_, "uScenePan");
    u_tokenTime_       = glGetUniformLocation(token_program_, "uTime");
    u_tokenReveal_     = glGetUniformLocation(token_program_, "uRevealSeconds");

    glGenVertexArrays(1, &token_vao_);
    glEnable(GL_PROGRAM_POINT_SIZE);
    return true;
}

bool Renderer::initPathPass(
                    const std::string& vert_path,
                    const std::string& frag_path)
{
    path_program_ = loadShaderProgram(vert_path, frag_path);
    if (path_program_ == 0) {
        std::cerr << "Failed to load path shader program\n";
        return false;
    }

    u_pathTokens_     = glGetUniformLocation(path_program_, "uTokens");
    u_pathViewProj_   = glGetUniformLocation(path_program_, "uViewProj");
    u_pathView_       = glGetUniformLocation(path_program_, "uView");
    u_pathTileRect_   = glGetUniformLocation(path_program_, "uTileRect");
    u_pathGlobalSize_ = glGetUniformLocation(path_program_, "uGlobalSize");
    u_pathThick_      = glGetUniformLocation(path_program_, "uPathThick");
    u_pathThin_       = glGetUniformLocation(path_program_, "uPathThin");
    u_pathCurvature_  = glGetUniformLocation(path_program_, "uPathCurvature");
    u_pathOpacity_    = glGetUniformLocation(path_program_, "uPathOpacity");
    u_pathHead_       = glGetUniformLocation(path_program_, "uPathHead");
    u_pathFade_       = glGetUniformLocation(path_program_, "uPathFade");
    u_pathSceneZoom_  = glGetUniformLocation(path_program_, "uSceneZoom");
    u_pathScenePan_   = glGetUniformLocation(path_program_, "uScenePan");
    u_pathTime_       = glGetUniformLocation(path_program_, "uTime");
    u_pathReveal_     = glGetUniformLocation(path_program_, "uRevealSeconds");
    u_pathEdges_      = glGetUniformLocation(path_program_, "uEdges");

    glGenVertexArrays(1, &path_vao_);
    return true;
}

static bool create_color_target(GLuint& fbo, GLuint& tex, int w, int h) {
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, w, h, 0,
                 GL_RGBA, GL_FLOAT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                           GL_TEXTURE_2D, tex, 0);

    const GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glBindTexture(GL_TEXTURE_2D, 0);

    if (status != GL_FRAMEBUFFER_COMPLETE) {
        std::cerr << "Framebuffer incomplete: 0x"
                  << std::hex << status << std::dec << '\n';
        glDeleteFramebuffers(1, &fbo);
        glDeleteTextures(1, &tex);
        fbo = tex = 0;
        return false;
    }
    return true;
}

bool Renderer::initPostProcess(const std::string& vert_path,
                               const std::string& frag_path,
                               const std::string& feedback_frag_path,
                               int tile_w, int tile_h, int margin,
                               int window_w, int window_h)
{
    post_program_     = loadShaderProgram(vert_path, frag_path);
    feedback_program_ = loadShaderProgram(vert_path, feedback_frag_path);
    if (post_program_ == 0 || feedback_program_ == 0) {
        std::cerr << "Failed to load post-process shader program\n";
        return false;
    }

    post_margin_ = margin;
    scene_w_     = tile_w + 2 * margin;
    scene_h_     = tile_h + 2 * margin;
    window_w_    = window_w;
    window_h_    = window_h;

    u_postScene_        = glGetUniformLocation(post_program_, "uScene");
    u_postSampleOrigin_ = glGetUniformLocation(post_program_, "uSampleOrigin");
    u_postSampleScale_  = glGetUniformLocation(post_program_, "uSampleScale");
    u_postTexel_        = glGetUniformLocation(post_program_, "uTexel");
    u_postGlobalSize_   = glGetUniformLocation(post_program_, "uGlobalSize");
    u_postTileOffset_   = glGetUniformLocation(post_program_, "uTileOffset");
    u_postTileSize_     = glGetUniformLocation(post_program_, "uTileSize");
    u_postBlur_         = glGetUniformLocation(post_program_, "uBlurRadius");
    u_postChroma_       = glGetUniformLocation(post_program_, "uChroma");

    u_feedbackScene_    = glGetUniformLocation(feedback_program_, "uScene");
    u_feedbackHistory_  = glGetUniformLocation(feedback_program_, "uHistory");
    u_feedbackDecay_    = glGetUniformLocation(feedback_program_, "uDecay");

    if (!create_color_target(scene_fbo_, scene_tex_, scene_w_, scene_h_)) return false;
    for (int i = 0; i < 2; ++i) {
        if (!create_color_target(history_fbo_[i], history_tex_[i], scene_w_, scene_h_)) {
            return false;
        }
    }

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    for (int i = 0; i < 2; ++i) {
        glBindFramebuffer(GL_FRAMEBUFFER, history_fbo_[i]);
        glClear(GL_COLOR_BUFFER_BIT);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    history_index_ = 0;
    return true;
}

bool Renderer::initBoundsPass(const std::string& vert_path, const std::string& frag_path) {
    bounds_program_ = loadShaderProgram(vert_path, frag_path);
    if (bounds_program_ == 0) {
        std::cerr << "Failed to load bounds shader program\n";
        return false;
    }

    u_boundsViewProj_ = glGetUniformLocation(bounds_program_, "uViewProj");
    u_boundsTileRect_ = glGetUniformLocation(bounds_program_, "uTileRect");
    u_boundsColor_    = glGetUniformLocation(bounds_program_, "uBoundsColor");
    u_boundsSceneZoom_ = glGetUniformLocation(bounds_program_, "uSceneZoom");
    u_boundsScenePan_  = glGetUniformLocation(bounds_program_, "uScenePan");

    const float corners[8][3] = {
        { -1.0f, -1.0f, -1.0f }, {  1.0f, -1.0f, -1.0f },
        {  1.0f,  1.0f, -1.0f }, { -1.0f,  1.0f, -1.0f },
        { -1.0f, -1.0f,  1.0f }, {  1.0f, -1.0f,  1.0f },
        {  1.0f,  1.0f,  1.0f }, { -1.0f,  1.0f,  1.0f },
    };
    const int edges[12][2] = {
        { 0, 1 }, { 1, 2 }, { 2, 3 }, { 3, 0 },
        { 4, 5 }, { 5, 6 }, { 6, 7 }, { 7, 4 },
        { 0, 4 }, { 1, 5 }, { 2, 6 }, { 3, 7 },
    };

    std::vector<float> verts;
    verts.reserve(12 * 2 * 3);
    for (const auto& e : edges) {
        for (int end = 0; end < 2; ++end) {
            const float* c = corners[e[end]];
            verts.push_back(c[0]);
            verts.push_back(c[1]);
            verts.push_back(c[2]);
        }
    }

    glGenVertexArrays(1, &bounds_vao_);
    glGenBuffers(1, &bounds_vbo_);
    glBindVertexArray(bounds_vao_);
    glBindBuffer(GL_ARRAY_BUFFER, bounds_vbo_);
    glBufferData(GL_ARRAY_BUFFER,
                 (GLsizeiptr)(verts.size() * sizeof(float)),
                 verts.data(), GL_STATIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    return true;
}

void Renderer::renderPath(const TileInfo& tile, float time_seconds) {
    if (path_program_ == 0 || edge_count_ <= 0) return;

    glUseProgram(path_program_);
    glUniformMatrix4fv(u_pathViewProj_, 1, GL_FALSE, viewProj_);
    glUniformMatrix4fv(u_pathView_,     1, GL_FALSE, view_);
    float path_rect[4];
    tile_rect(tile, path_rect);
    glUniform4f(u_pathTileRect_, path_rect[0], path_rect[1], path_rect[2], path_rect[3]);
    glUniform2f(u_pathGlobalSize_,(float)tile.global_width, (float)tile.global_height);
    glUniform1f(u_pathThick_,      params_.path_thick);
    glUniform1f(u_pathThin_,       params_.path_thin);
    glUniform1f(u_pathCurvature_,  params_.path_curvature);
    glUniform1f(u_pathOpacity_,    params_.path_opacity);
    glUniform1f(u_pathHead_,       params_.path_head);
    glUniform1f(u_pathFade_,       params_.path_fade);
    glUniform1f(u_pathSceneZoom_,  params_.scene_zoom);
    glUniform2f(u_pathScenePan_,   params_.scene_pan_x, params_.scene_pan_y);
    glUniform1f(u_pathTime_,       time_seconds);
    glUniform1f(u_pathReveal_,     params_.reveal_seconds);

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_BUFFER, token_texture_);
    glUniform1i(u_pathTokens_, 0);

    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_BUFFER, edge_texture_);
    glUniform1i(u_pathEdges_, 1);

    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE);

    glBindVertexArray(path_vao_);
    glDrawArraysInstanced(GL_TRIANGLES, 0, 6, edge_count_ * kPathSegments);
    glBindVertexArray(0);

    glDisable(GL_BLEND);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_BUFFER, 0);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_BUFFER, 0);
    glUseProgram(0);
}

void Renderer::uploadTokens(const std::vector<float>& rgba) {
    if (rgba.empty()) {
        token_count_ = 0;
        return;
    }

    if (token_buffer_ == 0)  glGenBuffers(1, &token_buffer_);
    if (token_texture_ == 0) glGenTextures(1, &token_texture_);

    glBindBuffer(GL_TEXTURE_BUFFER, token_buffer_);
    glBufferData(GL_TEXTURE_BUFFER,
                 (GLsizeiptr)(rgba.size() * sizeof(float)),
                 rgba.data(), GL_STATIC_DRAW);

    glBindTexture(GL_TEXTURE_BUFFER, token_texture_);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA32F, token_buffer_);

    glBindTexture(GL_TEXTURE_BUFFER, 0);
    glBindBuffer(GL_TEXTURE_BUFFER, 0);

    token_count_ = (GLsizei)(rgba.size() / 4);
}

void Renderer::uploadEdges(const std::vector<uint32_t>& edges) {
    edge_count_ = (GLsizei)(edges.size() / 2);
    if (edge_count_ <= 0) return;

    if (edge_buffer_ == 0)  glGenBuffers(1, &edge_buffer_);
    if (edge_texture_ == 0) glGenTextures(1, &edge_texture_);

    glBindBuffer(GL_TEXTURE_BUFFER, edge_buffer_);
    glBufferData(GL_TEXTURE_BUFFER,
                 (GLsizeiptr)(edges.size() * sizeof(uint32_t)),
                 edges.data(), GL_STATIC_DRAW);

    glBindTexture(GL_TEXTURE_BUFFER, edge_texture_);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RG32UI, edge_buffer_);

    glBindTexture(GL_TEXTURE_BUFFER, 0);
    glBindBuffer(GL_TEXTURE_BUFFER, 0);
}

void Renderer::renderTokens(const TileInfo& tile, float time_seconds) {
    if (token_program_ == 0 || token_count_ <= 0) return;

    glUseProgram(token_program_);
    glUniformMatrix4fv(u_tokenViewProj_, 1, GL_FALSE, viewProj_);
    glUniformMatrix4fv(u_tokenView_,     1, GL_FALSE, view_);
    float token_rect[4];
    tile_rect(tile, token_rect);
    glUniform4f(u_tokenTileRect_, token_rect[0], token_rect[1], token_rect[2], token_rect[3]);
    glUniform1f(u_tokenPointSize_, params_.point_size);
    glUniform1f(u_tokenOpacity_,   params_.token_opacity);
    glUniform1f(u_tokenSceneZoom_, params_.scene_zoom);
    glUniform2f(u_tokenScenePan_,  params_.scene_pan_x, params_.scene_pan_y);
    glUniform1f(u_tokenTime_,      time_seconds);
    glUniform1f(u_tokenReveal_,    params_.reveal_seconds);

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_BUFFER, token_texture_);
    glUniform1i(u_tokens_, 0);

    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE);

    glBindVertexArray(token_vao_);
    glDrawArrays(GL_POINTS, 0, token_count_);
    glBindVertexArray(0);

    glDisable(GL_BLEND);
    glBindTexture(GL_TEXTURE_BUFFER, 0);
    glUseProgram(0);
}

void Renderer::setRevealSeconds(float seconds) {
    reveal_seconds_ = seconds;
    params_.reveal_seconds = seconds;
}

void Renderer::setParams(const VizParams& params) {
    params_ = params;
    reveal_seconds_ = params.reveal_seconds;
}

void Renderer::clearHistory() {
    if (history_fbo_[0] == 0) return;
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    for (int i = 0; i < 2; ++i) {
        glBindFramebuffer(GL_FRAMEBUFFER, history_fbo_[i]);
        glClear(GL_COLOR_BUFFER_BIT);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    history_index_ = 0;
}

void Renderer::renderScene(const TileInfo& tile, float time_seconds) {
    if (scene_fbo_ == 0 || post_program_ == 0 || feedback_program_ == 0 ||
        history_fbo_[0] == 0 || history_fbo_[1] == 0) {
        renderPath(tile, time_seconds);
        renderTokens(tile, time_seconds);
        return;
    }

    // render the additive layer into the overscanned scene target (black background)
    TileInfo et = tile;
    et.offset_x   -= post_margin_;
    et.offset_y   -= post_margin_;
    et.tile_width  = scene_w_;
    et.tile_height = scene_h_;

    glBindFramebuffer(GL_FRAMEBUFFER, scene_fbo_);
    glViewport(0, 0, scene_w_, scene_h_);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    renderPath(et, time_seconds);
    renderTokens(et, time_seconds);

    // history[next] = max(scene, history[prev] * decay)
    const int prev = history_index_;
    const int next = 1 - prev;

    glBindFramebuffer(GL_FRAMEBUFFER, history_fbo_[next]);
    glViewport(0, 0, scene_w_, scene_h_);
    glUseProgram(feedback_program_);
    glDisable(GL_BLEND);
    glUniform1i(u_feedbackScene_, 0);
    glUniform1i(u_feedbackHistory_, 1);
    glUniform1f(u_feedbackDecay_, params_.feedback_decay);

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, scene_tex_);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, history_tex_[prev]);

    glBindVertexArray(quad_vao_);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBindVertexArray(0);

    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, 0);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, 0);
    glUseProgram(0);

    history_index_ = next;

    // crop the centre tile and apply blur + chromatic aberration
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, window_w_, window_h_);

    glUseProgram(post_program_);
    glDisable(GL_BLEND);

    glUniform1i(u_postScene_, 0);
    glUniform2f(u_postSampleOrigin_, (float)post_margin_ / (float)scene_w_,
                                     (float)post_margin_ / (float)scene_h_);
    glUniform2f(u_postSampleScale_,  (float)tile.tile_width / (float)scene_w_,
                                     (float)tile.tile_height / (float)scene_h_);
    glUniform2f(u_postTexel_, 1.0f / (float)scene_w_, 1.0f / (float)scene_h_);
    glUniform2f(u_postGlobalSize_, (float)tile.global_width, (float)tile.global_height);
    glUniform2f(u_postTileOffset_, (float)tile.offset_x, (float)tile.offset_y);
    glUniform2f(u_postTileSize_,   (float)tile.tile_width, (float)tile.tile_height);
    glUniform1f(u_postBlur_,       params_.blur_radius);
    glUniform1f(u_postChroma_,     params_.chroma);

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, history_tex_[history_index_]);

    glBindVertexArray(quad_vao_);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBindVertexArray(0);

    glBindTexture(GL_TEXTURE_2D, 0);
    glUseProgram(0);
}

void Renderer::renderBounds(const TileInfo& tile) {
    if (bounds_program_ == 0 || bounds_vao_ == 0) return;

    glViewport(0, 0, window_w_, window_h_);
    glUseProgram(bounds_program_);

    glUniformMatrix4fv(u_boundsViewProj_, 1, GL_FALSE, viewProj_);
    float rect[4];
    tile_rect(tile, rect);
    glUniform4f(u_boundsTileRect_, rect[0], rect[1], rect[2], rect[3]);
    glUniform4f(u_boundsColor_, 0.10f, 1.0f, 0.30f, 0.85f);
    glUniform1f(u_boundsSceneZoom_, params_.scene_zoom);
    glUniform2f(u_boundsScenePan_,  params_.scene_pan_x, params_.scene_pan_y);

    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glLineWidth(2.0f);

    glBindVertexArray(bounds_vao_);
    glDrawArrays(GL_LINES, 0, 24);
    glBindVertexArray(0);

    glLineWidth(1.0f);
    glDisable(GL_BLEND);
    glUseProgram(0);
}

void Renderer::shutdown() {
    if (shader_program_) glDeleteProgram(shader_program_);
    if (quad_vao_)       glDeleteVertexArrays(1, &quad_vao_);
    if (quad_vbo_)       glDeleteBuffers(1, &quad_vbo_);
    if (token_program_)  glDeleteProgram(token_program_);
    if (token_vao_)      glDeleteVertexArrays(1, &token_vao_);
    if (token_buffer_)   glDeleteBuffers(1, &token_buffer_);
    if (token_texture_)  glDeleteTextures(1, &token_texture_);
    if (path_program_)   glDeleteProgram(path_program_);
    if (path_vao_)       glDeleteVertexArrays(1, &path_vao_);
    if (edge_buffer_)    glDeleteBuffers(1, &edge_buffer_);
    if (edge_texture_)   glDeleteTextures(1, &edge_texture_);
    if (bounds_program_) glDeleteProgram(bounds_program_);
    if (bounds_vao_)     glDeleteVertexArrays(1, &bounds_vao_);
    if (bounds_vbo_)     glDeleteBuffers(1, &bounds_vbo_);
    if (post_program_)   glDeleteProgram(post_program_);
    if (feedback_program_) glDeleteProgram(feedback_program_);
    if (scene_fbo_)      glDeleteFramebuffers(1, &scene_fbo_);
    if (scene_tex_)      glDeleteTextures(1, &scene_tex_);
    for (int i = 0; i < 2; ++i) {
        if (history_fbo_[i]) glDeleteFramebuffers(1, &history_fbo_[i]);
        if (history_tex_[i]) glDeleteTextures(1, &history_tex_[i]);
    }
    shader_program_ = quad_vao_ = quad_vbo_ = 0;
    token_program_  = token_vao_ = token_buffer_ = token_texture_ = 0;
    path_program_   = path_vao_ = 0;
    edge_buffer_    = edge_texture_ = 0;
    bounds_program_ = bounds_vao_ = bounds_vbo_ = 0;
    post_program_   = scene_fbo_ = scene_tex_ = feedback_program_ = 0;
    history_fbo_[0] = history_fbo_[1] = 0;
    history_tex_[0] = history_tex_[1] = 0;
    history_index_  = 0;
    edge_count_ = 0;
    token_count_ = 0;
}

void Renderer::renderFrame(const TileInfo& tile, float time_seconds) {
    glUseProgram(shader_program_);
    glUniform2f(u_tileOffset_, (float)tile.offset_x,     (float)tile.offset_y);
    glUniform2f(u_tileSize_,   (float)tile.tile_width,   (float)tile.tile_height);
    glUniform2f(u_globalSize_, (float)tile.global_width, (float)tile.global_height);
    glUniform2f(u_tileIndex_,  (float)tile.tile_col,     (float)tile.tile_row);
    glUniform2f(u_gridSize_,   (float)tile.grid_cols,    (float)tile.grid_rows);
    glUniform1f(u_time_,       time_seconds);            // <-- new
    glBindVertexArray(quad_vao_);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBindVertexArray(0);
    glUseProgram(0);

    if (GLenum err = glGetError(); err != GL_NO_ERROR) {
        std::cerr << "GL error after draw: " << err << '\n';
    }
}
