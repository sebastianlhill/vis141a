#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include <glad/glad.h>

struct VizParams {
    float point_size      = 0.0f;
    float token_opacity   = 1.0f;
    float path_thick      = 7.0f;
    float path_thin       = 2.0f;
    float path_curvature  = 0.18f;
    float path_opacity    = 0.8f;
    float path_head       = 0.5f;
    float path_fade       = 0.0f;
    float reveal_seconds  = 2.0f;
    float feedback_decay  = 0.94f;
    float blur_radius     = 2.0f;
    float chroma          = 6.0f;
    float scene_zoom      = 1.0f;
    float scene_pan_x     = 0.0f;
    float scene_pan_y     = 0.0f;
    int   show_bounds     = 1;
};

struct TileInfo {
    int tile_width     = 0;
    int tile_height    = 0;
    int offset_x       = 0;   // offset of this tile in the global image
    int offset_y       = 0;
    int global_width   = 0;   // dimensions of the full tiled image
    int global_height  = 0;
    int tile_col       = 0;
    int tile_row       = 0;
    int grid_cols      = 0;
    int grid_rows      = 0;
};

class Renderer {
public:
    Renderer() = default;
    ~Renderer();

    Renderer(const Renderer&)            = delete;
    Renderer& operator=(const Renderer&) = delete;

    // Requires an active GL context. Loads shaders from the given paths.
    bool init(const std::string& vert_path, const std::string& frag_path);
    bool initTokenPass(const std::string& vert_path, const std::string& frag_path);
    bool initPathPass(const std::string& vert_path, const std::string& frag_path);
    bool initBoundsPass(const std::string& vert_path, const std::string& frag_path);
    bool initPostProcess(const std::string& vert_path, const std::string& frag_path,
                         const std::string& feedback_frag_path,
                         int tile_w, int tile_h, int margin,
                         int window_w, int window_h);

    // Builds the shared 3D camera for the current frame.
    void setCamera(float time_seconds, float aspect);

    // One vec4 per token: xy = global pixel position, z/w = shader parameters.
    void uploadTokens(const std::vector<float>& rgba);
    void uploadEdges(const std::vector<uint32_t>& edges);   // pairs of token indices
    void renderPath(const TileInfo& tile, float time_seconds);
    void renderTokens(const TileInfo& tile, float time_seconds);
    void renderScene(const TileInfo& tile, float time_seconds);
    void renderBounds(const TileInfo& tile);
    void setRevealSeconds(float seconds);
    void setParams(const VizParams& params);
    void clearHistory();

    // Must be called while the GL context is still alive.
    void shutdown();

    void renderFrame(const TileInfo& tile, float time_seconds);

private:
    GLuint shader_program_ = 0;
    GLuint quad_vao_       = 0;
    GLuint quad_vbo_       = 0;

    GLuint token_program_  = 0;
    GLuint token_vao_      = 0;
    GLuint token_buffer_   = 0;
    GLuint token_texture_  = 0;
    GLsizei token_count_   = 0;

    GLuint path_program_   = 0;
    GLuint path_vao_       = 0;
    GLuint edge_buffer_    = 0;
    GLuint edge_texture_   = 0;
    GLsizei edge_count_    = 0;

    GLuint bounds_program_ = 0;
    GLuint bounds_vao_     = 0;
    GLuint bounds_vbo_     = 0;

    GLuint post_program_   = 0;
    GLuint scene_fbo_      = 0;
    GLuint scene_tex_      = 0;
    GLuint feedback_program_ = 0;
    GLuint history_fbo_[2] = { 0, 0 };
    GLuint history_tex_[2] = { 0, 0 };
    int    history_index_  = 0;
    int    post_margin_    = 0;
    int    scene_w_        = 0;
    int    scene_h_        = 0;
    int    window_w_       = 0;
    int    window_h_       = 0;

    GLint u_tokens_          = -1;
    GLint u_tokenViewProj_   = -1;
    GLint u_tokenView_       = -1;
    GLint u_tokenTileRect_   = -1;
    GLint u_tokenPointSize_  = -1;
    GLint u_tokenOpacity_    = -1;
    GLint u_tokenSceneZoom_  = -1;
    GLint u_tokenScenePan_   = -1;
    GLint u_tokenTime_       = -1;
    GLint u_tokenReveal_     = -1;

    GLint u_pathTokens_      = -1;
    GLint u_pathViewProj_    = -1;
    GLint u_pathView_        = -1;
    GLint u_pathTileRect_    = -1;
    GLint u_pathGlobalSize_  = -1;
    GLint u_pathThick_       = -1;
    GLint u_pathThin_        = -1;
    GLint u_pathCurvature_   = -1;
    GLint u_pathOpacity_     = -1;
    GLint u_pathHead_        = -1;
    GLint u_pathFade_        = -1;
    GLint u_pathSceneZoom_   = -1;
    GLint u_pathScenePan_    = -1;
    GLint u_pathTime_        = -1;
    GLint u_pathReveal_      = -1;
    GLint u_pathEdges_       = -1;

    GLint u_boundsViewProj_  = -1;
    GLint u_boundsTileRect_  = -1;
    GLint u_boundsColor_     = -1;
    GLint u_boundsSceneZoom_ = -1;
    GLint u_boundsScenePan_  = -1;

    GLint u_postScene_        = -1;
    GLint u_postSampleOrigin_ = -1;
    GLint u_postSampleScale_  = -1;
    GLint u_postTexel_        = -1;
    GLint u_postGlobalSize_   = -1;
    GLint u_postTileOffset_   = -1;
    GLint u_postTileSize_     = -1;
    GLint u_postBlur_         = -1;
    GLint u_postChroma_       = -1;

    GLint u_feedbackScene_    = -1;
    GLint u_feedbackHistory_  = -1;
    GLint u_feedbackDecay_    = -1;

    float view_[16]     = {};
    float viewProj_[16] = {};
    float reveal_seconds_ = 20.0f;
    VizParams params_;

    GLint u_tileOffset_ = -1;
    GLint u_tileSize_   = -1;
    GLint u_globalSize_ = -1;
    GLint u_tileIndex_  = -1;
    GLint u_gridSize_   = -1;

    GLint u_time_ = glGetUniformLocation(shader_program_, "u_time");
};
