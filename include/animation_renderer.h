#pragma once
#include "camera_path.h"
#include "video_exporter.h"
#include "irradiance_renderer.h"
#include <memory>
#include <functional>
#include <atomic>

class AnimationRenderer {
public:
    AnimationRenderer();
    ~AnimationRenderer();

    void setCameraPath(std::shared_ptr<CameraPath> path);
    void setRenderer(std::shared_ptr<IrradianceRenderer> renderer);
    void setVideoExporter(std::shared_ptr<VideoExporter> exporter);

    void setOutputResolution(int width, int height);
    void setFPS(int fps);

    bool renderAnimation();
    void pause();
    void resume();
    void stop();

    bool isRendering() const { return rendering_; }
    bool isPaused() const { return paused_; }
    float getProgress() const;

    void setFrameCallback(std::function<void(int, float, const std::vector<uint8_t>&)> cb) {
        frame_cb_ = cb;
    }
    void setProgressCallback(std::function<void(float)> cb) {
        progress_cb_ = cb;
    }

private:
    bool createFBO();
    void destroyFBO();
    bool readPixels(std::vector<uint8_t>& out_data);

    std::shared_ptr<CameraPath> camera_path_;
    std::shared_ptr<IrradianceRenderer> renderer_;
    std::shared_ptr<VideoExporter> exporter_;

    int output_width_ = 1920;
    int output_height_ = 1080;
    int fps_ = 30;

    unsigned int fbo_ = 0;
    unsigned int color_texture_ = 0;
    unsigned int depth_rbo_ = 0;

    std::atomic<bool> rendering_{false};
    std::atomic<bool> paused_{false};
    std::atomic<bool> stop_requested_{false};
    int current_frame_ = 0;
    int total_frames_ = 0;

    std::function<void(int, float, const std::vector<uint8_t>&)> frame_cb_;
    std::function<void(float)> progress_cb_;
};
