#include "animation_renderer.h"
#include <iostream>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <GL/glew.h>

AnimationRenderer::AnimationRenderer() = default;

AnimationRenderer::~AnimationRenderer() {
    destroyFBO();
}

void AnimationRenderer::setCameraPath(std::shared_ptr<CameraPath> path) {
    camera_path_ = path;
}

void AnimationRenderer::setRenderer(std::shared_ptr<IrradianceRenderer> renderer) {
    renderer_ = renderer;
}

void AnimationRenderer::setVideoExporter(std::shared_ptr<VideoExporter> exporter) {
    exporter_ = exporter;
}

void AnimationRenderer::setOutputResolution(int width, int height) {
    output_width_ = width;
    output_height_ = height;
}

void AnimationRenderer::setFPS(int fps) {
    fps_ = fps;
}

bool AnimationRenderer::createFBO() {
    glGenFramebuffers(1, &fbo_);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo_);

    glGenTextures(1, &color_texture_);
    glBindTexture(GL_TEXTURE_2D, color_texture_);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, output_width_, output_height_,
                 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                           GL_TEXTURE_2D, color_texture_, 0);

    glGenRenderbuffers(1, &depth_rbo_);
    glBindRenderbuffer(GL_RENDERBUFFER, depth_rbo_);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24,
                          output_width_, output_height_);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                              GL_RENDERBUFFER, depth_rbo_);

    GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (status != GL_FRAMEBUFFER_COMPLETE) {
        std::cerr << "FBO incomplete: 0x" << std::hex << status << std::endl;
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        return false;
    }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    return true;
}

void AnimationRenderer::destroyFBO() {
    if (color_texture_) {
        glDeleteTextures(1, &color_texture_);
        color_texture_ = 0;
    }
    if (depth_rbo_) {
        glDeleteRenderbuffers(1, &depth_rbo_);
        depth_rbo_ = 0;
    }
    if (fbo_) {
        glDeleteFramebuffers(1, &fbo_);
        fbo_ = 0;
    }
}

bool AnimationRenderer::readPixels(std::vector<uint8_t>& out_data) {
    out_data.resize(static_cast<size_t>(output_width_) * output_height_ * 4);
    glReadPixels(0, 0, output_width_, output_height_,
                 GL_RGBA, GL_UNSIGNED_BYTE, out_data.data());

    for (int y = 0; y < output_height_ / 2; ++y) {
        int row_size = output_width_ * 4;
        int top_offset = y * row_size;
        int bottom_offset = (output_height_ - 1 - y) * row_size;
        for (int x = 0; x < row_size; ++x) {
            std::swap(out_data[top_offset + x], out_data[bottom_offset + x]);
        }
    }

    return true;
}

bool AnimationRenderer::renderAnimation() {
    if (!camera_path_ || !renderer_) {
        std::cerr << "Camera path or renderer not set" << std::endl;
        return false;
    }

    if (camera_path_->getWaypointCount() < 2) {
        std::cerr << "Need at least 2 waypoints for animation" << std::endl;
        return false;
    }

    float duration = camera_path_->getDuration();
    if (duration <= 0.0f) {
        std::cerr << "Camera path duration is zero" << std::endl;
        return false;
    }

    total_frames_ = static_cast<int>(std::ceil(duration * fps_));
    current_frame_ = 0;

    if (!createFBO()) {
        std::cerr << "Failed to create FBO for animation rendering" << std::endl;
        return false;
    }

    if (exporter_) {
        VideoExportParams params = exporter_->getParams();
        params.width = output_width_;
        params.height = output_height_;
        params.fps = fps_;
        exporter_->setParams(params);
        if (!exporter_->startExport()) {
            std::cerr << "Failed to start video export" << std::endl;
            destroyFBO();
            return false;
        }
    }

    rendering_ = true;
    paused_ = false;
    stop_requested_ = false;

    glBindFramebuffer(GL_FRAMEBUFFER, fbo_);
    glViewport(0, 0, output_width_, output_height_);

    float dt = 1.0f / fps_;

    for (int frame = 0; frame < total_frames_; ++frame) {
        while (paused_ && !stop_requested_) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }

        if (stop_requested_) {
            std::cout << "Animation rendering stopped at frame " << frame << std::endl;
            break;
        }

        float t = frame * dt;
        InterpolatedCamera cam = camera_path_->getCameraAtTime(t);

        renderer_->setCameraPosition(cam.position);

        glm::mat4 view = glm::lookAt(cam.position, cam.target, cam.up);
        glm::mat4 proj = glm::perspective(
            glm::radians(cam.fov),
            static_cast<float>(output_width_) / output_height_,
            0.1f, 1000.0f
        );

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        renderer_->render(view, proj);

        std::vector<uint8_t> pixel_data;
        if (!readPixels(pixel_data)) {
            std::cerr << "Failed to read pixels at frame " << frame << std::endl;
            continue;
        }

        if (exporter_) {
            if (!exporter_->addFrame(pixel_data)) {
                std::cerr << "Failed to add frame " << frame << " to exporter" << std::endl;
            }
        }

        if (frame_cb_) {
            float progress = static_cast<float>(frame) / total_frames_;
            frame_cb_(frame, progress, pixel_data);
        }

        current_frame_ = frame + 1;

        if (progress_cb_) {
            progress_cb_(getProgress());
        }

        if (frame % fps_ == 0) {
            std::cout << "Rendered " << frame << " / " << total_frames_
                      << " frames (" << (frame * 100 / total_frames_) << "%)" << std::endl;
        }
    }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    if (exporter_) {
        exporter_->finishExport();
    }

    rendering_ = false;
    std::cout << "Animation rendering complete: " << current_frame_ << " frames" << std::endl;
    return true;
}

void AnimationRenderer::pause() {
    if (rendering_) {
        paused_ = true;
        std::cout << "Animation rendering paused" << std::endl;
    }
}

void AnimationRenderer::resume() {
    if (rendering_ && paused_) {
        paused_ = false;
        std::cout << "Animation rendering resumed" << std::endl;
    }
}

void AnimationRenderer::stop() {
    if (rendering_) {
        stop_requested_ = true;
        paused_ = false;
        std::cout << "Animation rendering stop requested" << std::endl;
    }
}

float AnimationRenderer::getProgress() const {
    if (total_frames_ <= 0) return 0.0f;
    return static_cast<float>(current_frame_) / static_cast<float>(total_frames_);
}
