#pragma once
#include <string>
#include <vector>
#include <cstdint>
#include <functional>

struct VideoExportParams {
    int width = 1920;
    int height = 1080;
    int fps = 30;
    std::string codec = "libx264";
    int crf = 18;
    int64_t bitrate = 0;
    std::string output_path = "output.mp4";
    std::string pixel_format = "yuv420p";
};

class VideoExporter {
public:
    VideoExporter();
    ~VideoExporter();

    void setParams(const VideoExportParams& params);
    const VideoExportParams& getParams() const { return params_; }

    bool startExport();
    bool addFrame(const std::vector<uint8_t>& rgba_data);
    bool finishExport();

    float getProgress() const;
    int getFrameCount() const { return frames_written_; }

    bool isExporting() const { return exporting_; }

    void setProgressCallback(std::function<void(float)> cb) { progress_cb_ = cb; }

private:
    bool launchFFmpeg();
    void closeFFmpeg();

    std::string buildFFmpegCommand() const;

    VideoExportParams params_;
    bool exporting_ = false;
    int frames_written_ = 0;
    int total_frames_ = 0;

#ifdef _WIN32
    void* process_handle_ = nullptr;
    void* stdin_pipe_ = nullptr;
#else
    FILE* ffmpeg_pipe_ = nullptr;
#endif

    std::function<void(float)> progress_cb_;
};
