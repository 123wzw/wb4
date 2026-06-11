#include "video_exporter.h"
#include <iostream>
#include <sstream>
#include <cmath>

#ifdef _WIN32
#include <windows.h>
#else
#include <cstdio>
#endif

VideoExporter::VideoExporter() = default;

VideoExporter::~VideoExporter() {
    if (exporting_) {
        finishExport();
    }
}

void VideoExporter::setParams(const VideoExportParams& params) {
    params_ = params;
}

std::string VideoExporter::buildFFmpegCommand() const {
    std::ostringstream cmd;
    cmd << "ffmpeg -y -f rawvideo -pix_fmt rgba"
        << " -s " << params_.width << "x" << params_.height
        << " -r " << params_.fps
        << " -i -"
        << " -c:v " << params_.codec
        << " -pix_fmt " << params_.pixel_format;

    if (params_.bitrate > 0) {
        cmd << " -b:v " << params_.bitrate;
    } else {
        cmd << " -crf " << params_.crf;
    }

    if (params_.codec == "libx264" || params_.codec == "libx265") {
        cmd << " -preset medium";
    }

    cmd << " " << params_.output_path;

    return cmd.str();
}

bool VideoExporter::launchFFmpeg() {
    std::string cmd = buildFFmpegCommand();
    std::cout << "Launching FFmpeg: " << cmd << std::endl;

#ifdef _WIN32
    SECURITY_ATTRIBUTES sa;
    sa.nLength = sizeof(SECURITY_ATTRIBUTES);
    sa.bInheritHandle = TRUE;
    sa.lpSecurityDescriptor = nullptr;

    HANDLE hChildStdinWrite = nullptr;
    if (!CreatePipe(&stdin_pipe_, &hChildStdinWrite, &sa, 0)) {
        std::cerr << "Failed to create stdin pipe" << std::endl;
        return false;
    }

    if (!SetHandleInformation(stdin_pipe_, HANDLE_FLAG_INHERIT, 0)) {
        std::cerr << "Failed to set handle information on stdin pipe" << std::endl;
        CloseHandle(hChildStdinWrite);
        return false;
    }

    STARTUPINFOA si;
    PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si));
    si.cb = sizeof(si);
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    si.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    si.hStdInput = hChildStdinWrite;
    si.dwFlags |= STARTF_USESTDHANDLES;

    ZeroMemory(&pi, sizeof(pi));

    std::string cmd_line = cmd;
    char* cmd_buf = new char[cmd_line.size() + 1];
    strcpy(cmd_buf, cmd_line.c_str());

    BOOL success = CreateProcessA(
        nullptr,
        cmd_buf,
        nullptr,
        nullptr,
        TRUE,
        CREATE_NO_WINDOW,
        nullptr,
        nullptr,
        &si,
        &pi
    );

    delete[] cmd_buf;
    CloseHandle(hChildStdinWrite);

    if (!success) {
        std::cerr << "Failed to launch FFmpeg process" << std::endl;
        CloseHandle(stdin_pipe_);
        stdin_pipe_ = nullptr;
        return false;
    }

    process_handle_ = pi.hProcess;
    CloseHandle(pi.hThread);

    return true;
#else
    ffmpeg_pipe_ = popen(cmd.c_str(), "w");
    if (!ffmpeg_pipe_) {
        std::cerr << "Failed to launch FFmpeg via popen" << std::endl;
        return false;
    }
    return true;
#endif
}

void VideoExporter::closeFFmpeg() {
#ifdef _WIN32
    if (stdin_pipe_) {
        CloseHandle(stdin_pipe_);
        stdin_pipe_ = nullptr;
    }
    if (process_handle_) {
        WaitForSingleObject(process_handle_, 30000);
        CloseHandle(process_handle_);
        process_handle_ = nullptr;
    }
#else
    if (ffmpeg_pipe_) {
        pclose(ffmpeg_pipe_);
        ffmpeg_pipe_ = nullptr;
    }
#endif
}

bool VideoExporter::startExport() {
    if (exporting_) {
        std::cerr << "Export already in progress" << std::endl;
        return false;
    }

    if (params_.output_path.empty()) {
        std::cerr << "Output path not set" << std::endl;
        return false;
    }

    if (params_.width <= 0 || params_.height <= 0 || params_.fps <= 0) {
        std::cerr << "Invalid export parameters" << std::endl;
        return false;
    }

    if (!launchFFmpeg()) {
        return false;
    }

    exporting_ = true;
    frames_written_ = 0;
    std::cout << "Video export started: " << params_.width << "x" << params_.height
              << " @ " << params_.fps << "fps" << std::endl;
    return true;
}

bool VideoExporter::addFrame(const std::vector<uint8_t>& rgba_data) {
    if (!exporting_) return false;

    size_t expected_size = static_cast<size_t>(params_.width) * params_.height * 4;
    if (rgba_data.size() != expected_size) {
        std::cerr << "Frame data size mismatch: expected " << expected_size
                  << ", got " << rgba_data.size() << std::endl;
        return false;
    }

#ifdef _WIN32
    DWORD bytes_written = 0;
    BOOL success = WriteFile(
        stdin_pipe_,
        rgba_data.data(),
        static_cast<DWORD>(rgba_data.size()),
        &bytes_written,
        nullptr
    );
    if (!success || bytes_written != rgba_data.size()) {
        std::cerr << "Failed to write frame data to FFmpeg pipe" << std::endl;
        return false;
    }
#else
    size_t written = fwrite(rgba_data.data(), 1, rgba_data.size(), ffmpeg_pipe_);
    if (written != rgba_data.size()) {
        std::cerr << "Failed to write frame data to FFmpeg pipe" << std::endl;
        return false;
    }
#endif

    frames_written_++;

    if (progress_cb_) {
        progress_cb_(getProgress());
    }

    return true;
}

bool VideoExporter::finishExport() {
    if (!exporting_) return false;

    closeFFmpeg();
    exporting_ = false;

    std::cout << "Video export finished: " << frames_written_ << " frames written to "
              << params_.output_path << std::endl;
    return true;
}

float VideoExporter::getProgress() const {
    if (total_frames_ <= 0) return 0.0f;
    return static_cast<float>(frames_written_) / static_cast<float>(total_frames_);
}
