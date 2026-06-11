#pragma once
#include "spherical_harmonics.h"
#include <string>
#include <memory>
#include <functional>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <queue>
#include <nghttp2/nghttp2.h>

class HTTP2Server {
public:
    HTTP2Server(int port = 8443);
    ~HTTP2Server();

    void start();
    void stop();

    void setSHVolume(std::shared_ptr<SHVolumeGrid> grid) { sh_grid_ = grid; }
    void setProgressCallback(std::function<void(float)> cb) { progress_cb_ = cb; }
    void setHeartbeatInterval(int seconds) { heartbeat_interval_ = seconds; }
    void setConnectionTimeout(int seconds) { connection_timeout_ = seconds; }

    void pushSHChunk(const std::vector<uint8_t>& data, bool is_final);

private:
    struct StreamState {
        int32_t stream_id;
        bool headers_sent;
        bool done;
        size_t total_sent;
        std::queue<std::vector<uint8_t>> chunk_queue;
        std::mutex mtx;
    };

    struct ClientCtx;

    static int on_begin_headers_callback(nghttp2_session* session,
                                          const nghttp2_frame* frame,
                                          void* user_data);
    
    static int on_header_callback(nghttp2_session* session,
                                   const nghttp2_frame* frame,
                                   const uint8_t* name, size_t namelen,
                                   const uint8_t* value, size_t valuelen,
                                   uint8_t flags, void* user_data);
    
    static int on_data_chunk_recv_callback(nghttp2_session* session,
                                           uint8_t flags, int32_t stream_id,
                                           const uint8_t* data, size_t len,
                                           void* user_data);
    
    static int on_stream_close_callback(nghttp2_session* session,
                                         int32_t stream_id,
                                         uint32_t error_code,
                                         void* user_data);

    static ssize_t send_callback(nghttp2_session* session,
                                  const uint8_t* data, size_t length,
                                  int flags, nghttp2_data_provider* data_prd,
                                  void* user_data);

    static int on_frame_recv_callback(nghttp2_session* session,
                                       const nghttp2_frame* frame,
                                       void* user_data);

    void acceptConnections();
    void handleClient(int client_fd);
    void sendSHResponse(int32_t stream_id, nghttp2_session* session);
    void sendPingFrame(nghttp2_session* session);
    bool setupSocketKeepAlive(net::SockFd fd);

    int port_;
    bool running_;
    int server_fd_;
    std::thread accept_thread_;
    
    std::shared_ptr<SHVolumeGrid> sh_grid_;
    std::function<void(float)> progress_cb_;
    
    std::mutex session_mutex_;
    nghttp2_session* session_;
    
    std::vector<std::unique_ptr<StreamState>> streams_;

    int heartbeat_interval_;
    int connection_timeout_;
};
