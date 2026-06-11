#include "http2_server.h"
#include "net_utils.h"
#include "sh_export.h"
#include <iostream>
#include <cstring>
#include <openssl/ssl.h>
#include <openssl/err.h>
#include <sstream>
#include <fstream>
#include <map>
#include <chrono>
#include <thread>

#ifdef _WIN32
#include <winsock2.h>
#include <mstcpip.h>
#else
#include <sys/socket.h>
#include <netinet/tcp.h>
#include <sys/select.h>
#endif

namespace {

struct ClientCtx {
    net::SockFd sock;
    SSL* ssl;
    HTTP2Server* server;
    nghttp2_session* session;
    bool got_ping_ack;

    struct StreamCtx {
        int32_t stream_id;
        std::string method;
        std::string path;
        std::map<std::string, std::string> headers;
        bool headers_complete;

        size_t sh_send_offset;
        std::vector<uint8_t> sh_header_buffer;
        size_t voxel_index;

        bool is_upload;
        std::string upload_filename;
        std::ofstream upload_file;
        size_t upload_received;
        size_t content_length;
    };

    std::map<int32_t, std::unique_ptr<StreamCtx>> streams;
};

ssize_t sh_data_read_callback(nghttp2_session* session, int32_t stream_id,
                               uint8_t* buf, size_t length, uint32_t* data_flags,
                               nghttp2_data_provider* data_prd, void* user_data);

void send_error_response(nghttp2_session* session, int32_t stream_id,
                         int status_code, const std::string& message) {
    std::string status_str = std::to_string(status_code);
    std::string content_length = std::to_string(message.size());

    nghttp2_nv hdrs[] = {
        {
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(":status")),
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(status_str.c_str())),
            sizeof(":status") - 1,
            status_str.size(),
            NGHTTP2_NV_FLAG_NO_COPY_NAME
        },
        {
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>("content-type")),
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>("text/plain")),
            sizeof("content-type") - 1,
            sizeof("text/plain") - 1,
            NGHTTP2_NV_FLAG_NO_COPY_NAME
        },
        {
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>("content-length")),
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(content_length.c_str())),
            sizeof("content-length") - 1,
            content_length.size(),
            NGHTTP2_NV_FLAG_NO_COPY_NAME
        }
    };

    auto* resp_data = new std::vector<uint8_t>(message.begin(), message.end());
    nghttp2_data_provider data_prd{};
    data_prd.source.ptr = resp_data;
    data_prd.read_callback = [](nghttp2_session* session, int32_t stream_id,
                                uint8_t* buf, size_t length, uint32_t* data_flags,
                                nghttp2_data_provider* data_prd, void* user_data) -> ssize_t {
        (void)session;
        (void)stream_id;
        (void)user_data;
        static thread_local size_t offset = 0;
        auto* data = static_cast<std::vector<uint8_t>*>(data_prd->source.ptr);
        size_t remaining = data->size() - offset;
        size_t to_send = (length < remaining) ? length : remaining;
        std::memcpy(buf, data->data() + offset, to_send);
        offset += to_send;
        if (offset >= data->size()) {
            *data_flags |= NGHTTP2_DATA_FLAG_EOF;
            delete data;
            offset = 0;
        }
        return static_cast<ssize_t>(to_send);
    };

    nghttp2_submit_response(session, stream_id, hdrs, 3, &data_prd);
}

void send_sh_response_stream(nghttp2_session* session, int32_t stream_id,
                              ClientCtx* ctx) {
    auto grid = ctx->server->sh_grid_;
    if (!grid) {
        send_error_response(session, stream_id, 404, "SH volume not available");
        return;
    }

    auto it = ctx->streams.find(stream_id);
    if (it == ctx->streams.end()) return;
    auto* stream_ctx = it->second.get();

    SHExport::SHHeader header;
    header.magic = SHExport::MAGIC;
    header.version = SHExport::VERSION;
    header.order = SH_ORDER;
    header.res_x = static_cast<uint32_t>(grid->resolution_x);
    header.res_y = static_cast<uint32_t>(grid->resolution_y);
    header.res_z = static_cast<uint32_t>(grid->resolution_z);
    header.min_x = grid->min.x;
    header.min_y = grid->min.y;
    header.min_z = grid->min.z;
    header.max_x = grid->max.x;
    header.max_y = grid->max.y;
    header.max_z = grid->max.z;
    header.total_coeffs = static_cast<uint64_t>(grid->coeffs.size()) * SH_COEFF_COUNT;

    stream_ctx->sh_header_buffer.resize(sizeof(SHExport::SHHeader));
    std::memcpy(stream_ctx->sh_header_buffer.data(), &header, sizeof(SHExport::SHHeader));
    stream_ctx->sh_send_offset = 0;
    stream_ctx->voxel_index = 0;

    size_t total_size = sizeof(SHExport::SHHeader) + grid->totalSize();
    std::string content_length = std::to_string(total_size);

    nghttp2_nv hdrs[] = {
        {
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(":status")),
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>("200")),
            sizeof(":status") - 1,
            3,
            NGHTTP2_NV_FLAG_NO_COPY_NAME
        },
        {
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>("content-type")),
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>("application/octet-stream")),
            sizeof("content-type") - 1,
            sizeof("application/octet-stream") - 1,
            NGHTTP2_NV_FLAG_NO_COPY_NAME
        },
        {
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>("content-length")),
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(content_length.c_str())),
            sizeof("content-length") - 1,
            content_length.size(),
            NGHTTP2_NV_FLAG_NO_COPY_NAME
        }
    };

    nghttp2_data_provider data_prd{};
    data_prd.source.ptr = stream_ctx;
    data_prd.read_callback = sh_data_read_callback;

    nghttp2_submit_response(session, stream_id, hdrs, 3, &data_prd);
}

ssize_t sh_data_read_callback(nghttp2_session* session, int32_t stream_id,
                               uint8_t* buf, size_t length, uint32_t* data_flags,
                               nghttp2_data_provider* data_prd, void* user_data) {
    auto* ctx = static_cast<ClientCtx*>(user_data);
    auto* stream_ctx = static_cast<ClientCtx::StreamCtx*>(data_prd->source.ptr);
    auto grid = ctx->server->sh_grid_;

    if (!grid || !stream_ctx) {
        return NGHTTP2_ERR_CALLBACK_FAILURE;
    }

    size_t total_sent = 0;
    size_t buf_remaining = length;

    if (stream_ctx->sh_send_offset < stream_ctx->sh_header_buffer.size()) {
        size_t header_remaining = stream_ctx->sh_header_buffer.size() - stream_ctx->sh_send_offset;
        size_t to_copy = (buf_remaining < header_remaining) ? buf_remaining : header_remaining;
        std::memcpy(buf, stream_ctx->sh_header_buffer.data() + stream_ctx->sh_send_offset, to_copy);
        stream_ctx->sh_send_offset += to_copy;
        buf += to_copy;
        buf_remaining -= to_copy;
        total_sent += to_copy;
    }

    size_t voxel_count = grid->resolution_x * grid->resolution_y * grid->resolution_z;
    size_t bytes_per_voxel = SH_COEFF_COUNT * 3 * sizeof(float);

    while (buf_remaining > 0 && stream_ctx->voxel_index < voxel_count) {
        size_t voxel_offset = stream_ctx->sh_send_offset - stream_ctx->sh_header_buffer.size();
        size_t voxel_byte = voxel_offset % bytes_per_voxel;

        const auto& coeffs = grid->coeffs[stream_ctx->voxel_index];
        std::vector<float> coeff_data(SH_COEFF_COUNT * 3);
        for (int c = 0; c < SH_COEFF_COUNT; ++c) {
            coeff_data[c * 3 + 0] = coeffs[c].r;
            coeff_data[c * 3 + 1] = coeffs[c].g;
            coeff_data[c * 3 + 2] = coeffs[c].b;
        }

        size_t voxel_remaining = bytes_per_voxel - voxel_byte;
        size_t to_copy = (buf_remaining < voxel_remaining) ? buf_remaining : voxel_remaining;
        std::memcpy(buf, reinterpret_cast<uint8_t*>(coeff_data.data()) + voxel_byte, to_copy);

        stream_ctx->sh_send_offset += to_copy;
        buf += to_copy;
        buf_remaining -= to_copy;
        total_sent += to_copy;

        if (voxel_byte + to_copy >= bytes_per_voxel) {
            stream_ctx->voxel_index++;
        }
    }

    if (stream_ctx->voxel_index >= voxel_count) {
        *data_flags |= NGHTTP2_DATA_FLAG_EOF;
    }

    if (ctx->server->progress_cb_) {
        size_t total_size = stream_ctx->sh_header_buffer.size() + grid->totalSize();
        float progress = static_cast<float>(stream_ctx->sh_send_offset) / static_cast<float>(total_size);
        ctx->server->progress_cb_(progress);
    }

    (void)session;
    (void)stream_id;
    return static_cast<ssize_t>(total_sent);
}

void handle_request(nghttp2_session* session, int32_t stream_id,
                    ClientCtx::StreamCtx* stream_ctx, ClientCtx* ctx) {
    if (stream_ctx->method == "GET" && stream_ctx->path == "/sh") {
        send_sh_response_stream(session, stream_id, ctx);

        nghttp2_nv push_hdrs[] = {
            {
                const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(":method")),
                const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>("GET")),
                sizeof(":method") - 1,
                3,
                NGHTTP2_NV_FLAG_NO_COPY_NAME
            },
            {
                const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(":scheme")),
                const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>("https")),
                sizeof(":scheme") - 1,
                5,
                NGHTTP2_NV_FLAG_NO_COPY_NAME
            },
            {
                const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(":path")),
                const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>("/sh/metadata")),
                sizeof(":path") - 1,
                sizeof("/sh/metadata") - 1,
                NGHTTP2_NV_FLAG_NO_COPY_NAME
            }
        };

        nghttp2_submit_push_promise(session, NGHTTP2_FLAG_NONE, stream_id,
                                    push_hdrs, 3, nullptr);
        return;
    }

    if (stream_ctx->method == "POST" && stream_ctx->path == "/upload") {
        stream_ctx->is_upload = true;
        auto it = stream_ctx->headers.find("content-length");
        if (it != stream_ctx->headers.end()) {
            stream_ctx->content_length = std::stoul(it->second);
        }

        std::string filename = "upload_" + std::to_string(stream_id) + ".glb";
        stream_ctx->upload_filename = filename;
        stream_ctx->upload_file.open(filename, std::ios::binary | std::ios::trunc);
        stream_ctx->upload_received = 0;

        std::string response = "{\"status\":\"receiving\",\"filename\":\"" + filename + "\"}";
        std::string content_length = std::to_string(response.size());

        nghttp2_nv hdrs[] = {
            {
                const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(":status")),
                const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>("200")),
                sizeof(":status") - 1,
                3,
                NGHTTP2_NV_FLAG_NO_COPY_NAME
            },
            {
                const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>("content-type")),
                const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>("application/json")),
                sizeof("content-type") - 1,
                sizeof("application/json") - 1,
                NGHTTP2_NV_FLAG_NO_COPY_NAME
            },
            {
                const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>("content-length")),
                const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(content_length.c_str())),
                sizeof("content-length") - 1,
                content_length.size(),
                NGHTTP2_NV_FLAG_NO_COPY_NAME
            }
        };

        nghttp2_submit_response(session, stream_id, hdrs, 3, nullptr);
        return;
    }

    if (stream_ctx->method == "GET" && stream_ctx->path == "/health") {
        std::string response = "{\"status\":\"ok\"}";
        std::string content_length = std::to_string(response.size());

        nghttp2_nv hdrs[] = {
            {
                const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(":status")),
                const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>("200")),
                sizeof(":status") - 1,
                3,
                NGHTTP2_NV_FLAG_NO_COPY_NAME
            },
            {
                const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>("content-type")),
                const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>("application/json")),
                sizeof("content-type") - 1,
                sizeof("application/json") - 1,
                NGHTTP2_NV_FLAG_NO_COPY_NAME
            },
            {
                const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>("content-length")),
                const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(content_length.c_str())),
                sizeof("content-length") - 1,
                content_length.size(),
                NGHTTP2_NV_FLAG_NO_COPY_NAME
            }
        };

        auto* resp_data = new std::vector<uint8_t>(response.begin(), response.end());
        nghttp2_data_provider data_prd{};
        data_prd.source.ptr = resp_data;
        data_prd.read_callback = [](nghttp2_session* session, int32_t stream_id,
                                    uint8_t* buf, size_t length, uint32_t* data_flags,
                                    nghttp2_data_provider* data_prd, void* user_data) -> ssize_t {
            (void)session;
            (void)stream_id;
            (void)user_data;
            static thread_local size_t offset = 0;
            auto* data = static_cast<std::vector<uint8_t>*>(data_prd->source.ptr);
            size_t remaining = data->size() - offset;
            size_t to_send = (length < remaining) ? length : remaining;
            std::memcpy(buf, data->data() + offset, to_send);
            offset += to_send;
            if (offset >= data->size()) {
                *data_flags |= NGHTTP2_DATA_FLAG_EOF;
                delete data;
                offset = 0;
            }
            return static_cast<ssize_t>(to_send);
        };

        nghttp2_submit_response(session, stream_id, hdrs, 3, &data_prd);
        return;
    }

    send_error_response(session, stream_id, 404, "Not Found");
}

}

HTTP2Server::HTTP2Server(int port)
    : port_(port), running_(false), server_fd_(net::INVALID_SOCK), session_(nullptr)
    , heartbeat_interval_(15), connection_timeout_(120) {
}

HTTP2Server::~HTTP2Server() {
    stop();
}

void HTTP2Server::start() {
    if (running_) return;

    if (!net::init_network()) {
        std::cerr << "Failed to initialize network" << std::endl;
        return;
    }

    server_fd_ = socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd_ == net::INVALID_SOCK) {
        std::cerr << "Failed to create socket" << std::endl;
        return;
    }

    int opt = 1;
    setsockopt(server_fd_, SOL_SOCKET, SO_REUSEADDR,
               reinterpret_cast<const char*>(&opt), sizeof(opt));

    setupSocketKeepAlive(server_fd_);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(port_);

    if (bind(server_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::cerr << "Failed to bind socket" << std::endl;
        net::close_socket(server_fd_);
        server_fd_ = net::INVALID_SOCK;
        return;
    }

    if (listen(server_fd_, SOMAXCONN) < 0) {
        std::cerr << "Failed to listen on socket" << std::endl;
        net::close_socket(server_fd_);
        server_fd_ = net::INVALID_SOCK;
        return;
    }

    running_ = true;
    accept_thread_ = std::thread(&HTTP2Server::acceptConnections, this);

    std::cout << "HTTP/2 server started on port " << port_ << std::endl;
}

void HTTP2Server::stop() {
    if (!running_) return;

    running_ = false;

    if (server_fd_ != net::INVALID_SOCK) {
        net::close_socket(server_fd_);
        server_fd_ = net::INVALID_SOCK;
    }

    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }

    {
        std::lock_guard<std::mutex> lock(session_mutex_);
        if (session_) {
            nghttp2_session_del(session_);
            session_ = nullptr;
        }
    }

    streams_.clear();
    net::cleanup_network();
}

void HTTP2Server::acceptConnections() {
    while (running_) {
        sockaddr_in client_addr{};
        socklen_t client_len = sizeof(client_addr);

        fd_set read_fds;
        FD_ZERO(&read_fds);
        FD_SET(server_fd_, &read_fds);

        timeval tv{};
        tv.tv_sec = 1;
        tv.tv_usec = 0;

        int ret = select(static_cast<int>(server_fd_) + 1, &read_fds, nullptr, nullptr, &tv);
        if (ret <= 0) {
            if (!running_) break;
            continue;
        }

        if (!FD_ISSET(server_fd_, &read_fds)) continue;

        net::SockFd client_fd = accept(server_fd_,
            reinterpret_cast<sockaddr*>(&client_addr), &client_len);
        if (client_fd == net::INVALID_SOCK) {
            if (!running_) break;
            continue;
        }

        setupSocketKeepAlive(client_fd);

        std::thread client_thread(&HTTP2Server::handleClient, this, client_fd);
        client_thread.detach();
    }
}

void HTTP2Server::handleClient(int client_fd) {
    SSL_CTX* ssl_ctx = nullptr;
    SSL* ssl = nullptr;

    ssl_ctx = SSL_CTX_new(TLS_server_method());
    if (!ssl_ctx) {
        net::close_socket(client_fd);
        return;
    }

    SSL_CTX_set_options(ssl_ctx,
        SSL_OP_ALL | SSL_OP_NO_SSLv2 | SSL_OP_NO_SSLv3 | SSL_OP_NO_COMPRESSION);

    unsigned char alpn_protos[] = "\x02h2";
    SSL_CTX_set_alpn_protos(ssl_ctx, alpn_protos, sizeof(alpn_protos) - 1);

    ssl = SSL_new(ssl_ctx);
    if (!ssl) {
        SSL_CTX_free(ssl_ctx);
        net::close_socket(client_fd);
        return;
    }

    SSL_set_fd(ssl, client_fd);

    if (SSL_accept(ssl) <= 0) {
        SSL_free(ssl);
        SSL_CTX_free(ssl_ctx);
        net::close_socket(client_fd);
        return;
    }

    const unsigned char* selected_alpn = nullptr;
    unsigned int alpn_len = 0;
    SSL_get0_alpn_selected(ssl, &selected_alpn, &alpn_len);
    if (!selected_alpn || alpn_len != 2 || memcmp(selected_alpn, "h2", 2) != 0) {
        SSL_free(ssl);
        SSL_CTX_free(ssl_ctx);
        net::close_socket(client_fd);
        return;
    }

    auto* client_ctx = new ClientCtx();
    client_ctx->sock = client_fd;
    client_ctx->ssl = ssl;
    client_ctx->server = this;
    client_ctx->session = nullptr;
    client_ctx->got_ping_ack = true;

    nghttp2_session_callbacks* callbacks;
    nghttp2_session_callbacks_new(&callbacks);

    nghttp2_session_callbacks_set_on_begin_headers_callback(
        callbacks, on_begin_headers_callback);
    nghttp2_session_callbacks_set_on_header_callback(
        callbacks, on_header_callback);
    nghttp2_session_callbacks_set_on_data_chunk_recv_callback(
        callbacks, on_data_chunk_recv_callback);
    nghttp2_session_callbacks_set_on_stream_close_callback(
        callbacks, on_stream_close_callback);
    nghttp2_session_callbacks_set_send_callback(
        callbacks, send_callback);

    nghttp2_session_callbacks_set_on_frame_recv_callback(
        callbacks, on_frame_recv_callback);

    nghttp2_session_callbacks_set_on_headers_end_callback(
        callbacks,
        [](nghttp2_session* session, const nghttp2_frame* frame,
           void* user_data) -> int {
            auto* ctx = static_cast<ClientCtx*>(user_data);
            auto it = ctx->streams.find(frame->hd.stream_id);
            if (it == ctx->streams.end()) return 0;

            auto* stream_ctx = it->second.get();
            stream_ctx->headers_complete = true;

            if (frame->hd.type == NGHTTP2_HEADERS &&
                frame->headers.cat == NGHTTP2_HCAT_REQUEST) {
                handle_request(session, frame->hd.stream_id, stream_ctx, ctx);
            }
            return 0;
        }
    );

    nghttp2_session_server_new(&client_ctx->session, callbacks, client_ctx);
    nghttp2_session_callbacks_del(callbacks);

    {
        std::lock_guard<std::mutex> lock(session_mutex_);
        session_ = client_ctx->session;
    }

    nghttp2_settings_entry iv[] = {
        {NGHTTP2_SETTINGS_MAX_CONCURRENT_STREAMS, 100},
        {NGHTTP2_SETTINGS_INITIAL_WINDOW_SIZE, 1024 * 1024},
        {NGHTTP2_SETTINGS_MAX_FRAME_SIZE, 16 * 1024 * 1024}
    };
    nghttp2_submit_settings(client_ctx->session, NGHTTP2_FLAG_NONE, iv, 3);
    nghttp2_submit_window_update(client_ctx->session, 0, 1024 * 1024 * 16);

    std::vector<uint8_t> recv_buffer(65536);
    auto last_heartbeat = std::chrono::steady_clock::now();
    auto last_activity = std::chrono::steady_clock::now();
    bool& got_ping_ack = client_ctx->got_ping_ack;

    while (running_) {
        int want_read = nghttp2_session_want_read(client_ctx->session);
        int want_write = nghttp2_session_want_write(client_ctx->session);

        auto now = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - last_activity).count();
        
        if (elapsed > connection_timeout_) {
            std::cout << "Connection timeout, closing client" << std::endl;
            break;
        }

        auto heartbeat_elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - last_heartbeat).count();
        if (heartbeat_elapsed >= heartbeat_interval_ && want_write) {
            if (!got_ping_ack && heartbeat_elapsed >= heartbeat_interval_ * 2) {
                std::cout << "No PING ACK, closing client" << std::endl;
                break;
            }
            uint8_t ping_data[8] = {'L', 'F', 'S', 'H', 'P', 'I', 'N', 'G'};
            nghttp2_submit_ping(client_ctx->session, NGHTTP2_FLAG_NONE, ping_data);
            last_heartbeat = now;
            got_ping_ack = false;
        }

        if (!want_read && !want_write) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }

        fd_set read_fds, write_fds;
        FD_ZERO(&read_fds);
        FD_ZERO(&write_fds);
        if (want_read) FD_SET(client_fd, &read_fds);
        if (want_write) FD_SET(client_fd, &write_fds);

        timeval tv{};
        tv.tv_sec = 1;
        tv.tv_usec = 0;

        int ret = select(static_cast<int>(client_fd) + 1, &read_fds, &write_fds, nullptr, &tv);
        if (ret < 0) {
            break;
        }

        if (want_write && FD_ISSET(client_fd, &write_fds)) {
            ssize_t n = nghttp2_session_send(client_ctx->session);
            if (n < 0) {
                break;
            }
            if (n > 0) {
                last_activity = std::chrono::steady_clock::now();
            }
        }

        if (want_read && FD_ISSET(client_fd, &read_fds)) {
            int n = SSL_read(ssl, recv_buffer.data(),
                             static_cast<int>(recv_buffer.size()));
            if (n <= 0) {
                int err = SSL_get_error(ssl, n);
                if (err == SSL_ERROR_WANT_READ || err == SSL_ERROR_WANT_WRITE) {
                } else {
                    break;
                }
            } else {
                ssize_t consumed = nghttp2_session_mem_recv(
                    client_ctx->session, recv_buffer.data(), static_cast<size_t>(n));
                if (consumed < 0) {
                    break;
                }
                if (consumed > 0) {
                    last_activity = std::chrono::steady_clock::now();
                }
            }
        }
    }

    {
        std::lock_guard<std::mutex> lock(session_mutex_);
        if (session_ == client_ctx->session) {
            session_ = nullptr;
        }
    }

    nghttp2_session_del(client_ctx->session);
    SSL_shutdown(ssl);
    SSL_free(ssl);
    SSL_CTX_free(ssl_ctx);
    net::close_socket(client_fd);
    delete client_ctx;
}

int HTTP2Server::on_begin_headers_callback(nghttp2_session* session,
                                            const nghttp2_frame* frame,
                                            void* user_data) {
    auto* ctx = static_cast<ClientCtx*>(user_data);

    if (frame->hd.type == NGHTTP2_HEADERS &&
        frame->headers.cat == NGHTTP2_HCAT_REQUEST) {
        auto* stream_ctx = new ClientCtx::StreamCtx();
        stream_ctx->stream_id = frame->hd.stream_id;
        stream_ctx->headers_complete = false;
        stream_ctx->content_length = 0;
        stream_ctx->sh_send_offset = 0;
        stream_ctx->voxel_index = 0;
        stream_ctx->is_upload = false;
        stream_ctx->upload_received = 0;
        ctx->streams[frame->hd.stream_id].reset(stream_ctx);
    }

    (void)session;
    return 0;
}

int HTTP2Server::on_header_callback(nghttp2_session* session,
                                     const nghttp2_frame* frame,
                                     const uint8_t* name, size_t namelen,
                                     const uint8_t* value, size_t valuelen,
                                     uint8_t flags, void* user_data) {
    auto* ctx = static_cast<ClientCtx*>(user_data);
    auto it = ctx->streams.find(frame->hd.stream_id);
    if (it == ctx->streams.end()) return 0;

    auto* stream_ctx = it->second.get();
    std::string name_str(reinterpret_cast<const char*>(name), namelen);
    std::string value_str(reinterpret_cast<const char*>(value), valuelen);

    if (name_str == ":method") {
        stream_ctx->method = value_str;
    } else if (name_str == ":path") {
        stream_ctx->path = value_str;
    } else {
        stream_ctx->headers[name_str] = value_str;
    }

    (void)session;
    (void)flags;
    return 0;
}

int HTTP2Server::on_data_chunk_recv_callback(nghttp2_session* session,
                                              uint8_t flags, int32_t stream_id,
                                              const uint8_t* data, size_t len,
                                              void* user_data) {
    auto* ctx = static_cast<ClientCtx*>(user_data);
    auto it = ctx->streams.find(stream_id);
    if (it == ctx->streams.end()) return 0;

    auto* stream_ctx = it->second.get();

    if (stream_ctx->is_upload && stream_ctx->upload_file.is_open()) {
        stream_ctx->upload_file.write(
            reinterpret_cast<const char*>(data), len);
        stream_ctx->upload_received += len;

        if (ctx->server->progress_cb_ && stream_ctx->content_length > 0) {
            float progress = static_cast<float>(stream_ctx->upload_received) /
                             static_cast<float>(stream_ctx->content_length);
            ctx->server->progress_cb_(progress);
        }

        if (flags & NGHTTP2_DATA_FLAG_EOF) {
            stream_ctx->upload_file.close();
        }
    }

    (void)session;
    return 0;
}

int HTTP2Server::on_stream_close_callback(nghttp2_session* session,
                                           int32_t stream_id,
                                           uint32_t error_code,
                                           void* user_data) {
    auto* ctx = static_cast<ClientCtx*>(user_data);
    ctx->streams.erase(stream_id);

    (void)session;
    (void)error_code;
    return 0;
}

ssize_t HTTP2Server::send_callback(nghttp2_session* session,
                                    const uint8_t* data, size_t length,
                                    int flags, nghttp2_data_provider* data_prd,
                                    void* user_data) {
    auto* ctx = static_cast<ClientCtx*>(user_data);

    int n = SSL_write(ctx->ssl, data, static_cast<int>(length));
    if (n <= 0) {
        int err = SSL_get_error(ctx->ssl, n);
        if (err == SSL_ERROR_WANT_WRITE || err == SSL_ERROR_WANT_READ) {
            return NGHTTP2_ERR_WOULDBLOCK;
        }
        return NGHTTP2_ERR_CALLBACK_FAILURE;
    }

    (void)session;
    (void)flags;
    (void)data_prd;
    return static_cast<ssize_t>(n);
}

int HTTP2Server::on_frame_recv_callback(nghttp2_session* session,
                                         const nghttp2_frame* frame,
                                         void* user_data) {
    (void)session;
    auto* ctx = static_cast<ClientCtx*>(user_data);
    if (frame->hd.type == NGHTTP2_PING) {
        if (frame->hd.flags & NGHTTP2_FLAG_ACK) {
            ctx->got_ping_ack = true;
        }
    }
    return 0;
}

void HTTP2Server::sendPingFrame(nghttp2_session* session) {
    if (!session) return;
    uint8_t ping_data[8] = {'L', 'F', 'S', 'H', 'P', 'I', 'N', 'G'};
    nghttp2_submit_ping(session, NGHTTP2_FLAG_NONE, ping_data);
}

bool HTTP2Server::setupSocketKeepAlive(net::SockFd fd) {
    if (fd == net::INVALID_SOCK) return false;

    int optval = 1;
    if (setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE,
                   reinterpret_cast<const char*>(&optval), sizeof(optval)) < 0) {
        return false;
    }

#ifdef _WIN32
    tcp_keepalive alive{};
    alive.onoff = 1;
    alive.keepalivetime = 15000;
    alive.keepaliveinterval = 5000;
    DWORD bytesReturned = 0;
    if (WSAIoctl(fd, SIO_KEEPALIVE_VALS, &alive, sizeof(alive),
                 nullptr, 0, &bytesReturned, nullptr, nullptr) != 0) {
        return false;
    }
#else
    int keepidle = 15;
    int keepintvl = 5;
    int keepcnt = 3;
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &keepidle, sizeof(keepidle));
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &keepintvl, sizeof(keepintvl));
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &keepcnt, sizeof(keepcnt));
#endif

#ifdef _WIN32
    int buf_size = 1024 * 1024;
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF,
               reinterpret_cast<const char*>(&buf_size), sizeof(buf_size));
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF,
               reinterpret_cast<const char*>(&buf_size), sizeof(buf_size));
#endif

    return true;
}

void HTTP2Server::sendSHResponse(int32_t stream_id, nghttp2_session* session) {
    (void)stream_id;
    (void)session;
}

void HTTP2Server::pushSHChunk(const std::vector<uint8_t>& data, bool is_final) {
    std::lock_guard<std::mutex> lock(session_mutex_);
    (void)data;
    (void)is_final;

    if (!session_) return;

    for (auto& stream : streams_) {
        if (stream && !stream->done) {
            std::lock_guard<std::mutex> slock(stream->mtx);
            stream->chunk_queue.push(data);
            if (is_final) {
                stream->done = true;
            }
        }
    }
}
