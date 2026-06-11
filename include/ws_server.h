#pragma once
#include "net_utils.h"
#include <string>
#include <vector>
#include <thread>
#include <mutex>
#include <functional>
#include <unordered_set>

struct WSMessage {
    std::string type;
    std::string payload;
    std::vector<uint8_t> binary_data;
    bool is_binary;
};

class WSServer {
public:
    WSServer(int port = 8080);
    ~WSServer();

    void start();
    void stop();

    void setLightAddCallback(std::function<void(float, float, float, float, float, float, float)> cb) {
        on_light_add_ = cb;
    }
    void setLightMoveCallback(std::function<void(int, float, float, float)> cb) {
        on_light_move_ = cb;
    }
    void setLightRemoveCallback(std::function<void(int)> cb) {
        on_light_remove_ = cb;
    }
    void setAnimationFrameCallback(std::function<void(float)> cb) {
        on_animation_frame_ = cb;
    }

    void broadcastText(const std::string& message);
    void broadcastBinary(const std::vector<uint8_t>& data);

private:
    struct ClientConnection {
        net::SockFd fd;
        bool handshake_done;
        std::vector<uint8_t> recv_buffer;
    };

    void acceptLoop();
    void handleClient(net::SockFd client_fd);
    bool performHandshake(ClientConnection& conn);
    std::string computeAcceptKey(const std::string& client_key);

    bool recvFrame(ClientConnection& conn, WSMessage& msg);
    bool sendTextFrame(net::SockFd fd, const std::string& data);
    bool sendBinaryFrame(net::SockFd fd, const std::vector<uint8_t>& data);
    bool sendCloseFrame(net::SockFd fd, uint16_t code = 1000);

    void processMessage(ClientConnection& conn, const WSMessage& msg);
    void removeClient(net::SockFd fd);

    int port_;
    bool running_;
    net::SockFd server_fd_;
    std::thread accept_thread_;

    std::mutex clients_mutex_;
    std::unordered_set<net::SockFd> clients_;

    std::function<void(float, float, float, float, float, float, float)> on_light_add_;
    std::function<void(int, float, float, float)> on_light_move_;
    std::function<void(int)> on_light_remove_;
    std::function<void(float)> on_animation_frame_;
};
