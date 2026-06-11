#include "ws_server.h"
#include <iostream>
#include <cstring>
#include <sstream>
#include <algorithm>
#include <chrono>
#include <thread>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <sys/socket.h>
#include <netinet/in.h>
#include <sys/select.h>
#include <unistd.h>
#endif

namespace {

std::string base64Encode(const unsigned char* data, size_t len) {
    static const char table[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string result;
    result.reserve((len + 2) / 3 * 4);

    for (size_t i = 0; i < len; i += 3) {
        unsigned int n = static_cast<unsigned int>(data[i]) << 16;
        if (i + 1 < len) n |= static_cast<unsigned int>(data[i + 1]) << 8;
        if (i + 2 < len) n |= static_cast<unsigned int>(data[i + 2]);

        result += table[(n >> 18) & 0x3F];
        result += table[(n >> 12) & 0x3F];
        result += (i + 1 < len) ? table[(n >> 6) & 0x3F] : '=';
        result += (i + 2 < len) ? table[n & 0x3F] : '=';
    }

    return result;
}

std::string sha1Digest(const std::string& input) {
    unsigned char hash[20];
    const uint32_t K[80] = {
        0x5A827999,0x5A827999,0x5A827999,0x5A827999,0x5A827999,0x5A827999,0x5A827999,0x5A827999,0x5A827999,0x5A827999,
        0x5A827999,0x5A827999,0x5A827999,0x5A827999,0x5A827999,0x5A827999,0x5A827999,0x5A827999,0x5A827999,0x5A827999,
        0x6ED9EBA1,0x6ED9EBA1,0x6ED9EBA1,0x6ED9EBA1,0x6ED9EBA1,0x6ED9EBA1,0x6ED9EBA1,0x6ED9EBA1,0x6ED9EBA1,0x6ED9EBA1,
        0x6ED9EBA1,0x6ED9EBA1,0x6ED9EBA1,0x6ED9EBA1,0x6ED9EBA1,0x6ED9EBA1,0x6ED9EBA1,0x6ED9EBA1,0x6ED9EBA1,0x6ED9EBA1,
        0x8F1BBCDC,0x8F1BBCDC,0x8F1BBCDC,0x8F1BBCDC,0x8F1BBCDC,0x8F1BBCDC,0x8F1BBCDC,0x8F1BBCDC,0x8F1BBCDC,0x8F1BBCDC,
        0x8F1BBCDC,0x8F1BBCDC,0x8F1BBCDC,0x8F1BBCDC,0x8F1BBCDC,0x8F1BBCDC,0x8F1BBCDC,0x8F1BBCDC,0x8F1BBCDC,0x8F1BBCDC,
        0xCA62C1D6,0xCA62C1D6,0xCA62C1D6,0xCA62C1D6,0xCA62C1D6,0xCA62C1D6,0xCA62C1D6,0xCA62C1D6,0xCA62C1D6,0xCA62C1D6,
        0xCA62C1D6,0xCA62C1D6,0xCA62C1D6,0xCA62C1D6,0xCA62C1D6,0xCA62C1D6,0xCA62C1D6,0xCA62C1D6,0xCA62C1D6,0xCA62C1D6
    };

    auto leftRotate = [](uint32_t x, uint32_t c) -> uint32_t {
        return (x << c) | (x >> (32 - c));
    };

    uint32_t h0 = 0x67452301;
    uint32_t h1 = 0xEFCDAB89;
    uint32_t h2 = 0x98BADCFE;
    uint32_t h3 = 0x10325476;
    uint32_t h4 = 0xC3D2E1F0;

    std::vector<unsigned char> msg(input.begin(), input.end());
    uint64_t bit_len = msg.size() * 8;

    msg.push_back(0x80);
    while (msg.size() % 64 != 56) {
        msg.push_back(0x00);
    }

    for (int i = 7; i >= 0; --i) {
        msg.push_back(static_cast<unsigned char>((bit_len >> (i * 8)) & 0xFF));
    }

    for (size_t offset = 0; offset < msg.size(); offset += 64) {
        uint32_t w[80];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(msg[offset + i * 4]) << 24) |
                    (static_cast<uint32_t>(msg[offset + i * 4 + 1]) << 16) |
                    (static_cast<uint32_t>(msg[offset + i * 4 + 2]) << 8) |
                    static_cast<uint32_t>(msg[offset + i * 4 + 3]);
        }
        for (int i = 16; i < 80; ++i) {
            w[i] = leftRotate(w[i-3] ^ w[i-8] ^ w[i-14] ^ w[i-16], 1);
        }

        uint32_t a = h0, b = h1, c = h2, d = h3, e = h4;
        for (int i = 0; i < 80; ++i) {
            uint32_t f, k_val;
            if (i < 20) {
                f = (b & c) | ((~b) & d);
                k_val = 0x5A827999;
            } else if (i < 40) {
                f = b ^ c ^ d;
                k_val = 0x6ED9EBA1;
            } else if (i < 60) {
                f = (b & c) | (b & d) | (c & d);
                k_val = 0x8F1BBCDC;
            } else {
                f = b ^ c ^ d;
                k_val = 0xCA62C1D6;
            }
            uint32_t temp = leftRotate(a, 5) + f + e + k_val + w[i];
            e = d;
            d = c;
            c = leftRotate(b, 30);
            b = a;
            a = temp;
        }

        h0 += a; h1 += b; h2 += c; h3 += d; h4 += e;
    }

    for (int i = 0; i < 4; ++i) {
        hash[i] = static_cast<unsigned char>((h0 >> (24 - i * 8)) & 0xFF);
        hash[i + 4] = static_cast<unsigned char>((h1 >> (24 - i * 8)) & 0xFF);
        hash[i + 8] = static_cast<unsigned char>((h2 >> (24 - i * 8)) & 0xFF);
        hash[i + 12] = static_cast<unsigned char>((h3 >> (24 - i * 8)) & 0xFF);
        hash[i + 16] = static_cast<unsigned char>((h4 >> (24 - i * 8)) & 0xFF);
    }

    return std::string(reinterpret_cast<char*>(hash), 20);
}

std::string findHeaderValue(const std::string& request, const std::string& header_name) {
    std::string search = header_name + ": ";
    size_t pos = request.find(search);
    if (pos == std::string::npos) return "";

    size_t start = pos + search.size();
    size_t end = request.find("\r\n", start);
    if (end == std::string::npos) end = request.size();

    std::string value = request.substr(start, end - start);
    while (!value.empty() && (value.back() == ' ' || value.back() == '\r')) {
        value.pop_back();
    }
    return value;
}

std::string extractJsonField(const std::string& json, const std::string& key) {
    std::string search = "\"" + key + "\"";
    size_t pos = json.find(search);
    if (pos == std::string::npos) return "";

    size_t colon = json.find(':', pos + search.size());
    if (colon == std::string::npos) return "";

    size_t value_start = json.find_first_not_of(" \t\n\r", colon + 1);
    if (value_start == std::string::npos) return "";

    if (json[value_start] == '"') {
        size_t value_end = json.find('"', value_start + 1);
        if (value_end == std::string::npos) return "";
        return json.substr(value_start + 1, value_end - value_start - 1);
    }

    size_t value_end = json.find_first_of(",} \t\n\r", value_start);
    if (value_end == std::string::npos) value_end = json.size();
    return json.substr(value_start, value_end - value_start);
}

int safeRecv(net::SockFd fd, char* buf, int len) {
#ifdef _WIN32
    return recv(fd, buf, len, 0);
#else
    return recv(fd, buf, len, 0);
#endif
}

int safeSend(net::SockFd fd, const char* buf, int len) {
#ifdef _WIN32
    return send(fd, buf, len, 0);
#else
    return send(fd, buf, len, 0);
#endif
}

}

WSServer::WSServer(int port)
    : port_(port), running_(false), server_fd_(net::INVALID_SOCK) {
}

WSServer::~WSServer() {
    stop();
}

void WSServer::start() {
    if (running_) return;

    if (!net::init_network()) {
        std::cerr << "Failed to initialize network" << std::endl;
        return;
    }

    server_fd_ = socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd_ == net::INVALID_SOCK) {
        std::cerr << "Failed to create WebSocket socket" << std::endl;
        return;
    }

    int opt = 1;
    setsockopt(server_fd_, SOL_SOCKET, SO_REUSEADDR,
               reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(port_);

    if (bind(server_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::cerr << "Failed to bind WebSocket socket" << std::endl;
        net::close_socket(server_fd_);
        server_fd_ = net::INVALID_SOCK;
        return;
    }

    if (listen(server_fd_, SOMAXCONN) < 0) {
        std::cerr << "Failed to listen on WebSocket socket" << std::endl;
        net::close_socket(server_fd_);
        server_fd_ = net::INVALID_SOCK;
        return;
    }

    running_ = true;
    accept_thread_ = std::thread(&WSServer::acceptLoop, this);

    std::cout << "WebSocket server started on port " << port_ << std::endl;
}

void WSServer::stop() {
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
        std::lock_guard<std::mutex> lock(clients_mutex_);
        for (auto fd : clients_) {
            net::close_socket(fd);
        }
        clients_.clear();
    }

    net::cleanup_network();
}

void WSServer::acceptLoop() {
    while (running_) {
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

        sockaddr_in client_addr{};
        socklen_t client_len = sizeof(client_addr);
        net::SockFd client_fd = accept(server_fd_,
            reinterpret_cast<sockaddr*>(&client_addr), &client_len);
        if (client_fd == net::INVALID_SOCK) {
            if (!running_) break;
            continue;
        }

        std::thread client_thread(&WSServer::handleClient, this, client_fd);
        client_thread.detach();
    }
}

void WSServer::handleClient(net::SockFd client_fd) {
    ClientConnection conn;
    conn.fd = client_fd;
    conn.handshake_done = false;

    if (!performHandshake(conn)) {
        net::close_socket(client_fd);
        return;
    }

    conn.handshake_done = true;

    {
        std::lock_guard<std::mutex> lock(clients_mutex_);
        clients_.insert(client_fd);
    }

    char recv_buf[4096];
    while (running_) {
        fd_set read_fds;
        FD_ZERO(&read_fds);
        FD_SET(client_fd, &read_fds);

        timeval tv{};
        tv.tv_sec = 1;
        tv.tv_usec = 0;

        int ret = select(static_cast<int>(client_fd) + 1, &read_fds, nullptr, nullptr, &tv);
        if (ret < 0) break;
        if (ret == 0) continue;

        if (!FD_ISSET(client_fd, &read_fds)) continue;

        int n = safeRecv(client_fd, recv_buf, sizeof(recv_buf));
        if (n <= 0) break;

        conn.recv_buffer.insert(conn.recv_buffer.end(), recv_buf, recv_buf + n);

        WSMessage msg;
        while (recvFrame(conn, msg)) {
            if (msg.type == "close") {
                sendCloseFrame(client_fd, 1000);
                goto cleanup;
            }

            processMessage(conn, msg);
        }
    }

cleanup:
    removeClient(client_fd);
    net::close_socket(client_fd);
}

bool WSServer::performHandshake(ClientConnection& conn) {
    char buf[4096];
    std::string request;
    auto start = std::chrono::steady_clock::now();

    while (true) {
        auto now = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - start).count();
        if (elapsed > 5) return false;

        fd_set read_fds;
        FD_ZERO(&read_fds);
        FD_SET(conn.fd, &read_fds);

        timeval tv{};
        tv.tv_sec = 2;
        tv.tv_usec = 0;

        int ret = select(static_cast<int>(conn.fd) + 1, &read_fds, nullptr, nullptr, &tv);
        if (ret <= 0) continue;

        int n = safeRecv(conn.fd, buf, sizeof(buf));
        if (n <= 0) return false;

        request.append(buf, n);

        if (request.find("\r\n\r\n") != std::string::npos) break;
    }

    std::string ws_key = findHeaderValue(request, "Sec-WebSocket-Key");
    if (ws_key.empty()) return false;

    std::string accept_key = computeAcceptKey(ws_key);

    std::string response =
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Accept: " + accept_key + "\r\n"
        "\r\n";

    int n = safeSend(conn.fd, response.c_str(), static_cast<int>(response.size()));
    return n > 0;
}

std::string WSServer::computeAcceptKey(const std::string& client_key) {
    static const std::string WS_MAGIC = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    std::string combined = client_key + WS_MAGIC;
    std::string hash = sha1Digest(combined);
    return base64Encode(reinterpret_cast<const unsigned char*>(hash.data()), hash.size());
}

bool WSServer::recvFrame(ClientConnection& conn, WSMessage& msg) {
    if (conn.recv_buffer.size() < 2) return false;

    uint8_t byte0 = conn.recv_buffer[0];
    uint8_t byte1 = conn.recv_buffer[1];

    bool fin = (byte0 & 0x80) != 0;
    uint8_t opcode = byte0 & 0x0F;
    bool masked = (byte1 & 0x80) != 0;
    uint64_t payload_len = byte1 & 0x7F;

    size_t header_size = 2;

    if (payload_len == 126) {
        if (conn.recv_buffer.size() < 4) return false;
        payload_len = (static_cast<uint64_t>(conn.recv_buffer[2]) << 8) |
                      static_cast<uint64_t>(conn.recv_buffer[3]);
        header_size = 4;
    } else if (payload_len == 127) {
        if (conn.recv_buffer.size() < 10) return false;
        payload_len = 0;
        for (int i = 0; i < 8; ++i) {
            payload_len = (payload_len << 8) | conn.recv_buffer[2 + i];
        }
        header_size = 10;
    }

    if (masked) header_size += 4;

    if (conn.recv_buffer.size() < header_size + payload_len) return false;

    size_t offset = header_size;

    uint8_t mask[4] = {0};
    if (masked) {
        std::memcpy(mask, conn.recv_buffer.data() + header_size - 4, 4);
    }

    std::vector<uint8_t> payload(payload_len);
    for (uint64_t i = 0; i < payload_len; ++i) {
        payload[i] = conn.recv_buffer[offset + i] ^ mask[i % 4];
    }

    conn.recv_buffer.erase(conn.recv_buffer.begin(),
        conn.recv_buffer.begin() + header_size + payload_len);

    switch (opcode) {
        case 0x1:
            msg.type = "text";
            msg.payload = std::string(payload.begin(), payload.end());
            msg.is_binary = false;
            break;
        case 0x2:
            msg.type = "binary";
            msg.binary_data = payload;
            msg.is_binary = true;
            break;
        case 0x8:
            msg.type = "close";
            return true;
        case 0x9:
            {
                std::vector<uint8_t> pong_frame;
                pong_frame.push_back(0x8A);
                pong_frame.push_back(static_cast<uint8_t>(payload.size()));
                pong_frame.insert(pong_frame.end(), payload.begin(), payload.end());
                safeSend(conn.fd, reinterpret_cast<const char*>(pong_frame.data()),
                         static_cast<int>(pong_frame.size()));
                return false;
            }
        case 0xA:
            return false;
        default:
            return false;
    }

    return fin;
}

bool WSServer::sendTextFrame(net::SockFd fd, const std::string& data) {
    std::vector<uint8_t> frame;
    frame.push_back(0x81);

    size_t len = data.size();
    if (len <= 125) {
        frame.push_back(static_cast<uint8_t>(len));
    } else if (len <= 65535) {
        frame.push_back(126);
        frame.push_back(static_cast<uint8_t>((len >> 8) & 0xFF));
        frame.push_back(static_cast<uint8_t>(len & 0xFF));
    } else {
        frame.push_back(127);
        for (int i = 7; i >= 0; --i) {
            frame.push_back(static_cast<uint8_t>((len >> (i * 8)) & 0xFF));
        }
    }

    frame.insert(frame.end(), data.begin(), data.end());
    int n = safeSend(fd, reinterpret_cast<const char*>(frame.data()),
                     static_cast<int>(frame.size()));
    return n > 0;
}

bool WSServer::sendBinaryFrame(net::SockFd fd, const std::vector<uint8_t>& data) {
    std::vector<uint8_t> frame;
    frame.push_back(0x82);

    size_t len = data.size();
    if (len <= 125) {
        frame.push_back(static_cast<uint8_t>(len));
    } else if (len <= 65535) {
        frame.push_back(126);
        frame.push_back(static_cast<uint8_t>((len >> 8) & 0xFF));
        frame.push_back(static_cast<uint8_t>(len & 0xFF));
    } else {
        frame.push_back(127);
        for (int i = 7; i >= 0; --i) {
            frame.push_back(static_cast<uint8_t>((len >> (i * 8)) & 0xFF));
        }
    }

    frame.insert(frame.end(), data.begin(), data.end());
    int n = safeSend(fd, reinterpret_cast<const char*>(frame.data()),
                     static_cast<int>(frame.size()));
    return n > 0;
}

bool WSServer::sendCloseFrame(net::SockFd fd, uint16_t code) {
    uint8_t buf[4];
    buf[0] = 0x88;
    buf[1] = 0x02;
    buf[2] = static_cast<uint8_t>((code >> 8) & 0xFF);
    buf[3] = static_cast<uint8_t>(code & 0xFF);
    int n = safeSend(fd, reinterpret_cast<const char*>(buf), 4);
    return n > 0;
}

void WSServer::processMessage(ClientConnection& conn, const WSMessage& msg) {
    if (msg.type != "text") return;

    const std::string& payload = msg.payload;

    std::string msg_type = extractJsonField(payload, "type");

    if (msg_type == "light_add") {
        if (on_light_add_) {
            float x = std::stof(extractJsonField(payload, "x"));
            float y = std::stof(extractJsonField(payload, "y"));
            float z = std::stof(extractJsonField(payload, "z"));
            float r = std::stof(extractJsonField(payload, "r"));
            float g = std::stof(extractJsonField(payload, "g"));
            float b = std::stof(extractJsonField(payload, "b"));
            float intensity = std::stof(extractJsonField(payload, "intensity"));
            on_light_add_(x, y, z, r, g, b, intensity);
        }
    } else if (msg_type == "light_move") {
        if (on_light_move_) {
            int id = std::stoi(extractJsonField(payload, "id"));
            float x = std::stof(extractJsonField(payload, "x"));
            float y = std::stof(extractJsonField(payload, "y"));
            float z = std::stof(extractJsonField(payload, "z"));
            on_light_move_(id, x, y, z);
        }
    } else if (msg_type == "light_remove") {
        if (on_light_remove_) {
            int id = std::stoi(extractJsonField(payload, "id"));
            on_light_remove_(id);
        }
    } else if (msg_type == "animation_frame") {
        if (on_animation_frame_) {
            float dt = std::stof(extractJsonField(payload, "dt"));
            on_animation_frame_(dt);
        }
    }
}

void WSServer::removeClient(net::SockFd fd) {
    std::lock_guard<std::mutex> lock(clients_mutex_);
    clients_.erase(fd);
}

void WSServer::broadcastText(const std::string& message) {
    std::lock_guard<std::mutex> lock(clients_mutex_);
    for (auto fd : clients_) {
        sendTextFrame(fd, message);
    }
}

void WSServer::broadcastBinary(const std::vector<uint8_t>& data) {
    std::lock_guard<std::mutex> lock(clients_mutex_);
    for (auto fd : clients_) {
        sendBinaryFrame(fd, data);
    }
}
