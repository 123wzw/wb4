#pragma once

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
#else
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#endif

namespace net {

#ifdef _WIN32
    using SockFd = SOCKET;
    const SockFd INVALID_SOCK = INVALID_SOCKET;
    inline void close_socket(SockFd fd) { closesocket(fd); }
    inline int socket_error() { return WSAGetLastError(); }
#else
    using SockFd = int;
    const SockFd INVALID_SOCK = -1;
    inline void close_socket(SockFd fd) { close(fd); }
    inline int socket_error() { return errno; }
#endif

    bool init_network();
    void cleanup_network();

}
