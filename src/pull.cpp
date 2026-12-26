// See pull.hpp.
#include "pull.hpp"
#include "child.hpp"
#include "zerodram.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

namespace zd {
bool Pull::operator()(int64_t& at, int64_t end, const std::function<bool()>& go, const std::function<void(const char*, int64_t)>& take,
                      const std::function<int()>& most, std::string& why) const {
    const auto begins = [](const std::string& s, const char* with) { return !s.compare(0, std::strlen(with), with); };
    std::vector<char> block(256 << 10);
    for (int tries = 0;;) {
        const int64_t before = at;
        Child curl({"curl", "-q", "--fail", "--location", "--max-redirs", "8", "--silent", "--show-error", "--include",
                    "--suppress-connect-headers", "--connect-timeout", "20", "--speed-limit", "1", "--speed-time", "60", "--proto",
                    begins(url, "https:") ? "=https" : "=http", "--user-agent", "zerodram/" ZD_VERSION, "--range",
                    std::to_string(at) + "-" + std::to_string(end - 1), "--output", "-", "--url", url});
        std::string head;
        bool body = false;
        int status = 0;
        while (at < end) {
            if (!go()) {
                curl.stop();
                why.clear();
                return false;
            }
            const ssize_t k = curl.read(block.data(), block.size(), .25);
            if (!k) break;
            if (k < 0) continue;
            int64_t n = k;
            if (!body) {
                head.append(block.data(), size_t(n));
                size_t stop;
                while ((stop = head.find("\r\n\r\n")) != head.npos) {
                    status = head.size() > 12 && begins(head, "HTTP/") ? std::atoi(head.c_str() + head.find(' ')) : 0;
                    if (status >= 200 && status < 300) break;
                    head.erase(0, stop + 4); // a redirection
                }
                if (stop == head.npos) {
                    if (head.size() > 1 << 18) throw std::runtime_error("the server does not send a file");
                    continue;
                }
                std::string lines = head.substr(0, stop);
                for (char& c : lines) c = char(std::tolower(static_cast<unsigned char>(c)));
                long long a = -1, z = -1, size = -1;
                if (const size_t r = lines.find("\r\ncontent-range:"); r != lines.npos)
                    std::sscanf(lines.c_str() + r + 16, " bytes %lld-%lld/%lld", &a, &z, &size);
                if (status != 206 || a != at) throw std::runtime_error("this server cannot send parts of a file");
                if (size != bytes) throw std::runtime_error("the file on the server is another one");
                body = true;
                std::memmove(block.data(), head.data() + stop + 4, size_t(n = int64_t(head.size() - stop - 4)));
            }
            if (!(n = std::min(n, end - at))) continue;
            take(block.data(), n);
            at += n;
        }
        if (at == end) {
            curl.stop();
            return true;
        }
        const int result = curl.wait();
        tries = at > before ? 0 : tries + 1;
        why = curl.words.substr(0, curl.words.find('\n'));
        if (begins(why, "curl: ")) why.erase(0, 6);
        if (why.empty()) why = "the connection has ended";
        const bool busy = why.find("error: 429") != why.npos || why.find("error: 5") != why.npos;
        if ((result == 22 && !busy) || tries >= most()) return false;
        for (int i = 0; i < 4 << std::min(tries, 5) && go(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }
}
} // namespace zd
