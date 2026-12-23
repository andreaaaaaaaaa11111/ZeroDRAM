// HTTP server with the part of the OpenAI interface that a chat needs. One thread per connection; the scheduler does
// the work.
#include "server.hpp"
#include "json.hpp"
#include <arpa/inet.h>
#include <csignal>
#include <fstream>
#include <netdb.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <random>
#include <sys/socket.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#endif
namespace zd {
namespace {
constexpr size_t HEAD_LIMIT = 16384, BODY_LIMIT = 8 << 20; // bytes
constexpr double REQUEST = 30, IDLE = 60;                  // seconds for a whole request, and between two
#include "page.inc"

struct Refusal {
    int code;
    std::string text;
};

struct Request {
    std::string method, path, body;
    std::vector<std::pair<std::string, std::string>> head;

    std::string_view get(std::string_view k) const {
        for (auto& h : head)
            if (h.first == k) return h.second;
        return {};
    }
};

std::string lower(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = char(c + 32);
    return s;
}

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
    return s;
}

const char* phrase(int c) {
    switch (c) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 411: return "Length Required";
    case 413: return "Content Too Large";
    case 415: return "Unsupported Media Type";
    case 431: return "Request Header Fields Too Large";
    case 503: return "Service Unavailable";
    default: return "Internal Server Error";
    }
}

// One connection.
class Line {
public:
    Line(int s, const std::atomic<bool>& q) : fd(s), quit(q) {}

    ~Line() { close(fd); }

    Line(const Line&) = delete;
    Line& operator=(const Line&) = delete;

    // Reads a request. False: the other side is gone, or said nothing for too long.
    bool request(Request& r) {
        const bool fresh = rest.empty();
        double end = now() + (fresh ? IDLE : REQUEST);
        size_t cut;
        while ((cut = rest.find("\r\n\r\n")) == std::string::npos) {
            if (rest.size() > HEAD_LIMIT) throw Refusal{431, "the header is too long"};
            const bool empty = rest.empty();
            if (!more(end)) {
                if (rest.empty()) return false;
                throw Refusal{408, "the request did not arrive in time"};
            }
            if (empty) end = now() + REQUEST;
        }
        if (cut > HEAD_LIMIT) throw Refusal{431, "the header is too long"};
        const std::string head = rest.substr(0, cut);
        rest.erase(0, cut + 4);
        size_t at = head.find("\r\n");
        const std::string first = head.substr(0, at);
        const size_t a = first.find(' '), b = first.rfind(' ');
        if (a == std::string::npos || a == b || first.compare(b + 1, 7, "HTTP/1."))
            throw Refusal{400, "not an HTTP/1 request"};
        r = {first.substr(0, a), first.substr(a + 1, b - a - 1), {}, {}};
        r.path = r.path.substr(0, r.path.find('?'));
        while (at != std::string::npos) {
            const size_t from = at + 2;
            at = head.find("\r\n", from);
            const std::string l = head.substr(from, at == std::string::npos ? at : at - from);
            const size_t c = l.find(':');
            if (c == std::string::npos || !c || l[0] == ' ' || l[0] == '\t' || l[c - 1] == ' ')
                throw Refusal{400, "malformed header"};
            std::string k = lower(l.substr(0, c));
            if ((k == "content-length" || k == "host") && !r.get(k).empty()) throw Refusal{400, "repeated header"};
            r.head.emplace_back(std::move(k), trim(std::string_view(l).substr(c + 1)));
        }
        if (!r.get("transfer-encoding").empty()) throw Refusal{411, "send the length of the body"};
        const std::string n(r.get("content-length"));
        size_t length = 0;
        if (!n.empty()) {
            if (n.size() > 9 || n.find_first_not_of("0123456789") != std::string::npos)
                throw Refusal{413, "invalid length"};
            length = size_t(std::stoul(n));
        } else if (r.method == "POST")
            throw Refusal{411, "send the length of the body"};
        if (length > BODY_LIMIT) throw Refusal{413, "the body is too long"};
        if (length && rest.size() < length && lower(std::string(r.get("expect"))) == "100-continue" &&
            !send("HTTP/1.1 100 Continue\r\n\r\n"))
            return false;
        while (rest.size() < length)
            if (!more(end)) throw Refusal{408, "the request did not arrive in time"};
        r.body = rest.substr(0, length);
        rest.erase(0, length);
        return true;
    }

    bool send(std::string_view s) {
        const double end = now() + REQUEST;
        while (!s.empty()) {
#if defined(MSG_NOSIGNAL)
            const ssize_t n = ::send(fd, s.data(), s.size(), MSG_NOSIGNAL | MSG_DONTWAIT);
#else
            const ssize_t n = ::send(fd, s.data(), s.size(), MSG_DONTWAIT);
#endif
            if (n > 0) {
                s.remove_prefix(size_t(n));
                continue;
            }
            if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return false;
            if (!ready(POLLOUT, end)) return false;
        }
        return true;
    }

    bool reply(int code, std::string_view type, std::string_view body, bool keep) {
        return send("HTTP/1.1 " + std::to_string(code) + ' ' + phrase(code) + "\r\nContent-Type: " + std::string(type) +
                    "\r\nContent-Length: " + std::to_string(body.size()) +
                    "\r\nX-Content-Type-Options: nosniff\r\nCache-Control: no-store\r\n" +
                    (code == 401 ? "WWW-Authenticate: Bearer\r\n" : "") + (keep ? "" : "Connection: close\r\n") +
                    "\r\n" + std::string(body));
    }

    // The other side has hung up.
    bool gone() {
        if (quit) return true;
        char c;
        const ssize_t n = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
        return n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
    }

private:
    // Waits for data or room, and looks at quit now and then.
    bool ready(short what, double end) {
        for (;;) {
            const double left = end - now();
            if (left <= 0 || quit) return false;
            pollfd p{fd, what, 0};
            const int n = poll(&p, 1, int(std::min(left, .2) * 1000) + 1);
            if (n > 0) return true;
            if (n < 0 && errno != EINTR) return false;
        }
    }

    bool more(double end) {
        for (;;) {
            if (!ready(POLLIN, end)) return false;
            char b[16384];
            const ssize_t n = recv(fd, b, sizeof b, MSG_DONTWAIT);
            if (n > 0) {
                rest.append(b, size_t(n));
                return true;
            }
            if (!n || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) return false;
        }
    }

    int fd;
    const std::atomic<bool>& quit;
    std::string rest;
};

std::string problem(std::string_view text, int code) {
    return "{\"error\":{\"message\":" + quote(text) + ",\"type\":\"" +
           (code < 500 ? "invalid_request_error" : "server_error") + "\",\"code\":" + std::to_string(code) + "}}";
}

// Compares two strings. The time does not tell where they differ.
bool equal(std::string_view a, std::string_view b) {
    unsigned d = a.size() != b.size();
    for (size_t i = 0; i < a.size(); i++) d |= unsigned(uint8_t(a[i]) ^ uint8_t(b.empty() ? 0 : b[i % b.size()]));
    return !d;
}

double number(const Json& j, const char* k, double otherwise, double low, double high) {
    const Json* v = j.get(k);
    if (!v) return otherwise;
    if (v->type != Json::NUMBER || !(v->number >= low && v->number <= high))
        throw Refusal{400, std::string(k) + " must be a number from " + std::to_string(int64_t(low)) + " to " +
                               std::to_string(int64_t(high))};
    return v->number;
}

// The text of a message, which is a string or a list of text parts.
std::string content(const Json* c) {
    if (!c) return {};
    if (c->type == Json::TEXT) return c->text;
    std::string s;
    if (c->type != Json::LIST) throw Refusal{400, "content must be text"};
    for (auto& p : c->list) {
        const Json *t = p.get("type"), *x = p.get("text");
        if (!t || t->text != "text" || !x || x->type != Json::TEXT)
            throw Refusal{400, "only text content is supported"};
        s += x->text;
    }
    return s;
}

std::string identity() {
    static thread_local std::random_device d;
    char b[33];
    for (int i = 0; i < 4; i++) std::snprintf(b + 8 * i, 9, "%08x", unsigned(d()));
    return b;
}

// Answers the requests of one connection.
class Desk {
public:
    Desk(zd_model* model, Scheduler& s, const Site& w, Line& l) : m(model), scheduler(s), site(w), line(l) {}

    void run() {
        for (Request r;;) {
            bool keep = true;
            try {
                if (!line.request(r)) return;
                keep = lower(std::string(r.get("connection"))) != "close";
                if (!handle(r, keep)) return;
                if (!keep) return;
            } catch (const Refusal& e) {
                line.reply(e.code, "application/json", problem(e.text, e.code), false);
                return;
            } catch (const std::invalid_argument& e) {
                if (!line.reply(400, "application/json", problem(e.what(), 400), keep) || !keep) return;
            } catch (const std::exception& e) {
                line.reply(503, "application/json", problem(e.what(), 503), false);
                return;
            }
        }
    }

private:
    // Pages of other sites must not reach a server on this computer.
    void guard(const Request& r) {
        std::string host = lower(std::string(r.get("host")));
        const std::string full = host;
        const size_t c = host.rfind(':');
        if (c != std::string::npos && host.find(']', c) == std::string::npos) host.resize(c);
        const bool local = host == "localhost" || host == "127.0.0.1" || host == "[::1]" || host == lower(site.host);
        if (!local && site.key.empty()) throw Refusal{403, "unknown host name"};
        const std::string origin = lower(std::string(r.get("origin")));
        if (!origin.empty() && origin != "http://" + full && origin != "https://" + full)
            throw Refusal{403, "requests from other sites are not allowed"};
    }

    void login(const Request& r) {
        if (site.key.empty()) return;
        const std::string_view a = r.get("authorization");
        if (a.size() < 7 || lower(std::string(a.substr(0, 7))) != "bearer " || !equal(trim(a.substr(7)), site.key))
            throw Refusal{401, "wrong or missing key"};
    }

    bool handle(const Request& r, bool keep) {
        guard(r);
        const bool get = r.method == "GET";
        if (r.path == "/" && get) return line.reply(200, "text/html; charset=utf-8", PAGE_HTML, keep);
        login(r);
        if (r.path == "/health" && get) return line.reply(200, "application/json", report(m, scheduler), keep);
        const std::string card = "{\"id\":" + quote(site.name) + ",\"object\":\"model\",\"owned_by\":\"local\"}";
        if (r.path == "/v1/models" && get)
            return line.reply(200, "application/json", "{\"object\":\"list\",\"data\":[" + card + "]}", keep);
        const bool chat = r.path == "/v1/chat/completions";
        if (!chat && r.path != "/v1/completions")
            throw Refusal{r.path == "/" || r.path == "/health" || r.path == "/v1/models" ? 405 : 404,
                          "unknown address"};
        if (r.method != "POST") throw Refusal{405, "use POST"};
        if (lower(std::string(r.get("content-type"))).compare(0, 16, "application/json"))
            throw Refusal{415, "the body must be application/json"};
        return answer(Json::parse(r.body), chat, keep);
    }

    bool answer(const Json& j, bool chat, bool keep) {
        if (j.type != Json::MAP) throw Refusal{400, "expected a JSON object"};
        Options o = site.defaults;
        o.temperature = number(j, "temperature", o.temperature, 0, 2);
        o.top_p = number(j, "top_p", o.top_p, 0, 1);
        o.top_k = int(number(j, "top_k", o.top_k, 0, 1024));
        const int most = scheduler.context();
        o.limit = int(number(j, "max_tokens", number(j, "max_completion_tokens", most, 1, 1e9), 1, 1e9));
        const Json* seed = j.get("seed");
        o.seed = seed ? uint64_t(int64_t(number(j, "seed", 0, -9e15, 9e15)))
                      : std::random_device{}() | uint64_t(std::random_device{}()) << 32;
        if (const Json* s = j.get("stop")) {
            if (s->type == Json::TEXT)
                o.stop = {s->text};
            else if (s->type == Json::LIST && s->list.size() <= 4)
                for (auto& x : s->list) {
                    if (x.type != Json::TEXT) throw Refusal{400, "stop must be text"};
                    o.stop.push_back(x.text);
                }
            else
                throw Refusal{400, "stop must be text or up to 4 texts"};
            for (auto& x : o.stop)
                if (x.size() > 256) throw Refusal{400, "a stop text is too long"};
        }
        if (number(j, "n", 1, 1, 1e9) != 1) throw Refusal{400, "only n = 1 is supported"};
        for (const char* k : {"tools", "functions", "logprobs", "response_format", "audio"})
            if (const Json* v = j.get(k);
                v && !(v->type == Json::BOOL && !v->yes) && !(v->type == Json::LIST && v->list.empty()))
                throw Refusal{400, std::string(k) + " is not supported"};
        const Json *st = j.get("stream"), *so = j.get("stream_options"),
                   *usage = so ? so->get("include_usage") : nullptr, *user = j.get("user");
        const bool stream = st && st->yes;
        std::vector<int64_t> prompt;
        if (chat) {
            const Json* v = j.get("messages");
            if (!v || v->type != Json::LIST || v->list.empty()) throw Refusal{400, "messages must be a list"};
            for (size_t i = 0; i < v->list.size(); i++) {
                const Json* r = v->list[i].get("role");
                std::string role = r ? r->text : "";
                if (role == "developer") role = "system";
                if (role != "system" && role != "user" && role != "assistant")
                    throw Refusal{400, "the role must be system, user or assistant"};
                if (!i && role != "system") m->text.message("system", m->text.system(), prompt);
                m->text.message(role, content(v->list[i].get("content")), prompt);
            }
            m->text.answer(prompt);
        } else {
            const Json* p = j.get("prompt");
            if (!p || p->type != Json::TEXT || p->text.empty()) throw Refusal{400, "prompt must be text"};
            m->text.encode(p->text, false, prompt);
        }
        const auto a = scheduler.ask(std::move(prompt), o, user && user->type == Json::TEXT ? user->text : "");

        struct Cancel {
            Answer& x;

            ~Cancel() { x.cancel(); }
        } cancel{*a};

        const std::string id = (chat ? "chatcmpl-" : "cmpl-") + identity(),
                          kind = chat ? "chat.completion" : "text_completion",
                          top = "{\"id\":\"" + id + "\",\"object\":\"" + kind + (stream && chat ? ".chunk" : "") +
                                "\",\"created\":" + std::to_string(time(nullptr)) + ",\"model\":" + quote(site.name);
        const auto choice = [&](const std::string& body, const char* why) {
            return top + ",\"choices\":[{\"index\":0," + body +
                   ",\"logprobs\":null,\"finish_reason\":" + (why ? "\"" + std::string(why) + "\"" : "null") + "}]";
        };
        const auto count = [&] {
            const auto& n = a->numbers;
            return "\"usage\":{\"prompt_tokens\":" + std::to_string(n.prompt) +
                   ",\"completion_tokens\":" + std::to_string(n.written) +
                   ",\"total_tokens\":" + std::to_string(n.prompt + n.written) +
                   ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(n.reused) + "}}";
        };
        std::string text;
        Answer::State state;
        bool open = false;
        const auto begin = [&] {
            open = true;
            return line.send(
                       "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: "
                       "no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n") &&
                   (!chat ||
                    line.send("data: " + choice("\"delta\":{\"role\":\"assistant\",\"content\":\"\"}", nullptr) +
                              "}\n\n"));
        };
        const auto piece = [&](const std::string& s, const char* why) {
            return line.send("data: " +
                             choice(chat ? "\"delta\":{" + (s.empty() ? "" : "\"content\":" + quote(s)) + "}"
                                         : "\"text\":" + quote(s),
                                    why) +
                             "}\n\n");
        };
        do {
            state = a->read(text, 200);
            if (line.gone()) return false;
            if (!stream || state == Answer::FAILED || (state == Answer::CANCELLED && !open)) continue;
            if (!open && (state != Answer::OPEN || !text.empty()) && !begin()) return false;
            if (!text.empty()) {
                if (!piece(text, nullptr)) return false;
                text.clear();
            }
        } while (state == Answer::OPEN);
        if (state == Answer::FAILED || state == Answer::CANCELLED) {
            const std::string e = problem(state == Answer::FAILED ? a->error : "the server is stopping", 503);
            if (open)
                line.send("data: " + e + "\n\n");
            else
                line.reply(503, "application/json", e, false);
            return false;
        }
        const char* why = state == Answer::LENGTH ? "length" : "stop";
        if (stream) {
            piece("", why);
            if (usage && usage->yes) line.send("data: " + top + ",\"choices\":[]," + count() + "}\n\n");
            line.send("data: [DONE]\n\n");
            return false;
        }
        return line.reply(200, "application/json",
                          choice(chat ? "\"message\":{\"role\":\"assistant\",\"content\":" + quote(text) + "}"
                                      : "\"text\":" + quote(text),
                                 why) +
                              "," + count() + "}",
                          keep);
    }

    zd_model* m;
    Scheduler& scheduler;
    const Site& site;
    Line& line;
};
} // namespace

#if defined(__APPLE__)
static task_vm_info_data_t memory() {
    task_vm_info_data_t v;
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&v), &n) != KERN_SUCCESS) {
        v.phys_footprint = uint64_t(-1);
        v.ledger_phys_footprint_peak = -1;
    }
    return v;
}

int64_t footprint() { return int64_t(memory().phys_footprint); }

int64_t footprint_peak(const zd_model*) { return memory().ledger_phys_footprint_peak; }
#else
static int64_t memory(std::string_view key) {
    std::ifstream f("/proc/self/status");
    std::string k;
    int64_t v;
    while (f >> k) {
        if (k == key && f >> v) return v * 1024;
        f.ignore(1000, '\n');
    }
    return -1;
}

int64_t footprint() { return memory("RssAnon:"); }

int64_t footprint_peak(const zd_model* m) { return m->feed ? memory("VmHWM:") : -1; }
#endif

std::string report(zd_model* m, Scheduler& s) {
    int64_t v[8], d[8] = {};
    zd_stats(m, v);
    if (s.helper()) zd_stats(s.helper(), d);
    const auto t = s.totals();
    const auto n = [](const char* k, int64_t x) { return std::string("\"") + k + "\":" + std::to_string(x); };
    return "{\"status\":\"ok\",\"memory\":{" + n("process", footprint()) + "," + n("process_peak", footprint_peak(m)) +
           "," + n("weights_file", v[0] + d[0]) + "," + n("weights_held", v[5] + d[5]) + "," +
           n("conversations", t.cache) + ",\"conversations_on_disk\":" + (m->spill ? "true" : "false") + "," +
           n("scratch_reserved", v[1] + d[1]) + "},\"sessions\":{" + n("open", t.sessions) + "," +
           n("active", t.active) + "," + n("waiting", t.waiting) + "},\"work\":{" + n("answers", t.answers) + "," +
           n("tokens", t.written) + "," + n("passes", t.passes) + "," + n("guessed", t.guessed) + "," +
           n("right", t.right) + "," + n("drafted", t.drafted) + "," + n("drafted_right", t.drafted_right) + "," +
           n("reused", t.reused) + "}}";
}

void serve(zd_model* m, Scheduler& scheduler, const Site& site, const std::atomic<bool>& stop) {
    need(m->text.ready(), "the weight file has no tokenizer");
    signal(SIGPIPE, SIG_IGN);
    addrinfo hint{}, *list = nullptr;
    hint.ai_socktype = SOCK_STREAM;
    hint.ai_flags = AI_PASSIVE | AI_NUMERICSERV;
    std::string host = site.host;
    if (host.size() > 2 && host[0] == '[') host = host.substr(1, host.size() - 2);
    need(!getaddrinfo(host.c_str(), std::to_string(site.port).c_str(), &hint, &list) && list, "unknown address");

    struct Free {
        addrinfo* p;

        ~Free() { freeaddrinfo(p); }
    } f{list};

    bool loop = true;
    for (auto* a = list; a; a = a->ai_next)
        loop &= a->ai_family == AF_INET
                    ? ntohl(reinterpret_cast<sockaddr_in*>(a->ai_addr)->sin_addr.s_addr) >> 24 == 127
                    : a->ai_family == AF_INET6 &&
                          IN6_IS_ADDR_LOOPBACK(&reinterpret_cast<sockaddr_in6*>(a->ai_addr)->sin6_addr);
    need(loop || !site.key.empty(), "an address that other computers can reach needs a key: set ZERODRAM_KEY");

    struct Door {
        int n;

        ~Door() {
            if (n >= 0) close(n);
        }
    } door{socket(list->ai_family, SOCK_STREAM, 0)};

    const int on = 1;
    need(door.n >= 0, "no socket");
    setsockopt(door.n, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
    need(!bind(door.n, list->ai_addr, list->ai_addrlen) && !listen(door.n, 64), "the address is in use or not allowed");
    std::mutex lock;
    std::condition_variable empty;
    int open = 0;
    while (!stop) {
        pollfd p{door.n, POLLIN, 0};
        if (poll(&p, 1, 200) <= 0) continue;
        const int c = accept(door.n, nullptr, nullptr);
        if (c < 0) continue;
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &on, sizeof on);
#if defined(SO_NOSIGPIPE)
        setsockopt(c, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof on);
#endif
        {
            std::lock_guard<std::mutex> g(lock);
            if (open >= site.connections) {
                Line l(c, stop);
                l.reply(503, "application/json", problem("too many connections", 503), false);
                continue;
            }
            open++;
        }
        try {
            std::thread([&, c] {
                {
                    Line l(c, stop);
                    try {
                        Desk(m, scheduler, site, l).run();
                    } catch (...) {}
                }
                std::lock_guard<std::mutex> g(lock);
                open--;
                empty.notify_all();
            }).detach();
        } catch (...) {
            close(c);
            std::lock_guard<std::mutex> g(lock);
            open--;
        }
    }
    // Every connection looks at stop.
    std::unique_lock<std::mutex> g(lock);
    empty.wait(g, [&] { return !open; });
}
} // namespace zd
