// HTTP server with the chat page, the part of the OpenAI interface that a chat needs, and the settings of the engine:
//   GET  /engine          the open model, its settings, memory and work so far
//   POST /engine          other settings: model (a file of the folder), memory (bytes, 0: as the program likes), skip,
//                         local, threads, context, power (full, auto or cool, see zd_power). Those that are missing stay.
//                         Only for servers that other computers cannot reach
//   GET  /engine/models   the weight files of the folder
//   GET  /engine/experts  a byte for every expert, see Store::map
//   GET  /library         the models that can be downloaded, and how far the downloads are
//   POST /read            the text of the document or picture in the body, whose name is in the header X-Name (encoded as in
//                         an address). The answer has a line of JSON for every page as soon as it is read, see reader.mm
//   POST /library         {"get": id}: begins a download or goes on with it. With "disk": at most so many bytes stay on the
//                         disk, also of a complete file. {"stop": id}. {"remove": file}: deletes it
// One thread per connection; the scheduler does the work.
#include "server.hpp"
#include "child.hpp"
#include "experts.hpp"
#include "json.hpp"
#include "sha.hpp"
#include <arpa/inet.h>
#include <csignal>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <random>
#include <sys/socket.h>

namespace zd {
namespace {
constexpr size_t HEAD_LIMIT = 16384, BODY_LIMIT = 8 << 20, FILE_LIMIT = 256 << 20; // bytes
constexpr double REQUEST = 30, IDLE = 60;                  // seconds for a whole request, and between two
constexpr std::string_view PAGE_HTML =
#include "page.inc"
    ;

struct Refusal {
    int code;
    std::string text;
};

// A temporary file without a name.
struct Paper {
    int n = -1;

    Paper() {
        const char* const place = std::getenv("TMPDIR");
        std::string path = (place && *place ? std::string(place) : "/tmp") + "/zerodram-XXXXXX";
        n = mkstemp(path.data());
        if (n < 0) throw std::runtime_error("cannot make a temporary file");
        unlink(path.c_str());
        fcntl(n, F_SETFD, FD_CLOEXEC);
    }

    ~Paper() { close(n); }

    Paper(const Paper&) = delete;
    Paper& operator=(const Paper&) = delete;

    void add(std::string_view s) {
        while (!s.empty()) {
            const ssize_t k = write(n, s.data(), s.size());
            if (k < 0 && errno != EINTR) throw std::runtime_error("there is no room for a temporary file");
            s.remove_prefix(size_t(std::max<ssize_t>(k, 0)));
        }
    }
};

struct Request {
    std::string method, path, body;
    std::vector<std::pair<std::string, std::string>> head;
    std::shared_ptr<Paper> file; // instead of the body, for documents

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
    case 409: return "Conflict";
    case 411: return "Length Required";
    case 413: return "Content Too Large";
    case 415: return "Unsupported Media Type";
    case 431: return "Request Header Fields Too Large";
    case 501: return "Not Implemented";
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

    // Reads a request. False: the other side is gone, or said nothing for too long. check: looks at the head before the body
    // is read, and throws if there is no use for it.
    template <class F> bool request(Request& r, const F& check) {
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
        r = {first.substr(0, a), first.substr(a + 1, b - a - 1), {}, {}, nullptr};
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
        const bool document = r.method == "POST" && r.path == "/read";
        if (length > (document ? FILE_LIMIT : BODY_LIMIT)) throw Refusal{413, "the body is too long"};
        check(r);
        if (length && rest.size() < length && lower(std::string(r.get("expect"))) == "100-continue" &&
            !send("HTTP/1.1 100 Continue\r\n\r\n"))
            return false;
        if (document) {
            r.file = std::make_shared<Paper>();
            for (size_t left = length;;) {
                const size_t k = std::min(left, rest.size());
                r.file->add(std::string_view(rest).substr(0, k));
                rest.erase(0, k);
                if (!(left -= k)) return true;
                if (!more(now() + REQUEST)) throw Refusal{408, "the request did not arrive in time"};
            }
        }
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

    bool reply(int code, std::string_view type, std::string_view body, bool keep, const std::string& more = {}) {
        return send("HTTP/1.1 " + std::to_string(code) + ' ' + phrase(code) + "\r\nContent-Type: " + std::string(type) +
                    "\r\nContent-Length: " + std::to_string(body.size()) +
                    "\r\nX-Content-Type-Options: nosniff\r\nCache-Control: no-store\r\n" + more +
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

std::string problem(std::string_view text, int code, std::string_view name = {}) {
    return "{\"error\":{\"message\":" + quote(text) + ",\"type\":\"" +
           (code < 500 ? "invalid_request_error" : "server_error") +
           "\",\"code\":" + (name.empty() ? std::to_string(code) : quote(name)) + "}}";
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

std::string base64(const uint8_t* p, size_t n) {
    constexpr char digit[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string o;
    for (size_t i = 0; i < n; i += 3) {
        const uint32_t x = uint32_t(p[i] << 16 | (i + 1 < n ? p[i + 1] : 0) << 8 | (i + 2 < n ? p[i + 2] : 0));
        for (size_t k = 0; k < 4; k++) o += i + k <= n ? digit[x >> (18 - 6 * k) & 63] : '=';
    }
    return o;
}

// The page may run its own script and nothing else, and it cannot reach other computers. So nothing that a model writes
// can do harm.
const std::string& policy() {
    static const std::string text = [] {
        const auto digest = [](std::string_view tag) {
            const std::string open = "<" + std::string(tag) + ">", shut = "</" + std::string(tag) + ">";
            const size_t a = PAGE_HTML.find(open) + open.size(), b = PAGE_HTML.find(shut, a);
            Sha sha;
            uint8_t d[32];
            sha.add(reinterpret_cast<const uint8_t*>(PAGE_HTML.data()) + a, b - a);
            sha.end(d);
            return "'sha256-" + base64(d, 32) + "'";
        };
        return "Content-Security-Policy: default-src 'none'; connect-src 'self'; img-src data: blob:; style-src " +
               digest("style") + "; script-src " + digest("script") +
               "; frame-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\nReferrer-Policy: no-referrer\r\n"
               "Cross-Origin-Opener-Policy: same-origin\r\nCross-Origin-Resource-Policy: same-origin\r\n";
    }();
    return text;
}

// What a model has written as a page runs in a frame with this one. It belongs to nobody: it cannot see the chat page or its data,
// and it reaches neither this server nor the network.
constexpr std::string_view VIEW_HTML = "<!doctype html><meta charset=\"utf-8\"><script>onmessage = e => {\n"
                                       "  if (e.source !== parent) return;\n"
                                       "  onmessage = null;\n"
                                       "  document.open();\n"
                                       "  document.write(String(e.data));\n"
                                       "  document.close();\n"
                                       "};</script>";
const std::string VIEW_POLICY =
    "Content-Security-Policy: sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval'; style-src "
    "'unsafe-inline'; img-src data: blob:; font-src data:; media-src data: blob:; base-uri 'none'; form-action 'none'; "
    "frame-ancestors 'self'\r\nReferrer-Policy: no-referrer\r\nCross-Origin-Resource-Policy: same-origin\r\n";

// The model of the server. It can be exchanged while the server runs.
class House {
public:
    House(std::unique_ptr<Host> h, const Settings& s, const Site& w, Library& l, bool f)
        : site(w), library(l), fixed(f), host(std::move(h)), settings(host ? host->settings : s) {
        if (host) settings.memory = host->chosen ? 0 : s.memory;
        zd_power(settings.power);
    }

    // Waits while the model is exchanged. Empty: none is open. An exchange waits until nobody holds it any more.
    std::shared_ptr<Host> get() {
        std::unique_lock<std::mutex> g(lock);
        ready.wait(g, [&] { return !busy; });
        if (!host) return nullptr;
        users++;
        return {host.get(), [this](Host*) {
                    std::lock_guard<std::mutex> h(lock);
                    if (!--users) ready.notify_all();
                }};
    }

    bool opening() {
        std::lock_guard<std::mutex> g(lock);
        return busy;
    }

    Settings wanted() {
        std::lock_guard<std::mutex> g(lock);
        return settings;
    }

    // Goes on with the same model.
    void power(int mode) {
        std::lock_guard<std::mutex> g(lock);
        settings.power = mode;
        zd_power(mode);
    }

    // Ends the answers that are being written and opens the model with other settings. If that is not possible, the old
    // one comes back. Without a model: only closes the old one. between: while none is open.
    void change(const Settings& next, const std::function<void()>& between = {}) {
        std::unique_ptr<Host> old;
        {
            std::lock_guard<std::mutex> g(lock);
            if (busy) throw Refusal{409, "another change is on its way"};
            busy = true;
            old = std::move(host);
        }
        std::string error;
        const auto open = [&](const Settings& s) {
            try {
                auto h = std::make_unique<Host>(s, s.limits.sessions);
                h->work();
                return h;
            } catch (const std::exception& e) {
                if (error.empty()) error = e.what();
                return std::unique_ptr<Host>();
            }
        };
        if (old) {
            old->scheduler->end();
            {
                std::unique_lock<std::mutex> g(lock);
                ready.wait(g, [&] { return !users; });
            }
            old->close();
        }
        if (between) between();
        std::unique_ptr<Host> h = next.model.empty() ? nullptr : open(next);
        const bool good = h || next.model.empty();
        if (!good && old) h = open(settings);
        {
            std::lock_guard<std::mutex> g(lock);
            host = std::move(h);
            if (good) settings = next;
            busy = false;
        }
        ready.notify_all();
        if (!good) throw Refusal{400, error};
    }

    const Site& site;
    Library& library;
    const std::string reader = [] { // a program that reads documents, if this build has one
        const std::string path = own_folder() + "/zerodram-reader";
        return access(path.c_str(), X_OK) ? std::string() : path;
    }();
    std::timed_mutex desk; // one document at a time
    const bool fixed; // other computers can reach the server, so its settings stay as they are

private:
    std::mutex lock;
    std::condition_variable ready;
    bool busy = false;
    int users = 0; // of host
    std::unique_ptr<Host> host;
    Settings settings; // as asked for
};

// Answers the requests of one connection.
class Desk {
public:
    Desk(House& h, Line& l) : house(h), site(h.site), line(l) {}

    void run() {
        for (Request r;;) {
            bool keep = true;
            try {
                if (!line.request(r, [&](const Request& head) {
                        guard(head);
                        if ((head.path != "/" && head.path != "/view") || head.method != "GET") login(head);
                    }))
                    return;
                keep = lower(std::string(r.get("connection"))) != "close";
                if (!handle(r, keep)) return;
                if (!keep) return;
            } catch (const Refusal& e) {
                line.reply(e.code, "application/json", problem(e.text, e.code), false);
                return;
            } catch (const std::invalid_argument& e) {
                const char* name = dynamic_cast<const TooLong*>(&e) ? "context_length_exceeded" : "";
                if (!line.reply(400, "application/json", problem(e.what(), 400, name), keep) || !keep) return;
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

    static Json body(const Request& r) {
        if (lower(std::string(r.get("content-type"))).compare(0, 16, "application/json"))
            throw Refusal{415, "the body must be application/json"};
        Json j = Json::parse(r.body);
        if (j.type != Json::MAP) throw Refusal{400, "expected a JSON object"};
        return j;
    }

    bool handle(const Request& r, bool keep) {
        const bool get = r.method == "GET", post = r.method == "POST";
        const std::string& at = r.path;
        const auto json = [&](const std::string& s) { return line.reply(200, "application/json", s, keep); };
        if (at == "/" && get) return line.reply(200, "text/html; charset=utf-8", PAGE_HTML, keep, policy());
        if (at == "/view" && get) return line.reply(200, "text/html; charset=utf-8", VIEW_HTML, keep, VIEW_POLICY);
        const bool chat = at == "/v1/chat/completions", text = at == "/v1/completions";
        if (at == "/engine" && post) change(body(r));
        if (at == "/engine" && (get || post)) return json(engine());
        if (at == "/engine/models" && get) return json(models());
        if (at == "/library" && post) fetch(body(r));
        if (at == "/library" && (get || post)) return json(house.library.describe());
        if (at == "/read" && post) return read(r);
        const bool tokens = at == "/engine/tokens";
        if (at == "/" || at == "/view" || at == "/engine" || at == "/engine/models" || at == "/library" || at == "/read" ||
            (at == "/health" || at == "/v1/models" || at == "/engine/experts" ? !get : (chat || text || tokens) && !post))
            throw Refusal{405, get ? "use POST" : "use GET"};
        if (!chat && !text && !tokens && at != "/health" && at != "/v1/models" && at != "/engine/experts")
            throw Refusal{404, "unknown address"};
        const Json j = post ? body(r) : Json();
        const std::shared_ptr<Host> h = house.get();
        if (at == "/v1/models")
            return json("{\"object\":\"list\",\"data\":[" +
                        (h ? "{\"id\":" + quote(h->name) + ",\"object\":\"model\",\"owned_by\":\"local\"}" : "") + "]}");
        if (!h) throw Refusal{503, "no model is open"};
        if (at == "/health") return json("{\"status\":\"ok\"," + memory_and_work(*h) + "}");
        if (at == "/engine/experts") {
            const zd_model& m = *h->model;
            std::string o(size_t(m.h.layers * (m.h.experts + m.shared)), '\0');
            if (h->model->store) h->model->store->map(reinterpret_cast<uint8_t*>(o.data()));
            return line.reply(200, "application/octet-stream", o, keep);
        }
        if (tokens) return json(count(*h, j));
        return answer(*h, j, chat, keep);
    }

    // The messages of a request.
    static std::vector<Message> conversation(const Json& j) {
        const Json* v = j.get("messages");
        if (!v || v->type != Json::LIST || v->list.empty()) throw Refusal{400, "messages must be a list"};
        std::vector<Message> talk;
        for (auto& x : v->list) {
            const Json* r = x.get("role");
            talk.push_back({r ? r->text == "developer" ? "system" : r->text : "", content(x.get("content"))});
        }
        return talk;
    }

    static bool thinks(const Json& j) {
        const Json* effort = j.get("reasoning_effort");
        return effort && effort->type == Json::TEXT && effort->text != "none";
    }

    // How many tokens some texts have, and a conversation as the model gets it before it answers.
    std::string count(Host& host, const Json& j) {
        const Text& t = host.model->text;
        std::string o = "{";
        if (j.get("messages"))
            o += "\"prompt_tokens\":" + std::to_string(t.prompt(conversation(j), thinks(j), false).size()) + ",";
        o += "\"tokens\":[";
        if (const Json* v = j.get("texts")) {
            if (v->type != Json::LIST) throw Refusal{400, "texts must be a list"};
            std::vector<int64_t> ids;
            for (auto& x : v->list) {
                if (x.type != Json::TEXT) throw Refusal{400, "texts must be a list of texts"};
                ids.clear();
                t.encode(x.text, false, ids);
                o += (o.back() == '[' ? "" : ",") + std::to_string(ids.size());
            }
        }
        return o + "]}";
    }

    std::string engine() {
        const auto n = [](const char* k, int64_t x) { return std::string("\"") + k + "\":" + std::to_string(x); };
        const auto yes = [](bool x) { return x ? "true" : "false"; };
        const bool opening = house.opening();
        const std::shared_ptr<Host> h = opening ? nullptr : house.get();
        const Settings s = h ? h->settings : house.wanted();
        char trade[64];
        std::snprintf(trade, sizeof trade, ",\"skip\":%.4g,\"prefer\":%.4g", h ? double(h->model->skip) : s.skip, s.prefer);
        const std::string& file = s.model;
        Source::Now part;
        const bool some = !file.empty() && access(file.c_str(), F_OK) && Source::look(file, part) && !part.whole;
        return "{\"version\":\"" ZD_VERSION "\",\"opening\":" + std::string(yes(opening)) + ",\"fixed\":" +
               yes(house.fixed) + ",\"reader\":" + yes(!house.reader.empty()) + ",\"computer\":{" + n("memory", installed()) + "},\"settings\":{" +
               n("memory", s.memory) + "," + n("least", h ? h->least : 0) + ",\"automatic\":" +
               yes(h ? h->chosen : !s.memory) + trade + ",\"local\":" + yes(s.local) + "," + n("threads", h ? h->model->threads : s.threads) +
               ",\"power\":" + quote(Power::works() ? POWER_NAME[Power::mode()] : "") + ",\"cool\":" + yes(Power::low()) +
               "," + n("context", h ? h->scheduler->context() : s.limits.context) + "," +
               n("longest", h ? h->scheduler->longest() : 0) + "," + n("sessions", s.limits.sessions) +
               ",\"gpu\":" + yes(h ? bool(h->model->card) : s.gpu >= 0) + ",\"draft\":" + yes(!s.draft.empty()) + ",\"kernels\":" +
               quote(h ? h->model->isa->name : "") + "}," + (some ? n("here", part.done) + "," : "") + "\"model\":" +
               (h ? describe(*h->model, file.substr(file.rfind('/') + 1)) + "," + memory_and_work(*h) : "null") + "}";
    }

    std::string models() {
        std::string o;
        for (auto& f : weight_files(house.library.folder))
            o += (o.empty() ? "" : ",") + ("{\"file\":" + quote(f.file)) + ",\"bytes\":" + std::to_string(f.bytes) + "}";
        return "{\"models\":[" + o + "]}";
    }

    void change(const Json& j) {
        if (house.fixed) throw Refusal{403, "other computers can reach this server, so its settings are fixed"};
        if (const Json* p = j.get("power")) {
            int mode = 0;
            try {
                mode = power_named(p->type == Json::TEXT ? p->text : "");
            } catch (const std::exception& e) { throw Refusal{400, e.what()}; }
            house.power(mode);
            if (j.keys.size() == 1) return; // the model stays open
        }
        Settings s = house.wanted();
        if (const Json* f = j.get("model")) {
            const auto all = weight_files(house.library.folder);
            if (f->type != Json::TEXT ||
                std::none_of(all.begin(), all.end(), [&](const Found& x) { return x.file == f->text; }))
                throw Refusal{404, "there is no such weight file"};
            const std::string path = house.library.folder + "/" + f->text;
            if (path != s.model) s.skip = s.prefer = 0, s.local = false; // they belong to the model
            s.model = path;
        }
        s.memory = int64_t(number(j, "memory", double(s.memory), 0, 1e13));
        if (s.memory && s.memory < 1000000) throw Refusal{400, "memory must be a number of bytes"};
        s.skip = number(j, "skip", s.skip, 0, .12);
        s.prefer = number(j, "prefer", s.prefer, 0, 3);
        if (const Json* v = j.get("local")) s.local = v->type == Json::BOOL && v->yes;
        s.threads = int(number(j, "threads", s.threads, 0, 64));
        s.limits.context = int(number(j, "context", s.limits.context, 0, 1 << 20));
        if (s.model.empty()) throw Refusal{400, "which model?"};
        house.change(s);
    }

    // The text of a document, a line for every page.
    bool read(const Request& r) {
        if (house.reader.empty()) throw Refusal{501, "this program was built without a reader for documents"};
        const std::string_view from = r.get("x-name");
        std::string name; // tells the kind of the file
        for (size_t i = 0; i < from.size() && name.size() < 1024; i++) {
            unsigned c;
            if (from[i] == '%' && i + 2 < from.size() && std::sscanf(std::string(from.substr(i + 1, 2)).c_str(), "%2x", &c) == 1) {
                name += char(c);
                i += 2;
            } else
                name += from[i];
        }
        if (name.empty() || name.find('\0') != name.npos || !r.file) throw Refusal{400, "the file has no name"};
        std::unique_lock<std::timed_mutex> turn(house.desk, std::defer_lock);
        while (!turn.try_lock_for(std::chrono::milliseconds(200)))
            if (line.gone()) return false;
        lseek(r.file->n, 0, SEEK_SET);
        Child reader({house.reader, "./" + name.substr(name.rfind('/') + 1)}, r.file->n);
        if (!line.send("HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nCache-Control: no-store\r\n"
                       "X-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n"))
            return false;
        std::string part(65536, '\0');
        bool any = false, broken = false;
        for (ssize_t k; (k = reader.read(part.data(), part.size(), .2)) != 0;) {
            if (line.gone() || (k > 0 && !line.send(std::string_view(part).substr(0, size_t(k))))) return false;
            if (k > 0) {
                any = true;
                broken = part[size_t(k) - 1] != '\n';
            }
        }
        if (const int e = reader.wait(); e < 0 || !any || broken) // it has crashed
            line.send((broken ? "\n" : "") + std::string("{\"error\":\"this file cannot be read\"}\n"));
        return false;
    }

    void fetch(const Json& j) {
        if (house.fixed) throw Refusal{403, "other computers can reach this server, so its models are fixed"};
        const auto text = [&](const char* k) {
            const Json* v = j.get(k);
            if (v && v->type != Json::TEXT) throw Refusal{400, std::string(k) + " must be text"};
            return v ? v->text : std::string();
        };
        if (const std::string id = text("get"); !id.empty()) {
            const int64_t disk = int64_t(number(j, "disk", 0, 0, 1e13));
            const Offer* const o = house.library.find(id);
            Settings s = house.wanted();
            if (!o || !disk || disk >= o->bytes || s.model != house.library.folder + "/" + o->file || access(s.model.c_str(), F_OK))
                return house.library.get(id, disk);
            return house.change(s, [&] { house.library.get(id, disk); }); // it is open, and will be another file
        }
        if (const std::string id = text("light"); !id.empty()) {
            Slim::Wish w;
            w.bytes = int64_t(number(j, "bytes", 0, 1, 1e13));
            if (!w.bytes) throw Refusal{400, "how many bytes?"};
            if (const Json* k = j.get("kinds"))
                for (const Json& x : k->list) {
                    const int n = x.type == Json::TEXT ? Kinds::find(x.text) : -1;
                    if (n < 0) throw Refusal{400, "there is no such kind of texts"};
                    w.kind[n] = 1;
                }
            // A complete file can stay open until the copy takes its place. What has arrived of a download leaves the disk
            // while the copy grows.
            const Offer* const o = house.library.find(id);
            Settings s = house.wanted();
            if (o && s.model == house.library.folder + "/" + o->file && access(s.model.c_str(), F_OK)) {
                s.model.clear();
                s.skip = s.prefer = 0;
                house.change(s);
            }
            return house.library.light(id, w);
        }
        if (const std::string id = text("stop"); !id.empty()) return house.library.stop(id);
        const std::string file = text("remove");
        if (file.empty()) throw Refusal{400, "get, light, stop or remove?"};
        if (Settings s = house.wanted(); s.model == house.library.folder + "/" + file) { // it is open
            s.model.clear();
            s.skip = s.prefer = 0;
            house.change(s);
        }
        house.library.remove(file);
    }

    bool answer(Host& host, const Json& j, bool chat, bool keep) {
        zd_model* const m = host.model.get();
        Scheduler& scheduler = *host.scheduler;
        Options o = site.defaults;
        o.temperature = number(j, "temperature", o.temperature, 0, 2);
        o.top_p = number(j, "top_p", o.top_p, 0, 1);
        o.top_k = int(number(j, "top_k", o.top_k, 0, 1024));
        const int most = scheduler.context();
        o.limit = int(number(j, "max_tokens", number(j, "max_completion_tokens", most, 0, 1e9), 0, 1e9));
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
        const Json *so = j.get("stream_options"), *user = j.get("user"), *emoji = j.get("emoji");
        const auto yes = [](const Json* v) { return v && v->yes; };
        o.thoughts = int(number(j, "thinking_budget", o.thoughts, 0, 1e9));
        if (emoji && emoji->type == Json::BOOL) emoji->yes ? o.plain.reset() : void(o.plain.emplace());
        const bool stream = yes(j.get("stream")), usage = so && yes(so->get("include_usage")),
                   progress = so && yes(so->get("include_progress")), think = thinks(j);
        bool more = chat && yes(j.get("continue_final_message"));
        std::vector<int64_t> prompt;
        if (chat) {
            const std::vector<Message> talk = conversation(j);
            more = more && talk.back().role == "assistant";
            for (const Message& x : talk)
                if (o.plain && x.role != "assistant") o.plain->allow(x.text);
            prompt = m->text.prompt(talk, think, more);
        } else {
            const Json* p = j.get("prompt");
            if (!p || p->type != Json::TEXT || p->text.empty()) throw Refusal{400, "prompt must be text"};
            m->text.encode(p->text, false, prompt);
        }
        const int total = int(prompt.size());
        int64_t before[12], after[12];
        zd_stats(m, before);
        const int64_t moved = zd_moved(m);
        const auto a = scheduler.ask(std::move(prompt), o, user && user->type == Json::TEXT ? user->text : "");

        struct Cancel {
            Answer& x;

            ~Cancel() { x.cancel(); }
        } cancel{*a};

        const std::string id = (chat ? "chatcmpl-" : "cmpl-") + identity(),
                          kind = chat ? "chat.completion" : "text_completion",
                          top = "{\"id\":\"" + id + "\",\"object\":\"" + kind + (stream && chat ? ".chunk" : "") +
                                "\",\"created\":" + std::to_string(time(nullptr)) + ",\"model\":" + quote(host.name);
        const auto choice = [&](const std::string& body, const char* why) {
            return top + ",\"choices\":[{\"index\":0," + body +
                   ",\"logprobs\":null,\"finish_reason\":" + (why ? "\"" + std::string(why) + "\"" : "null") + "}]";
        };
        const auto count = [&] {
            const auto& n = a->numbers;
            zd_stats(m, after);
            char own[256];
            std::snprintf(own, sizeof own,
                          ",\"zerodram\":{\"first_ms\":%.1f,\"total_ms\":%.1f,\"passes\":%d,\"experts\":%lld,"
                          "\"experts_read\":%lld,\"bytes_read\":%lld}",
                          n.first * 1e3, n.total * 1e3, n.passes, (long long)(after[8] - before[8]),
                          (long long)(after[9] - before[9]), (long long)(zd_moved(m) - moved));
            return "\"usage\":{\"prompt_tokens\":" + std::to_string(n.prompt) +
                   ",\"completion_tokens\":" + std::to_string(n.written) +
                   ",\"total_tokens\":" + std::to_string(n.prompt + n.written) +
                   ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(n.reused) + "}}" + own;
        };
        Thoughts divide(chat && m->text.thinks() && !more, m->text.inside(think));
        std::string text, fresh, thoughts;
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
        const auto piece = [&](const char* key, const std::string& s, const char* why) {
            return line.send("data: " +
                             choice(chat ? "\"delta\":{" + (s.empty() ? "" : std::string("\"") + key + "\":" + quote(s)) + "}"
                                         : "\"text\":" + quote(s),
                                    why) +
                             "}\n\n");
        };
        int shown = -1;
        do {
            state = a->read(fresh, 200);
            if (line.gone()) return false;
            divide.add(fresh, state != Answer::OPEN, thoughts, text);
            fresh.clear();
            if (!stream || state == Answer::FAILED || (state == Answer::CANCELLED && !open)) continue;
            const int done = a->done();
            const bool news = progress && state == Answer::OPEN && done != shown && done < total;
            if (!open && (state != Answer::OPEN || news || !text.empty() || !thoughts.empty()) && !begin()) return false;
            if (news) {
                shown = done;
                if (!line.send("data: " + top + ",\"choices\":[],\"progress\":{\"done\":" + std::to_string(done) +
                               ",\"total\":" + std::to_string(total) + "}}\n\n"))
                    return false;
            }
            if (!thoughts.empty() && !piece("reasoning_content", thoughts, nullptr)) return false;
            if (!text.empty() && !piece("content", text, nullptr)) return false;
            thoughts.clear();
            text.clear();
        } while (state == Answer::OPEN);
        if (state == Answer::FAILED || state == Answer::CANCELLED) {
            const std::string e = problem(state == Answer::FAILED ? a->error : "the model was closed", 503);
            if (open)
                line.send("data: " + e + "\n\n");
            else
                line.reply(503, "application/json", e, false);
            return false;
        }
        const char* why = state == Answer::LENGTH ? "length" : "stop";
        if (stream) {
            piece("content", "", why);
            if (usage) line.send("data: " + top + ",\"choices\":[]," + count() + "}\n\n");
            line.send("data: [DONE]\n\n");
            return false;
        }
        return line.reply(200, "application/json",
                          choice(chat ? "\"message\":{\"role\":\"assistant\",\"content\":" + quote(text) +
                                            (thoughts.empty() ? "" : ",\"reasoning_content\":" + quote(thoughts)) + "}"
                                      : "\"text\":" + quote(text),
                                 why) +
                              "," + count() + "}",
                          keep);
    }

    House& house;
    const Site& site;
    Line& line;
};
} // namespace

void serve(std::unique_ptr<Host> host, const Settings& settings, const Site& site, Library& library,
           const std::atomic<bool>& stop) {
    signal(SIGPIPE, SIG_IGN);
    addrinfo hint{}, *list = nullptr;
    hint.ai_socktype = SOCK_STREAM;
    hint.ai_flags = AI_PASSIVE | AI_NUMERICSERV;
    std::string at = site.host;
    if (at.size() > 2 && at[0] == '[') at = at.substr(1, at.size() - 2);
    need(!getaddrinfo(at.c_str(), std::to_string(site.port).c_str(), &hint, &list) && list, "unknown address");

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
    fcntl(door.n, F_SETFD, FD_CLOEXEC); // not for the programs that are started here
    setsockopt(door.n, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
    need(!bind(door.n, list->ai_addr, list->ai_addrlen) && !listen(door.n, 64), "the address is in use or not allowed");
    if (!site.page.empty()) {
#if defined(__APPLE__)
        launch({"open", site.page});
#else
        launch({"xdg-open", site.page});
#endif
    }
    House house(std::move(host), settings, site, library, !loop);
    std::mutex lock;
    std::condition_variable empty;
    int open = 0;
    while (!stop) {
        pollfd p{door.n, POLLIN, 0};
        if (poll(&p, 1, 200) <= 0) continue;
#if defined(__linux__)
        const int c = accept4(door.n, nullptr, nullptr, SOCK_CLOEXEC);
#else
        const int c = accept(door.n, nullptr, nullptr);
#endif
        if (c < 0) continue;
        fcntl(c, F_SETFD, FD_CLOEXEC);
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
                        Desk(house, l).run();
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
