// The zerodram program.
#include "json.hpp"
#include "cipher.hpp"
#include "server.hpp"
#include <csignal>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
using namespace zd;

namespace {
constexpr char HELP[] = R"(zerodram chat  MODEL [options]          talk in the terminal
zerodram run   MODEL [options] [TEXT]   answer once: TEXT, or what comes from standard input
zerodram serve MODEL [options]          OpenAI-style server and a chat page, for this computer only
zerodram bench MODEL [options]          speed and memory
zerodram info  MODEL                    what the file holds
zerodram version

--memory MB       limit for the whole program, with the same results: weights that do not fit are read from
                  the file again and again, conversations stay in a temporary file, encrypted with a key
                  that exists only in memory. Models with experts use it only when the limit has no more room.
                  Without a limit the system keeps the weight file in its cache, or half of the memory of the
                  computer is used if the file is larger than that
--ram-only        with --memory: conversations stay in memory, on top of the limit
--gpu             large models: an NVIDIA GPU computes, with the same results. --gpu=1: the second one
--gpu-memory MB   limit for what is on the GPU. Weights that do not fit are copied to it when they are needed
--skip X          models with experts: those whose share in a result is less than X, up to 0.12, are left out.
                  Fewer weights are read, so answers are faster with little memory, but not as good. The only
                  option that changes them. The file names a share as well, and the larger one counts
--draft MODEL     a smaller model with the same tokens writes ahead, and MODEL checks many tokens in one pass:
                  the same answers with fewer reads of its weights. For chat, run and serve
--threads N       threads that work on a pass (4 to 8, by the cores and the memory)
--context N       longest conversation in tokens (what the model allows)
--system TEXT     instruction for the model
--temperature X   0: always the best token (0.2)      --top-p X (0.9)   --top-k N (40)
--seed N          same seed, same answer              --max-tokens N    --stop TEXT
--raw             run: continue the text instead of answering
--port N (8080)   --host ADDRESS (127.0.0.1)          --sessions N (8)  --cache MB (1024)
                  serve: conversations at once, memory for all of them. ZERODRAM_KEY: key that clients must send
--json            run, bench, info: for programs
)";
std::atomic<bool> stopped{false};

void on_signal(int) { stopped = true; }

struct Usage {
    std::string text;
};

struct Arguments {
    std::string command, model, draft, system, text;
    Options o;
    Scheduler::Limits limits;
    Site site;
    int threads = 0, gpu = -1;
    int64_t memory = 0, gpu_memory = 0;
    double skip = 0;
    bool raw = false, json = false, seeded = false, ram = false;

    Arguments(int n, char** v) {
        std::vector<std::string> free;
        bool options = true;
        const auto number = [](const std::string& k, const std::string& s, double low, double high) {
            char* e = nullptr;
            const double x = std::strtod(s.c_str(), &e);
            if (s.empty() || *e || !(x >= low && x <= high)) {
                char range[64];
                std::snprintf(range, sizeof range, " needs a number from %.7g to %.7g", low, high);
                throw Usage{k + range};
            }
            return x;
        };
        for (int i = 1; i < n; i++) {
            std::string k = v[i];
            if (!options || k.size() < 2 || k.compare(0, 2, "--")) {
                free.push_back(k);
                continue;
            }
            if (k == "--") {
                options = false;
                continue;
            }
            if (k == "--help" || k == "--version") {
                command = k.substr(2);
                return;
            }
            if (k == "--raw") {
                raw = true;
                continue;
            }
            if (k == "--json") {
                json = true;
                continue;
            }
            if (k == "--ram-only") {
                ram = true;
                continue;
            }
            if (k == "--gpu") {
                gpu = 0;
                continue;
            }
            std::string x;
            if (const size_t e = k.find('='); e != std::string::npos) {
                x = k.substr(e + 1);
                k.resize(e);
            } else if (i + 1 < n)
                x = v[++i];
            else
                throw Usage{k + " needs a value"};
            if (k == "--memory")
                memory = int64_t(number(k, x, 1, 1e6) * 1e6);
            else if (k == "--gpu") // with a number
                gpu = int(number(k, x, 0, 63));
            else if (k == "--gpu-memory")
                gpu_memory = int64_t(number(k, x, 1, 1e6) * 1e6);
            else if (k == "--skip")
                skip = number(k, x, 0, .12);
            else if (k == "--threads")
                threads = int(number(k, x, 1, 64));
            else if (k == "--context")
                limits.context = int(number(k, x, 16, 1 << 20));
            else if (k == "--system")
                system = x;
            else if (k == "--draft")
                draft = x;
            else if (k == "--temperature")
                o.temperature = number(k, x, 0, 2);
            else if (k == "--top-p")
                o.top_p = number(k, x, 0, 1);
            else if (k == "--top-k")
                o.top_k = int(number(k, x, 0, 1024));
            else if (k == "--seed") {
                o.seed = uint64_t(number(k, x, 0, 9e15));
                seeded = true;
            } else if (k == "--max-tokens")
                o.limit = int(number(k, x, 1, 1 << 20));
            else if (k == "--stop")
                o.stop.push_back(x);
            else if (k == "--port")
                site.port = int(number(k, x, 1, 65535));
            else if (k == "--host")
                site.host = x;
            else if (k == "--sessions")
                limits.sessions = int(number(k, x, 1, 128));
            else if (k == "--cache")
                limits.cache = int64_t(number(k, x, 1, 1e6) * 1e6);
            else
                throw Usage{"unknown option " + k};
        }
        if (free.empty() || free[0] == "help" || free[0] == "version") {
            command = free.empty() ? "help" : free[0];
            return;
        }
        command = free[0];
        if (free.size() < 2) throw Usage{"which weight file?"};
        model = free[1];
        for (size_t i = 2; i < free.size(); i++) text += (i > 2 ? " " : "") + free[i];
        if (!text.empty() && command != "run") throw Usage{"unexpected " + free[2]};
        if (!draft.empty() && (command == "info" || command == "bench"))
            throw Usage{"--draft is for chat, run and serve"};
    }
};

std::string size(int64_t b) {
    char s[32];
    std::snprintf(s, sizeof s, b < 9950000 ? "%.1f MB" : "%.0f MB", double(b) / 1e6);
    return s;
}

int64_t file_size(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    return f ? int64_t(f.tellg()) : 0;
}

// Memory of this computer, 0 if it is not known.
int64_t installed() {
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGESIZE);
    return pages > 0 && page > 0 ? int64_t(pages) * page : 0;
}

struct Message {
    std::string role, text;
};

std::vector<int64_t> prompt(const zd_model* m, const std::string& system, const std::vector<Message>& v) {
    std::vector<int64_t> t;
    if (system.empty())
        m->text.begin(t);
    else
        m->text.message("system", system, t);
    for (auto& x : v) m->text.message(x.role, x.text, t);
    m->text.answer(t);
    return t;
}

// Writes an answer to standard output, until it ends or the user interrupts it.
Answer::State write(Answer& a, std::string* all) {
    for (std::string s;; s.clear()) {
        const auto state = a.read(s, 100);
        if (stopped.exchange(false)) a.cancel();
        const std::string t = valid(s);
        std::fwrite(t.data(), 1, t.size(), stdout);
        std::fflush(stdout);
        if (all) *all += s;
        if (state != Answer::OPEN) return state;
    }
}

void memory(zd_model* m, Scheduler& s, FILE* f) {
    int64_t v[12];
    zd_stats(m, v);
    const auto t = s.totals();
    const int64_t most = footprint_peak(m);
    std::fprintf(f, "memory of this program: %s now, %s at most so far. Weights: %s. Conversations: %s%s\n",
                 size(footprint()).c_str(), most < 0 ? "unknown" : size(most).c_str(),
                 v[5] ? (size(v[5]) + " of " + size(v[0])).c_str()
                      : ("the file of " + size(v[0]) + " is in the cache of the system").c_str(),
                 size(t.cache).c_str(), m->spill ? " in an encrypted temporary file" : "");
}

int chat(zd_model* m, zd_model* d, Arguments& a) {
    Scheduler::Limits l = a.limits;
    l.sessions = 1;
    Scheduler s(m, l, d);
    std::vector<Message> talk;
    const bool person = isatty(0);
    if (person)
        std::fprintf(stderr,
                     "%s\nCtrl-C stops an answer. /reset starts again, /memory shows the memory, /exit leaves.\n",
                     a.site.name.c_str());
    for (std::string line;;) {
        if (person) {
            std::fputs("\n> ", stderr);
        }
        if (!std::getline(std::cin, line)) {
            if (person) std::fputs("\n", stderr);
            return 0;
        }
        line = valid(line);
        if (line.empty()) continue;
        if (line == "/exit") return 0;
        if (line == "/reset") {
            talk.clear();
            continue;
        }
        if (line == "/memory") {
            memory(m, s, stderr);
            continue;
        }
        talk.push_back({"user", line});
        std::vector<int64_t> p;
        // Forget the oldest question and answer.
        while ((p = prompt(m, a.system, talk)).size() + std::min(a.o.limit, s.context() / 4) >= size_t(s.context()) &&
               talk.size() > 1)
            talk.erase(talk.begin(), talk.begin() + std::min<int64_t>(2, int64_t(talk.size()) - 1));
        Options o = a.o;
        if (!a.seeded) o.seed = std::random_device{}();
        std::string text;
        try {
            const auto x = s.ask(std::move(p), o);
            const auto state = write(*x, &text);
            const auto& n = x->numbers;
            std::fputs("\n", stdout);
            if (state == Answer::FAILED)
                std::fprintf(stderr, "%s\n", x->error.c_str());
            else if (person)
                std::fprintf(stderr,
                             "[%d tokens in %d passes, %.0f per second, first after %.0f ms, %d of %d tokens of the "
                             "conversation reused]\n",
                             n.written, n.passes,
                             n.written > 1 ? (n.written - 1) / std::max(1e-9, n.total - n.first) : 0., n.first * 1e3,
                             n.reused, n.prompt);
        } catch (const std::invalid_argument& e) {
            std::fprintf(stderr, "%s\n", e.what());
            talk.pop_back();
            continue;
        }
        talk.push_back({"assistant", text});
    }
}

int run(zd_model* m, zd_model* d, Arguments& a) {
    if (a.text.empty()) {
        std::stringstream s;
        s << std::cin.rdbuf();
        a.text = s.str();
    }
    need(!a.text.empty(), "nothing to answer");
    Scheduler::Limits l = a.limits;
    l.sessions = 1;
    Scheduler s(m, l, d);
    std::vector<int64_t> p;
    if (a.raw)
        m->text.encode(valid(a.text), false, p);
    else
        p = prompt(m, a.system, {{"user", valid(a.text)}});
    Options o = a.o;
    if (!a.seeded) o.seed = std::random_device{}();
    const auto x = s.ask(std::move(p), o);
    if (a.json) {
        std::string t;
        Answer::State state;
        while ((state = x->read(t, 100)) == Answer::OPEN)
            if (stopped.exchange(false)) x->cancel();
        const auto& n = x->numbers;
        const auto w = s.totals();
        int64_t v[12];
        zd_stats(m, v);
        std::printf(
            "{\"text\":%s,\"state\":\"%s\",\"prompt_tokens\":%d,\"tokens\":%d,\"passes\":%d,\"guessed\":%lld,\"right\":"
            "%lld,\"drafted\":%lld,\"drafted_right\":%lld,\"first_ms\":%.1f,\"tokens_per_second\":%.2f,"
            "\"process_bytes\":%lld,\"process_peak\":%lld,\"experts\":%lld,\"experts_read\":%lld,\"gpu_bytes\":%lld,"
            "\"experts_copied\":%lld}\n",
            quote(valid(t)).c_str(),
            state == Answer::STOP        ? "stop"
            : state == Answer::LENGTH    ? "length"
            : state == Answer::CANCELLED ? "cancelled"
                                         : "failed",
            n.prompt, n.written, n.passes, (long long)w.guessed, (long long)w.right, (long long)w.drafted,
            (long long)w.drafted_right, n.first * 1e3,
            n.written > 1 ? (n.written - 1) / std::max(1e-9, n.total - n.first) : 0., (long long)footprint(),
            (long long)footprint_peak(m), (long long)v[8], (long long)v[9], (long long)v[10], (long long)v[11]);
        return state == Answer::FAILED;
    }
    const auto state = write(*x, nullptr);
    std::fputs("\n", stdout);
    if (state == Answer::FAILED) {
        std::fprintf(stderr, "zerodram: %s\n", x->error.c_str());
        return 1;
    }
    return state == Answer::CANCELLED ? 130 : 0;
}

int server(zd_model* m, zd_model* d, Arguments& a) {
    if (const char* k = std::getenv("ZERODRAM_KEY")) a.site.key = k;
    a.site.defaults = a.o;
    Scheduler s(m, a.limits, d);
    std::fprintf(stderr, "%s\nhttp://%s:%d  (chat page and /v1/chat/completions). Ctrl-C ends.\n", a.site.name.c_str(),
                 a.site.host == "0.0.0.0" ? "localhost" : a.site.host.c_str(), a.site.port);
    serve(m, s, a.site, stopped);
    return 0;
}

constexpr const char* KIND_NAME[] = {"exact", "compact", "large"};

int info(zd_model* m, const Arguments& a) {
    const auto& h = m->h;
    if (a.json) {
        std::printf(
            "{\"file\":%s,\"kind\":\"%s\",\"storage\":\"%s\",\"bytes\":%lld,\"layers\":%lld,\"dim\":%lld,\"vocab\":%"
            "lld,\"positions\":%lld,\"tokenizer\":%s,\"guesses\":%u,\"note\":%s}\n",
            quote(a.model).c_str(), KIND_NAME[h.kind], h.storage ? "coded" : "plain", (long long)h.bytes,
            (long long)h.layers, (long long)h.dim, (long long)h.vocab, (long long)h.positions,
            m->text.ready() ? "true" : "false", m->guesses.entries, m->note.empty() ? "null" : m->note.c_str());
        return 0;
    }
    const double heads = double((h.heads + h.kv) * m->hd), E = double(h.experts),
                 weights = double(h.dim) * double(h.vocab) * (h.first.tree ? 2 : 1) +
                           double(h.layers) * double(h.dim) *
                               (2 * heads + 3 * double(h.hidden) * (E > 0 ? E : 1) + E);
    int64_t v[13];
    zd_info(m, v);
    std::printf(
        "%s\n%s weights, %s storage: %s, %.2f bits per weight (%.1f million weights)\n%lld layers of %lld dimensions, "
        "%lld tokens, up to %lld positions\none conversation: %s%.0f bytes per token\nkernels: %s. checksum verified\n",
        a.model.c_str(), h.kind ? KIND_NAME[h.kind] : "exact INT8", h.storage ? "coded" : "plain", size(h.bytes).c_str(),
        double(h.bytes) * 8 / weights, weights / 1e6, (long long)h.layers, (long long)h.dim, (long long)h.vocab,
        (long long)h.positions, h.kind ? "" : "about ", double(v[9]) / 32, m->isa->name);
    if (h.experts)
        std::printf("%lld experts in every layer, a token uses %s%lld of them\n", (long long)h.experts,
                    m->skip > 0 ? "up to " : "", (long long)h.top);
    if (m->guesses.pages)
        std::printf("table of likely next tokens: %u entries, %s of the file\n", m->guesses.entries,
                    size(h.bytes - int64_t(h.guess) * GuessFile::PAGE).c_str());
    if (!m->note.empty()) std::printf("%s\n", m->note.c_str());
    return 0;
}

int bench(zd_model* m, const Arguments& a, double opening) {
    const int context = int(std::min<int64_t>(m->h.positions, a.limits.context ? a.limits.context : 2048)),
              D = int(m->h.dim);
    std::vector<int64_t> t(static_cast<size_t>(context));
    std::vector<float> h(static_cast<size_t>(D));
    uint64_t z = 1;
    for (auto& x : t) {
        z = z * 6364136223846793005ull + 1442695040888963407ull;
        x = 17 + int64_t((z >> 33) % uint64_t(m->h.vocab - 17));
    }
    zd_session* s = zd_session_open(m, context);
    need(s, zd_error());

    struct Close {
        zd_session* s;

        ~Close() { zd_session_close(s); }
    } c{s};

    const auto ok = [](int status) { need(!status, zd_error()); };
    const auto best = [&](int rounds, auto&& f) {
        double b = 1e9;
        for (int i = 0; i < rounds && !stopped; i++) {
            const double t0 = now();
            f();
            b = std::min(b, now() - t0);
        }
        return b * 1e3;
    };
    // The model writes. Which experts are in memory depends on what it has written, so they get some tokens before.
    const int first = m->h.experts ? 100 : 0, count = first + 40;
    const auto step = [&](int at) {
        ok(zd_truncate(s, 0));
        ok(zd_append(s, t.data(), at, ZD_ROW, h.data(), nullptr));
        std::vector<double> d;
        uint32_t id;
        float score;
        ok(zd_select(m, h.data(), 1, 1, 1, &id, &score));
        for (int i = 0; i < count && at + i < context && !stopped; i++) {
            const int64_t token = id;
            const double t0 = now();
            ok(zd_append(s, &token, 1, ZD_ROW, h.data(), nullptr));
            ok(zd_select(m, h.data(), 1, 1, 1, &id, &score));
            if (i >= first) d.push_back(now() - t0);
        }
        std::sort(d.begin(), d.end());
        return d.empty() ? 0. : d[d.size() / 2] * 1e3;
    };
    const int n = std::clamp(context - count, 1, 1024);
    const double prompt = best(3, [&] {
        ok(zd_truncate(s, 0));
        ok(zd_append(s, t.data(), n, ZD_ROW, h.data(), nullptr));
    });
    const double early = step(32), late = step(n);
    int64_t v[12];
    zd_stats(m, v);
    const int64_t cache = zd_size(s);
    if (a.json)
        std::printf(
            "{\"file\":%s,\"tier\":\"%s\",\"threads\":%d,\"open_ms\":%.1f,\"prompt_tokens\":%d,\"prompt_ms\":%.2f,"
            "\"token_ms_at_32\":%.3f,\"token_ms_at_%d\":%.3f,\"process_bytes\":%lld,\"process_peak\":%lld,\"weights_"
            "file\":%lld,\"weights_held\":%lld,\"cache_bytes\":%lld,\"cache_on_disk\":%lld,\"experts\":%lld,\"experts_read\":"
            "%lld,\"gpu_bytes\":%lld,\"experts_copied\":%lld}\n",
            quote(a.model).c_str(), zd_tier(m), m->threads, opening * 1e3, n, prompt, early, n, late,
            (long long)footprint(), (long long)footprint_peak(m), (long long)v[0], (long long)v[5], (long long)cache,
            (long long)zd_filed(s), (long long)v[8], (long long)v[9], (long long)v[10], (long long)v[11]);
    else
        std::printf(
            "%s, %d threads, %s kernels\nopen and verify     %8.1f ms\nprompt, %4d tokens %8.1f ms  %7.0f tokens per "
            "second\nnext token at %5d %8.2f ms  %7.0f\nnext token at %5d %8.2f ms  %7.0f\nmemory of the process %s, "
            "at most %s\nweights in memory %s, conversation %s%s\n",
            a.site.name.c_str(), m->threads, zd_tier(m), opening * 1e3, n, prompt, n / prompt * 1e3, 32, early,
            1e3 / early, n, late, 1e3 / late, size(footprint()).c_str(),
            footprint_peak(m) < 0 ? "unknown" : size(footprint_peak(m)).c_str(),
            v[5] ? (size(v[5]) + " of " + size(v[0])).c_str()
                 : ("none (the file of " + size(v[0]) + " is in the cache of the system)").c_str(),
            size(cache).c_str(), zd_filed(s) ? (", " + size(zd_filed(s)) + " in an encrypted temporary file").c_str() : "");
    if (!a.json && v[8])
        std::printf("experts: %lld used, %lld read from the file, %lld copied to the GPU\n", (long long)v[8],
                    (long long)v[9], (long long)v[11]);
    if (!a.json && v[10]) std::printf("memory of the GPU %s\n", size(v[10]).c_str());
    return 0;
}
} // namespace

int main(int n, char** v) {
    try {
        Arguments a(n, v);
        if (a.command == "help" || a.command == "version") {
            std::fputs(a.command == "help" ? HELP : "zerodram " ZD_VERSION "\n", stdout);
            return 0;
        }
        int (*f)(zd_model*, zd_model*, Arguments&) = nullptr;
        if (a.command == "chat")
            f = chat;
        else if (a.command == "run")
            f = run;
        else if (a.command == "serve")
            f = server;
        else if (a.command != "info" && a.command != "bench")
            throw Usage{"unknown command " + a.command};
        struct sigaction act{};
        act.sa_handler = on_signal;
        sigaction(SIGINT, &act, nullptr);
        sigaction(SIGTERM, &act, nullptr);
        constexpr int64_t OWN = 3000000; // code, stacks, heap
        const int talks = a.command == "serve" ? a.limits.sessions : 1;
        if (const int64_t half = installed() / 2, all = file_size(a.model);
            !a.memory && a.gpu < 0 && a.command != "info" && half && all > half) {
            a.memory = half;
            a.ram |= !Cipher::usable();
            std::fprintf(stderr,
                         "zerodram: the weights (%s) are large for this computer, so %s of its memory are used. "
                         "--memory changes this\n",
                         size(all).c_str(), size(half).c_str());
        }
        const int flags = a.memory && !a.ram && a.gpu < 0 ? ZD_DISK : 0;
        int64_t large = a.memory ? std::max<int64_t>(1, a.memory - OWN) : 0, small = 0;
        // What is left goes to the draft model first, which reads its weights for every token of a guess.
        if (large && !a.draft.empty()) {
            const int64_t x = least_memory(a.model.c_str(), a.threads, flags, talks);
            need(x >= 0, zd_error());
            const int64_t y = least_memory(a.draft.c_str(), a.threads, flags, talks);
            need(y >= 0, zd_error());
            small = y + std::max<int64_t>(0, std::min<int64_t>(large - x - y, file_size(a.draft)));
            large = std::max<int64_t>(1, large - small);
        }
        using Handle = std::unique_ptr<zd_model, void (*)(zd_model*)>;
        const auto load = [&](const std::string& path, int64_t limit) {
            // A small draft model computes on the CPU.
            const int gpu = path == a.model ? a.gpu : -1;
            Handle h(open_model(path.c_str(), a.threads, flags, limit, talks, gpu, a.gpu_memory), zd_close);
            need(h != nullptr, zd_error());
            return h;
        };
        const double start = now();
        const Handle m = load(a.model, large);
        const double opening = now() - start;
        if (a.skip > 0) need(!zd_skip(m.get(), float(a.skip)), zd_error());
        const Handle d = a.draft.empty() ? Handle(nullptr, zd_close) : load(a.draft, small);
        if (const int64_t least = OWN + m->least + (d ? d->least : 0); a.memory && m->feed && least > a.memory)
            std::fprintf(stderr,
                         "zerodram: %s is the smallest possible limit here and is used. Fewer --threads%s need less\n",
                         size(least).c_str(), talks > 1 ? " and --sessions" : "");
        const size_t slash = a.model.rfind('/');
        a.site.name = slash == std::string::npos ? a.model : a.model.substr(slash + 1);
        if (const size_t e = a.site.name.rfind(".zdram"); e != std::string::npos && e) a.site.name.resize(e);
        if (a.command == "info") return info(m.get(), a);
        if (a.command == "bench") return bench(m.get(), a, opening);
        need(m->text.ready(), "the weight file has no tokenizer");
        return f(m.get(), d.get(), a);
    } catch (const Usage& e) {
        std::fprintf(stderr, "zerodram: %s\n\n%s", e.text.c_str(), HELP);
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "zerodram: %s\n", e.what());
        return 1;
    }
}
