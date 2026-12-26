// The zerodram program.
#include "json.hpp"
#include "server.hpp"
#include "slim.hpp"
#include <csignal>
#include <cstdio>
#include <iostream>
#include <random>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>
using namespace zd;

namespace {
constexpr char HELP[] = R"(zerodram chat  MODEL [options]          talk in the terminal
zerodram run   MODEL [options] [TEXT]   answer once: TEXT, or what comes from standard input
zerodram serve [MODEL] [options]        chat in the browser, and an OpenAI-style server, for this computer only.
                                        The page can download models and open those of the folder. MODEL: may be a
                                        folder. Without it: the one for downloads
zerodram get   [NAME [FOLDER]]          downloads a model, or goes on with it. Without NAME: the list of models.
                                        A large one can be used before all of it is there
zerodram light MODEL COPY --size MB [--for KINDS]
                                        a lighter copy of a model with experts: those that some kinds of texts hardly
                                        need get coarser weights
zerodram bench MODEL [options]          speed and memory
zerodram info  MODEL                    what the file holds
zerodram version

MODEL             a weight file, or the name of a model that was downloaded with get

--memory MB       limit for the whole program, with the same results: weights that do not fit are read from
                  the file again and again, conversations stay in a temporary file, encrypted with a key
                  that exists only in memory. Models with experts use it only when the limit has no more room.
                  Without a limit the system keeps the weight file in its cache, or half of the memory of the
                  computer is used if the file is larger than that
--ram-only        with --memory: conversations stay in memory, on top of the limit
--gpu             large models: an NVIDIA GPU computes, with the same results. --gpu=1: the second one. With Qwen4 and
                  DeepSeek V4 it has the experts that are used most, and the processor computes the others
--gpu-memory MB   limit for what is on the GPU
--skip X          models with experts: those whose share in a result is less than X, up to 0.12, are left out.
                  Fewer weights are read, so answers are faster with little memory, but not as good. The file
                  names a share as well, and the larger one counts
--prefer X        models with experts and --memory: a token takes the group of experts that is in memory, and others
                  only if they are better by X, from 0 to 3. With 1 answers are 1.4 to 1.7 times as fast if there
                  is little memory, and change a bit, not always in the same way. All other options except --skip
                  and --local leave them as they are
--local           models of which only a part was downloaded, see --disk: nothing comes from the network. The experts that
                  are missing are not asked, the best ones of the others take their place. The answers are not those
                  of the whole model
--draft MODEL     a smaller model with the same tokens writes ahead, and MODEL checks many tokens in one pass:
                  the same answers with fewer reads of its weights. For chat, run and serve
--disk MB         get, for models with experts: at most so much of the file stays on the disk. The experts that are
                  used least are missing, and come from the network when they are needed. This happens without
                  this option, too, if the disk has not enough room for all of a file but for three quarters of it
--light MB        get, for models with experts: this computer makes a lighter copy with about so many MB while the file
                  comes from the network, and keeps nothing else. It is a whole model that needs no network. Its answers
                  are not the same as those of the file: how close they are depends on the size and on --for
--for KINDS       with --light and for light: what the copy is for, for example it,en,code. The other kinds of texts lose
                  more. it Italian, en English, eu other languages of western Europe, ru Slavic ones, zh Chinese,
                  Japanese and Korean, ar other ones, code, math
--power X         on a Mac with an Apple chip: full (as without this option), auto (full until the chip has 58 degrees
                  Celsius, then as much as keeps it there) or cool (the same with 52 degrees). There are
                  no pauses, and the answers are the same
--threads N       threads that work on a pass (4 to 8, by the cores and the memory)
--context N       longest conversation in tokens (what the model allows)
--system TEXT     instruction for the model
--think           models that leave the choice: the answer begins with thoughts
--thoughts N      after so many tokens of thoughts the answer begins (0: no limit)
--no-emoji        only the emojis that you write yourself
--temperature X   0: always the best token (0.2)      --top-p X (0.9)   --top-k N (40)
--seed N          same seed, same answer              --max-tokens N    --stop TEXT
--raw             run: continue the text instead of answering
--port N (8080)   --host ADDRESS (127.0.0.1)          --sessions N (8)  --cache MB (1024)
                  serve: conversations at once, memory for all of them. ZERODRAM_KEY: key that clients must send
--open            serve: opens the page in the browser
--tied            serve: ends when its standard input ends, for programs that start it
--json            run, bench, info: for programs
)";
std::atomic<bool> stopped{false};

void on_signal(int) { stopped = true; }

struct Usage {
    std::string text;
};

struct Arguments {
    std::string command, system, text, folder;
    Settings settings;
    Options o;
    Site site;
    int64_t disk = 0;
    Slim::Wish wish;
    int most = 0; // see --max-tokens
    bool raw = false, json = false, seeded = false, think = false, open = false, tied = false;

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
        const auto kinds = [&](const std::string& s) {
            std::istringstream in(s);
            for (std::string x; std::getline(in, x, ',');) {
                const int k = Kinds::find(x);
                if (k < 0) throw Usage{"--for does not know " + x};
                wish.kind[k] = 1;
            }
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
            if (k == "--think") {
                think = true;
                continue;
            }
            if (k == "--no-emoji") {
                o.plain.emplace();
                continue;
            }
            if (k == "--open") {
                open = true;
                continue;
            }
            if (k == "--tied") {
                tied = true;
                continue;
            }
            if (k == "--ram-only") {
                settings.ram = true;
                continue;
            }
            if (k == "--gpu") {
                settings.gpu = 0;
                continue;
            }
            if (k == "--local") {
                settings.local = true;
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
                settings.memory = int64_t(number(k, x, 1, 1e6) * 1e6);
            else if (k == "--gpu") // with a number
                settings.gpu = int(number(k, x, 0, 63));
            else if (k == "--gpu-memory")
                settings.gpu_memory = int64_t(number(k, x, 1, 1e6) * 1e6);
            else if (k == "--disk")
                disk = int64_t(number(k, x, .001, 1e8) * 1e6);
            else if (k == "--light" || k == "--size")
                wish.bytes = int64_t(number(k, x, .001, 1e8) * 1e6);
            else if (k == "--for")
                kinds(x);
            else if (k == "--skip")
                settings.skip = number(k, x, 0, .12);
            else if (k == "--prefer")
                settings.prefer = number(k, x, 0, 3);
            else if (k == "--rough")
                settings.rough = number(k, x, 0, 1);
            else if (k == "--power")
                settings.power = power_named(x);
            else if (k == "--threads")
                settings.threads = int(number(k, x, 1, 64));
            else if (k == "--context")
                settings.limits.context = int(number(k, x, 16, 1 << 20));
            else if (k == "--system")
                system = x;
            else if (k == "--draft")
                settings.draft = x;
            else if (k == "--temperature")
                o.temperature = number(k, x, 0, 2);
            else if (k == "--top-p")
                o.top_p = number(k, x, 0, 1);
            else if (k == "--top-k")
                o.top_k = int(number(k, x, 0, 1024));
            else if (k == "--seed") {
                o.seed = uint64_t(number(k, x, 0, 9e15));
                seeded = true;
            } else if (k == "--thoughts")
                o.thoughts = int(number(k, x, 0, 1 << 20));
            else if (k == "--max-tokens")
                most = int(number(k, x, 1, 1 << 20));
            else if (k == "--stop")
                o.stop.push_back(x);
            else if (k == "--port")
                site.port = int(number(k, x, 1, 65535));
            else if (k == "--host")
                site.host = x;
            else if (k == "--sessions")
                settings.limits.sessions = int(number(k, x, 1, 128));
            else if (k == "--cache")
                settings.limits.cache = int64_t(number(k, x, 1, 1e6) * 1e6);
            else
                throw Usage{"unknown option " + k};
        }
        o.limit = most ? most : raw ? 1024 : 1 << 20; // an answer ends by itself, a text may not
        if (free.empty() || free[0] == "help" || free[0] == "version") {
            command = free.empty() ? "help" : free[0];
            return;
        }
        command = free[0];
        if (free.size() < 2 && command != "get" && command != "serve") throw Usage{"which weight file?"};
        if (free.size() > 1) settings.model = free[1];
        if ((command == "get" || command == "light") && free.size() == 3) {
            folder = free[2];
            free.pop_back();
        }
        for (size_t i = 2; i < free.size(); i++) text += (i > 2 ? " " : "") + free[i];
        if (!text.empty() && command != "run") throw Usage{"unexpected " + free[2]};
        if (disk && command != "get") throw Usage{"--disk is for get"};
        if (command == "light" && (folder.empty() || !wish.bytes)) throw Usage{"light needs a model, the name of the copy and --size"};
        if (wish.bytes && command != "get" && command != "light") throw Usage{"--light is for get"};
        if (wish.bytes && disk) throw Usage{"--light or --disk"};
        if (!settings.draft.empty() && (command == "info" || command == "bench"))
            throw Usage{"--draft is for chat, run and serve"};
    }
};

constexpr char DRY[] = "  waiting for the network";

// Says what a lighter copy is, and waits for it. False: it was stopped.
bool wait(const std::function<Slim::Now()>& now) {
    const bool person = isatty(2);
    for (;; std::this_thread::sleep_for(std::chrono::milliseconds(200))) {
        const Slim::Now n = now();
        if (person) std::fputs("\r\033[K", stderr);
        if (n.whole) return true;
        if (!n.error.empty()) throw std::runtime_error(n.error);
        if (stopped || !n.working) return false;
        if (!person) continue;
        std::fprintf(stderr, "making the copy %3.0f%%  %.2f of %.2f GB", 100. * double(n.done) / double(n.bytes), double(n.done) / 1e9,
                     double(n.bytes) / 1e9);
        if (n.speed > 0) {
            const int64_t left = int64_t(double(n.bytes - n.done) / n.speed);
            std::fprintf(stderr, "  %.1f MB/s  %lld:%02lld left", n.speed / 1e6, (long long)left / 60, (long long)left % 60);
        } else if (n.dry)
            std::fputs(DRY, stderr);
    }
}

std::string size(int64_t b) {
    char s[32];
    std::snprintf(s, sizeof s, b < 9950000 ? "%.1f MB" : "%.0f MB", double(b) / 1e6);
    return s;
}

std::vector<int64_t> prompt(const zd_model* m, const Arguments& a, std::vector<Message> talk) {
    if (!a.system.empty()) talk.insert(talk.begin(), {"system", a.system});
    return m->text.prompt(talk, a.think);
}

// Writes an answer to standard output, until it ends or the user interrupts it. A person sees thoughts in grey.
Answer::State write(const zd_model* m, const Arguments& options, Answer& a, std::string* all) {
    const bool colours = isatty(1);
    Thoughts divide(m->text.thinks() && !options.raw, m->text.inside(options.think));
    bool grey = false;
    for (std::string s;; s.clear()) {
        const auto state = a.read(s, 100);
        if (stopped.exchange(false)) a.cancel();
        if (all) *all += s;
        std::string t = valid(s);
        if (colours) {
            std::string thoughts, rest;
            divide.add(t, state != Answer::OPEN, thoughts, rest);
            t = (thoughts.empty() || grey ? "" : "\033[2m") + thoughts;
            grey |= !thoughts.empty();
            if (grey && (!rest.empty() || state != Answer::OPEN)) {
                t += rest.empty() ? "\033[0m" : "\033[0m\n\n";
                grey = false;
            }
            t += rest;
        }
        std::fwrite(t.data(), 1, t.size(), stdout);
        std::fflush(stdout);
        if (state != Answer::OPEN) return state;
    }
}

void memory(zd_model* m, Scheduler& s, FILE* f) {
    int64_t v[12];
    zd_stats(m, v);
    const auto t = s.totals();
    const int64_t most = footprint_peak(m);
    std::fprintf(f, "memory of this program: %s now, %s at most so far. Weights: %s. Conversations: %s%s\n",
                 size(footprint(m)).c_str(), most < 0 ? "unknown" : size(most).c_str(),
                 v[5] ? (size(v[5]) + " of " + size(v[0])).c_str()
                      : ("the file of " + size(v[0]) + " is in the cache of the system").c_str(),
                 size(t.cache).c_str(), m->spill ? " in an encrypted temporary file" : "");
}

int chat(Host& h, Arguments& a) {
    zd_model* m = h.model.get();
    Scheduler& s = *h.scheduler;
    std::vector<Message> talk;
    const bool person = isatty(0);
    if (person)
        std::fprintf(stderr,
                     "%s\nCtrl-C stops an answer. /reset starts again, /memory shows the memory, /exit leaves.\n",
                     h.name.c_str());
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
        while ((p = prompt(m, a, talk)).size() + size_t(std::min(a.o.limit, s.context() / 4)) >= size_t(s.context()) &&
               talk.size() > 1)
            talk.erase(talk.begin(), talk.begin() + std::min<int64_t>(2, int64_t(talk.size()) - 1));
        Options o = a.o;
        if (!a.seeded) o.seed = std::random_device{}();
        for (const Message& x : talk)
            if (o.plain && x.role == "user") o.plain->allow(x.text);
        std::string text;
        try {
            const auto x = s.ask(std::move(p), o);
            const auto state = write(m, a, *x, &text);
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

int run(Host& h, Arguments& a) {
    zd_model* m = h.model.get();
    Scheduler& s = *h.scheduler;
    if (a.text.empty()) {
        std::stringstream all;
        all << std::cin.rdbuf();
        a.text = all.str();
    }
    need(!a.text.empty(), "nothing to answer");
    std::vector<int64_t> p;
    if (a.raw)
        m->text.encode(valid(a.text), false, p);
    else
        p = prompt(m, a, {{"user", valid(a.text)}});
    Options o = a.o;
    if (!a.seeded) o.seed = std::random_device{}();
    if (o.plain) o.plain->allow(a.text);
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
            n.written > 1 ? (n.written - 1) / std::max(1e-9, n.total - n.first) : 0., (long long)footprint(m),
            (long long)footprint_peak(m), (long long)v[8], (long long)v[9], (long long)v[10], (long long)v[11]);
        return state == Answer::FAILED;
    }
    const auto state = write(m, a, *x, nullptr);
    std::fputs("\n", stdout);
    if (state == Answer::FAILED) {
        std::fprintf(stderr, "zerodram: %s\n", x->error.c_str());
        return 1;
    }
    return state == Answer::CANCELLED ? 130 : 0;
}

int info(Host& host, const Arguments& a) {
    zd_model* m = host.model.get();
    const auto& h = m->h;
    if (a.json) {
        std::puts(describe(*m, a.settings.model).c_str());
        return 0;
    }
    int64_t v[13];
    zd_info(m, v);
    std::printf(
        "%s\n%s weights, %s storage: %s, %.2f bits per weight (%.1f million weights)\n%lld layers of %lld dimensions, "
        "%lld tokens, up to %lld positions\none conversation: %s%.0f bytes per token\nkernels: %s. checksum verified\n",
        a.settings.model.c_str(), h.kind ? KIND_NAME[h.kind] : "exact INT8", h.storage ? "coded" : "plain",
        size(h.bytes).c_str(), double(h.bytes) * 8 / weights(*m), weights(*m) / 1e6, (long long)h.layers,
        (long long)h.dim, (long long)h.vocab, (long long)h.positions, h.kind ? "" : "about ", double(v[9]) / 32,
        m->isa->name);
    if (h.experts)
        std::printf("%lld experts in every layer, a token uses %s%lld of them%s\n", (long long)h.experts,
                    m->skip > 0 ? "up to " : "", (long long)h.top, m->shared ? ", and one that all tokens share" : "");
    if (m->guesses.pages)
        std::printf("table of likely next tokens: %u entries, %s of the file\n", m->guesses.entries,
                    size(h.bytes - int64_t(h.guess) * GuessFile::PAGE).c_str());
    if (!m->note.empty()) std::printf("%s\n", m->note.c_str());
    return 0;
}

int bench(Host& host, const Arguments& a) {
    zd_model* m = host.model.get();
    const int limit = a.settings.limits.context, context = int(std::min<int64_t>(m->h.positions, limit ? limit : 2048)),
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
            quote(a.settings.model).c_str(), zd_tier(m), m->threads, host.opening * 1e3, n, prompt, early, n, late,
            (long long)footprint(m), (long long)footprint_peak(m), (long long)v[0], (long long)v[5], (long long)cache,
            (long long)zd_filed(s), (long long)v[8], (long long)v[9], (long long)v[10], (long long)v[11]);
    else
        std::printf(
            "%s, %d threads, %s kernels\nopen and verify     %8.1f ms\nprompt, %4d tokens %8.1f ms  %7.0f tokens per "
            "second\nnext token at %5d %8.2f ms  %7.0f\nnext token at %5d %8.2f ms  %7.0f\nmemory of the process %s, "
            "at most %s\nweights in memory %s, conversation %s%s\n",
            host.name.c_str(), m->threads, zd_tier(m), host.opening * 1e3, n, prompt, n / prompt * 1e3, 32, early,
            1e3 / early, n, late, 1e3 / late, size(footprint(m)).c_str(),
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
// Says which limit is used, if it is not the one that was asked for.
void tell(const Host& h, int64_t asked) {
    if (h.chosen)
        std::fprintf(stderr,
                     "zerodram: the weights (%s) are large for this computer, so %s of its memory are used. "
                     "--memory changes this\n",
                     size(h.model->h.bytes).c_str(), size(h.settings.memory).c_str());
    else if (h.settings.memory > asked)
        std::fprintf(stderr,
                     "zerodram: %s is the smallest possible limit here and is used. Fewer --threads%s need less\n",
                     size(h.settings.memory).c_str(), h.settings.limits.sessions > 1 ? " and --sessions" : "");
}

bool is_folder(const std::string& path) {
    struct stat s;
    return !stat(path.c_str(), &s) && S_ISDIR(s.st_mode);
}

// The name of a model from the list becomes the path of its file.
void find(std::string& model, bool local) {
    struct stat s;
    if (model.empty() || model.find('/') != model.npos || !stat(model.c_str(), &s)) return;
    Library library(Library::usual_folder());
    const Offer* const o = library.find(model);
    if (!o) return;
    const auto n = library.now(*o);
    if (!n.ready) throw std::runtime_error(o->id + " is not on this computer yet. This downloads it: zerodram get " + o->id);
    if (n.state != Library::HERE)
        std::fprintf(stderr, "%s of %s are on this computer. What is missing %s.\n", Library::size(n.done).c_str(),
                     Library::size(o->bytes).c_str(), local ? "is not used" : "comes from the network when it is needed");
    model = library.folder + "/" + o->file;
}

// Downloads a model, or shows the list.
int get(const Arguments& a) {
    Library library(a.folder.empty() ? Library::usual_folder() : a.folder);
    if (a.settings.model.empty()) {
        for (auto& o : library.offers) {
            const auto n = library.now(o);
            const std::string light = n.light ? "a lighter copy with " + Library::size(n.light) : "";
            std::printf("%-22s %8s  %s\n    %s\n", o.id.c_str(), Library::size(o.bytes).c_str(),
                        (n.state == Library::HERE   ? n.light ? light + " is on this computer" : "on this computer"
                         : n.state == Library::PART ? n.light ? light + " has been begun" : "begun"
                                                    : "")
                            .c_str(),
                        o.about.c_str());
        }
        std::printf("\nFolder: %s\n", library.folder.c_str());
        return 0;
    }
    if (a.wish.bytes) {
        library.light(a.settings.model, a.wish);
        const Offer& o = *library.find(a.settings.model);
        const std::string path = library.folder + "/" + o.file;
        if (!wait([&] {
                Slim::Now n;
                if (library.lighter(o, n)) return n;
                const auto l = library.now(o);
                n.whole = l.state == Library::HERE && l.light;
                n.error = l.error;
                return n;
            })) {
            library.stop(o.id);
            std::fputs("zerodram: stopped. The same command goes on from here\n", stderr);
            return 130;
        }
        std::printf("%s\n", path.c_str());
        return 0;
    }
    library.get(a.settings.model, a.disk);
    const Offer& o = *library.find(a.settings.model);
    const bool person = isatty(2);
    for (;; std::this_thread::sleep_for(std::chrono::milliseconds(200))) {
        const auto n = library.now(o);
        if (person) std::fputs("\r\033[K", stderr);
        if (n.state == Library::HERE && n.error.empty()) break;
        if (n.state == Library::PART && n.ready && n.limit) {
            std::fprintf(stderr, "%s of %s are on this computer. What is missing comes from the network when it is needed.\n",
                         Library::size(n.done).c_str(), Library::size(o.bytes).c_str());
            break;
        }
        if (!n.error.empty()) throw std::runtime_error(n.error);
        if (stopped) {
            library.stop(o.id);
            std::fputs("zerodram: stopped. The same command goes on from here\n", stderr);
            return 130;
        }
        if (!person) continue;
        const int64_t all = n.limit ? std::min(n.limit, o.bytes) : o.bytes;
        std::fprintf(stderr, "%s %3.0f%%  %.2f of %.2f GB", n.state == Library::CHECKING ? "checking" : "downloading",
                     100. * double(n.done) / double(all), double(n.done) / 1e9, double(all) / 1e9);
        if (n.speed > 0) {
            const int64_t left = int64_t(double(all - n.done) / n.speed);
            std::fprintf(stderr, "  %.1f MB/s  %lld:%02lld left", n.speed / 1e6, (long long)left / 60, (long long)left % 60);
        } else if (n.dry)
            std::fputs(DRY, stderr);
        if (n.ready) std::fputs("  can be used", stderr);
    }
    std::printf("%s/%s\n", library.folder.c_str(), o.file.c_str());
    return 0;
}

// Makes a lighter copy of a file.
int light(const Arguments& a) {
    struct stat s;
    if (stat(a.settings.model.c_str(), &s)) throw std::runtime_error("cannot read " + a.settings.model);
    Slim made(a.folder, a.settings.model, "", int64_t(s.st_size), a.wish);
    if (!wait([&] { return made.now(); })) {
        std::fputs("zerodram: stopped. The same command goes on from here\n", stderr);
        return 130;
    }
    std::printf("%s\n", a.folder.c_str());
    return 0;
}

int server(Arguments& a) {
    if (const char* k = std::getenv("ZERODRAM_KEY")) a.site.key = k;
    a.site.defaults = a.o;
    std::string &path = a.settings.model, folder;
    while (path.size() > 1 && path.back() == '/') path.pop_back();
    if (path.empty()) path = Library::usual_folder();
    std::unique_ptr<Host> h;
    if (is_folder(path) || path == Library::usual_folder()) {
        folder = path;
        const auto all = weight_files(path);
        path = all.size() == 1 ? path + "/" + all[0].file : "";
    } else {
        const size_t slash = path.rfind('/');
        folder = slash == path.npos ? "." : slash ? path.substr(0, slash) : "/";
    }
    Library library(folder);
    if (!path.empty()) {
        const int64_t asked = a.settings.memory;
        h = std::make_unique<Host>(a.settings, a.settings.limits.sessions);
        tell(*h, asked);
        h->work();
    }
    const std::string page = "http://" + (a.site.host == "0.0.0.0" ? "localhost" : a.site.host) + ":" + std::to_string(a.site.port);
    std::fprintf(stderr, "%s\n%s  (chat page and /v1/chat/completions). Ctrl-C ends.\n",
                 h ? h->name.c_str() : folder.c_str(), page.c_str());
    if (a.open) a.site.page = page;
    if (a.tied)
        std::thread([] {
            char c[64];
            for (ssize_t got; (got = read(0, c, sizeof c)) > 0 || (got < 0 && errno == EINTR);) {}
            stopped = true;
        }).detach();
    serve(std::move(h), a.settings, a.site, library, stopped);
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
        const bool serves = a.command == "serve", talks = a.command == "chat" || a.command == "run";
        if (!serves && !talks && a.command != "info" && a.command != "bench" && a.command != "get" && a.command != "light")
            throw Usage{"unknown command " + a.command};
        struct sigaction act{};
        act.sa_handler = on_signal;
        sigaction(SIGINT, &act, nullptr);
        sigaction(SIGTERM, &act, nullptr);
        if (a.command == "get") return get(a);
        find(a.settings.model, a.settings.local);
        if (a.command == "light") return light(a);
        find(a.settings.draft, false);
        if (serves) return server(a);
        if (a.command == "info") a.settings.gpu = -1;
        a.settings.learn = a.command != "bench"; // its text says nothing about what is usual
        a.settings.limits.sessions = 1;
        const int64_t asked = a.settings.memory;
        Host h(a.settings, 1);
        tell(h, asked);
        if (a.command == "info") return info(h, a);
        if (a.command == "bench") return bench(h, a);
        need(!a.think || h.model->text.choice(), "--think is for models that leave the choice");
        h.work();
        return a.command == "chat" ? chat(h, a) : run(h, a);
    } catch (const Usage& e) {
        std::fprintf(stderr, "zerodram: %s\n\n%s", e.text.c_str(), HELP);
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "zerodram: %s\n", e.what());
        return 1;
    }
}
