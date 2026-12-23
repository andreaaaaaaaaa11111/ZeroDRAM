#include "scheduler.hpp"
#include "session.hpp"
#include <chrono>
#include <cstdio>

namespace zd {
namespace {
constexpr int ROWS = 256;  // most tokens of a pass
constexpr int AHEAD = 16;  // most guesses for one answer
constexpr int LONG = 1024; // tokens of a prompt that is alone in a pass

double uniform(uint64_t seed, uint64_t n) {
    uint64_t z = seed + 0x9E3779B97F4A7C15ull * (n + 1);
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ z >> 27) * 0x94D049BB133111EBull;
    return double((z ^ z >> 31) >> 11) * 0x1p-53;
}

// Draws the next token. id, score: the best tokens, in order.
int64_t choose(const uint32_t* id, const float* score, const Options& o, uint64_t position) {
    if (o.temperature <= 0) return id[0];
    double w[1024], sum = 0, part = 0;
    int n = 0;
    for (int i = 0; i < o.top_k; i++) sum += w[i] = std::exp((double(score[i]) - double(score[0])) / o.temperature);
    while (n < o.top_k && (!n || part < o.top_p * sum))
        part += w[n++]; // the fewest tokens with this share of the weight
    double u = uniform(o.seed, position) * part;
    for (int i = 0; i < n - 1; i++)
        if ((u -= w[i]) < 0) return id[i];
    return id[n - 1];
}

// The class of a pass: 1, 2, 3, 4, 5 to 6, 7 to 8, 9 to 12, .. rows.
int size(int rows) {
    if (rows < 4) return rows - 1;
    const int e = 31 - __builtin_clz(unsigned(rows - 1));
    return std::min(15, 2 * e + ((rows - 1) >> (e - 1) & 1));
}

double odds(double p) { return std::log(p / (1 - p)); }

// Chance that a copy is right after so many equal tokens, measured on chats.
double copied(int match) {
    return match < 3    ? .3
           : match < 4  ? .5
           : match < 6  ? .65
           : match < 8  ? .73
           : match < 12 ? .81
           : match < 20 ? .88
                        : .97;
}
} // namespace

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

Answer::State Answer::read(std::string& out, int ms) {
    std::unique_lock<std::mutex> g(lock);
    if (ready.empty() && state == OPEN)
        more.wait_for(g, std::chrono::milliseconds(ms), [&] { return !ready.empty() || state != OPEN; });
    out += ready;
    ready.clear();
    return state;
}

void Echo::add(const std::vector<int64_t>& all, size_t n) {
    for (int k = 2; k < 4; k++)
        if (n > size_t(k)) {
            auto& t = last[k - 2];
            t[hash(all.data() + n - 1, k) & (t.size() - 1)] = uint32_t(n - 1);
        }
}

void Echo::push(const std::vector<int64_t>& all) {
    const size_t n = all.size();
    if (n <= last[0].size()) {
        add(all, n);
        return;
    }
    for (auto& t : last) t.assign(std::max<size_t>(256, 2 * t.size()), 0);
    for (size_t i = 1; i <= n; i++) add(all, i);
}

size_t Echo::find(const std::vector<int64_t>& all, const int64_t* end, int count) const {
    const auto& t = last[count - 2];
    if (t.empty()) return 0;
    const size_t at = t[hash(end, count) & (t.size() - 1)];
    return at >= size_t(count) && at < all.size() && std::equal(end - count, end, all.data() + at - count) ? at : 0;
}

double Scheduler::Seat::chance(int kind, double p) const { return 1 / (1 + std::exp(-odds(p) - ease[kind])); }

Scheduler::Scheduler(zd_model* model, Limits l, zd_model* small) : m(model), limits(l), draft(small) {
    int64_t v[10];
    zd_info(m, v);
    unit = v[9];
    limits.context = l.context > 0 ? int(std::min<int64_t>(l.context, v[6])) : int(v[6]);
    need(limits.sessions > 0 && limits.sessions <= ROWS / 2 && limits.context >= 16 && limits.queue > 0,
         "invalid limits");
    if (draft) {
        zd_info(draft, v);
        unit += v[9];
        need(draft->h.vocab == m->h.vocab && m->text.same(draft->text), "the draft model has other tokens");
        limits.context = int(std::min<int64_t>(limits.context, v[6]));
    }
    thread = std::thread([this] { work(); });
}

Scheduler::~Scheduler() {
    {
        std::lock_guard<std::mutex> g(lock);
        stop = true;
    }
    wake.notify_all();
    thread.join();
}

std::shared_ptr<Answer> Scheduler::ask(std::vector<int64_t> prompt, Options o, std::string owner) {
    if (prompt.empty()) throw std::invalid_argument("empty prompt");
    if (prompt.size() >= size_t(limits.context))
        throw std::invalid_argument("the prompt has " + std::to_string(prompt.size()) + " tokens, the context holds " +
                                    std::to_string(limits.context));
    for (int64_t t : prompt)
        if (t < 0 || t >= m->h.vocab) throw std::invalid_argument("invalid token");
    if (!(o.temperature >= 0 && o.temperature <= 100 && o.top_p >= 0 && o.top_p <= 1) || o.limit < 1)
        throw std::invalid_argument("invalid sampling options");
    o.top_k = o.top_k <= 0 ? 1024 : std::min(o.top_k, 1024);
    o.top_k = int(std::min<int64_t>(o.top_k, m->h.vocab));
    std::erase_if(o.stop, [](const std::string& s) { return s.empty(); });
    auto a = std::make_shared<Answer>();
    a->numbers.prompt = int(prompt.size());
    a->tokens = std::move(prompt);
    a->o = std::move(o);
    a->owner = std::move(owner);
    a->start = now();
    {
        std::lock_guard<std::mutex> g(lock);
        need(!stop, "shutting down");
        if (queue.size() >= size_t(limits.queue)) fail("too many waiting requests");
        queue.push_back(a);
    }
    wake.notify_all();
    return a;
}

Scheduler::Totals Scheduler::totals() {
    std::lock_guard<std::mutex> g(lock);
    Totals t = sum;
    t.waiting = int(queue.size());
    return t;
}

void Scheduler::work() {
    for (;;) {
        {
            std::unique_lock<std::mutex> g(lock);
            sum.sessions = int(seat.size());
            sum.active = 0;
            sum.cache = 0;
            for (auto& s : seat) {
                sum.active += s->answer != nullptr;
                for (auto* x : {s->session, s->aid})
                    if (x) sum.cache += int64_t(x->bytes());
            }
            wake.wait(g, [&] { return stop || !queue.empty() || sum.active; });
            if (stop) break;
        }
        try {
            admit();
            pass();
        } catch (const std::exception& e) {
            for (auto& s : seat)
                if (s->answer) finish(*s, Answer::FAILED, e.what());
        }
    }
    for (auto& s : seat)
        if (s->answer) finish(*s, Answer::CANCELLED);
    std::lock_guard<std::mutex> g(lock);
    for (auto& a : queue) {
        std::lock_guard<std::mutex> h(a->lock);
        a->state = Answer::CANCELLED;
        a->more.notify_all();
    }
    queue.clear();
}

void Scheduler::admit() {
    for (;;) {
        std::shared_ptr<Answer> a;
        {
            std::lock_guard<std::mutex> g(lock);
            if (queue.empty()) return;
            a = queue.front();
        }
        // The longest common beginning, and the seat that was idle for the longest time.
        Seat *best = nullptr, *old = nullptr;
        size_t same = 0;
        for (auto& s : seat) {
            if (!s->answer && (!old || s->used < old->used)) old = s.get();
            if (s->owner != a->owner) continue;
            const size_t n = size_t(std::mismatch(s->tokens.begin(),
                                                  s->tokens.begin() + int64_t(std::min(s->fed, a->tokens.size() - 1)),
                                                  a->tokens.begin())
                                        .first -
                                    s->tokens.begin());
            if (n > same || (n == same && n && best->answer && !s->answer)) {
                same = n;
                best = s.get();
            }
        }
        // All are busy.
        const bool room = seat.size() < size_t(limits.sessions);
        if (!room && !old) return;
        {
            std::lock_guard<std::mutex> g(lock);
            queue.pop_front();
        }
        a->numbers.wait = now() - a->start;
        Seat* s = nullptr;
        // Go on in the same session if little of it would be lost. Otherwise copy the common beginning: both share its
        // memory.
        if (best && !best->answer && (best->fed - same <= 64 || (!room && old == best)))
            s = best;
        else {
            zd_session* copy = best && same >= R ? zd_fork(best->session) : nullptr;
            if (!copy) same = 0;
            zd_session* aid = copy && best->aided ? zd_fork(best->aid) : nullptr;
            const size_t aided = aid ? best->aided : 0;
            if (room) {
                seat.push_back(std::make_unique<Seat>());
                s = seat.back().get();
            } else {
                s = old;
                zd_session_close(s->session);
                zd_session_close(s->aid);
            }
            s->aid = aid;
            s->aided = aided;
            s->session = copy ? copy : zd_session_open(m, limits.context);
        }
        const bool ok = s->session && !zd_truncate(s->session, int(same));
        s->owner = a->owner;
        s->fed = same;
        s->keep(same);
        s->tokens.clear();
        s->echo.clear();
        std::fill_n(s->ease, 3, 0.);
        for (int64_t t : a->tokens) s->push(t);
        a->tokens.clear();
        a->numbers.reused = int(same);
        s->answer = a;
        if (!ok) finish(*s, Answer::FAILED, zd_error());
        // Idle conversations are forgotten, the oldest first, when all together are too large.
        for (;;) {
            int64_t n = 0;
            size_t oldest = seat.size();
            for (size_t i = 0; i < seat.size(); i++) {
                n += bytes(seat[i]->tokens.size());
                if (!seat[i]->answer && (oldest == seat.size() || seat[i]->used < seat[oldest]->used)) oldest = i;
            }
            if (n <= limits.cache || oldest == seat.size()) break;
            seat.erase(seat.begin() + int64_t(oldest));
        }
    }
}

// A size without a measurement counts like the next smaller one, so it will be tried.
double Scheduler::cost(int rows) const {
    const int n = size(rows);
    double t = 0;
    for (int i = 0; i <= n; i++) t = std::max(t, pace[i]);
    for (int i = n + 1; i < 16 && t <= 0; i++) t = pace[i];
    return t > 0 ? t : 1;
}

// Old measurements fade, so other sizes get another try.
void Scheduler::learn(int rows, double t) {
    for (double& c : pace) c *= .999;
    double& c = pace[size(rows)];
    c = c > 0 ? c + .2 * (t - c) : t;
}

// Guesses for the tokens after the last one, each with the chance that it is right. A copy of what followed the last
// three tokens goes on as long as it can. Otherwise the table answers, or what followed the last two tokens if that is
// more likely.
void Scheduler::foresee(Plan& p) const {
    // The end of the conversation, then the guesses.
    const Seat& s = *p.s;
    const auto& all = s.tokens;
    const size_t n = all.size();
    std::vector<int64_t> text(all.end() - int64_t(std::min<size_t>(n, 24)), all.end());
    size_t at = 0;
    int match = 0;
    double right = 1;
    while (int(p.guess.size()) < p.most) {
        const int64_t* end = text.data() + text.size();
        int64_t token = -1;
        int kind = 0;
        double x = 0;
        const auto look = [&](int count) {
            at = text.size() < size_t(count) ? 0 : s.echo.find(all, end, count);
            match = count;
            if (at)
                while (match < 24 && size_t(match) < std::min(at, text.size()) &&
                       all[at - size_t(match) - 1] == end[-match - 1])
                    match++;
        };
        if (!at || at >= n) look(3);
        if (!at && !draft) {
            float c = 0;
            const int64_t t = m->likely(end, int(std::min<size_t>(3, text.size())), c);
            look(2);
            if (t >= 0 && (!at || s.chance(2, double(c)) >= s.chance(0, copied(2)))) {
                token = t;
                kind = 2;
                x = s.chance(2, double(c));
                at = 0;
            }
        }
        if (at) {
            token = all[at++];
            x = s.chance(0, copied(match++));
        }
        // The end needs no guess: the last row shows it.
        right *= x;
        if (token < 0 || right < .02 || m->text.special(token)) break;
        p.guess.push_back({token, kind, x, right});
        text.push_back(token);
    }
}

// Chooses the guesses with the most expected tokens per second. Those of a plan are worth less and less, so the best
// set of any size consists of the most likely ones of all plans.
void Scheduler::weigh(std::vector<Plan>& plan, int others) const {
    std::vector<std::pair<double, size_t>> list;
    for (size_t i = 0; i < plan.size(); i++)
        for (auto& g : plan[i].guess) list.push_back({g.all, i});
    std::stable_sort(list.begin(), list.end(), [](auto& a, auto& b) { return a.first > b.first; });
    const auto t = [&](const Plan& p) { return p.s->chance(1, .7); };
    double most = 0;
    int write = 0;
    size_t use = 0;
    for (int length : {0, 1, 2, 3, 4, 6, 8, 12, AHEAD}) {
        double tokens = double(plan.size());
        int rows = others + int(plan.size()), depth = 0;
        for (auto& p : plan) {
            const int n = std::min(length, p.write);
            for (int i = 1; i <= n; i++) tokens += std::pow(t(p), i);
            rows += n;
            depth = std::max(depth, n);
        }
        if (length && !depth) break;
        for (size_t i = 0;; i++) {
            const double rate = tokens / (cost(rows + int(i)) + depth * step);
            if (rate > most * 1.001) {
                most = rate;
                write = length;
                use = i;
            }
            if (i == list.size()) break;
            tokens += list[i].first;
        }
    }
    std::vector<size_t> count(plan.size());
    for (size_t i = 0; i < use; i++) count[list[i].second]++;
    for (size_t i = 0; i < plan.size(); i++) {
        plan[i].guess.resize(count[i]);
        plan[i].write = std::min(write, plan[i].write);
    }
}

// The draft model adds its guesses.
void Scheduler::write_ahead(std::vector<Plan>& plan) {
    std::vector<Plan*> on;
    for (auto& p : plan)
        if (p.write) on.push_back(&p);
    if (on.empty()) return;
    const size_t D = size_t(draft->h.dim);
    std::vector<float> h(on.size() * D), score;
    std::vector<uint32_t> id;
    std::vector<zd_lane> lane;
    // It reads all but the last token first, and a long prompt in several passes.
    std::erase_if(on, [&](Plan* p) {
        Seat& s = *p->s;
        if (!s.aid) need(s.aid = zd_session_open(draft, limits.context), zd_error());
        const size_t behind = s.tokens.size() - s.aided;
        if (behind <= 2) return false;
        const int n = int(std::min<size_t>(behind - 1, LONG));
        if (zd_append(s.aid, s.tokens.data() + s.aided, n, ZD_ROW, h.data(), &s.answer->quit)) {
            need(__atomic_load_n(&s.answer->quit, __ATOMIC_RELAXED), zd_error());
            return true;
        }
        s.aided += size_t(n);
        return s.aided + 1 < s.tokens.size();
    });
    const double start = now();
    int steps = 0;
    for (; !on.empty(); steps++) {
        lane.clear();
        int k = 1;
        for (size_t i = 0; i < on.size(); i++) {
            const Plan& p = *on[i];
            const Seat& s = *p.s;
            if (s.answer->o.temperature > 0) k = std::max(k, s.answer->o.top_k);
            if (steps)
                lane.push_back({s.aid, p.guess.back().token, &h[i * D]});
            else
                for (size_t j = s.aided; j < s.tokens.size(); j++)
                    lane.push_back({s.aid, s.tokens[j], j + 1 < s.tokens.size() ? nullptr : &h[i * D]});
        }
        need(!zd_run(lane.data(), int(lane.size())), zd_error());
        for (auto& l : lane)
            for (Plan* p : on)
                if (p->s->aid == l.session) p->s->aided++;
        id.resize(on.size() * size_t(k));
        score.resize(id.size());
        need(!zd_select(draft, h.data(), int(on.size()), k, 0, id.data(), score.data()), zd_error());
        size_t left = 0;
        for (size_t i = 0; i < on.size(); i++) {
            Plan& p = *on[i];
            const int64_t t = choose(&id[i * size_t(k)], &score[i * size_t(k)], p.s->answer->o,
                                     p.s->tokens.size() + p.guess.size());
            if (m->text.special(t)) continue;
            p.guess.push_back({t, 1, p.s->chance(1, .7), 0});
            if (int(p.guess.size()) < p.write) on[left++] = on[i];
        }
        on.resize(left);
    }
    if (steps) {
        const double t = (now() - start) / steps;
        step = step > 0 ? step + .2 * (t - step) : t;
    }
}

void Scheduler::pass() {
    // Lanes of a seat: tokens of the conversation, then guesses.
    struct Share {
        Seat* s;
        int first, count, given;
        const Plan* plan;
    };

    std::vector<Seat*> writers, readers;
    for (auto& s : seat)
        if (s->answer) {
            if (__atomic_load_n(&s->answer->quit, __ATOMIC_RELAXED)) {
                finish(*s, Answer::CANCELLED);
                continue;
            }
            (s->tokens.size() - s->fed == 1 ? writers : readers).push_back(s.get());
        }
    if (writers.empty() && readers.empty()) return;
    const size_t D = size_t(m->h.dim);
    std::vector<int64_t> feed;
    std::vector<Share> piece;
    std::vector<float> state;
    std::vector<Plan> plan;
    feed.reserve(ROWS);
    // A long prompt that is alone.
    if (writers.empty() && readers.size() == 1 && readers[0]->tokens.size() - readers[0]->fed > ROWS / 4) {
        Seat& s = *readers[0];
        const int n = int(std::min<size_t>(s.tokens.size() - s.fed, LONG));
        state.resize(D);
        s.answer->numbers.passes++;
        if (zd_append(s.session, s.tokens.data() + s.fed, n, ZD_ROW, state.data(), &s.answer->quit)) {
            const bool quit = __atomic_load_n(&s.answer->quit, __ATOMIC_RELAXED);
            finish(s, quit ? Answer::CANCELLED : Answer::FAILED, zd_error());
            return;
        }
        s.fed += size_t(n);
        feed.push_back(0);
        piece.push_back({&s, 0, 1, 1, nullptr});
    } else {
        size_t others = 0;
        for (Seat* s : readers) others += s->tokens.size() - s->fed;
        const int room = m->feed && !others && writers.size() < size_t(FEW) ? FEW
                                                                            : ROWS; // more rows would need more memory
        for (Seat* s : writers) {
            const int most = s->answer->o.guess
                                 ? std::max(0, std::min({AHEAD, room / int(writers.size()) - 1,
                                                         limits.context - int(s->tokens.size()),
                                                         s->answer->o.limit - s->answer->numbers.written - 1}))
                                 : 0;
            Plan p{s, most, 0, {}};
            foresee(p);
            if (draft && (p.guess.empty() || p.guess[0].right < s->chance(1, .7) - .1)) {
                p.guess.clear();
                p.write = most;
            }
            plan.push_back(std::move(p));
        }
        weigh(plan, int(std::min<size_t>(others, ROWS)));
        // Go on without it.
        if (draft) try {
                write_ahead(plan);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "zerodram: the draft model failed: %s\n", e.what());
                draft = nullptr;
                for (auto& p : plan)
                    if (p.write) p.guess.clear();
                for (auto& s : seat) {
                    zd_session_close(s->aid);
                    s->aid = nullptr;
                    s->aided = 0;
                }
            }
        for (auto& p : plan) {
            piece.push_back({p.s, int(feed.size()), 1 + int(p.guess.size()), 1, &p});
            feed.push_back(p.s->tokens.back());
            for (auto& g : p.guess) feed.push_back(g.token);
        }
        int left = ROWS - int(feed.size());
        for (Seat* s : readers) {
            const int n = int(std::min<size_t>(size_t(left), s->tokens.size() - s->fed));
            if (!n) break;
            piece.push_back({s, int(feed.size()), n, n, nullptr});
            feed.insert(feed.end(), s->tokens.begin() + int64_t(s->fed), s->tokens.begin() + int64_t(s->fed) + n);
            left -= n;
        }
        std::vector<zd_lane> lane(feed.size());
        state.resize(feed.size() * D);
        for (auto& p : piece) {
            const bool ends = p.s->fed + size_t(p.given) == p.s->tokens.size();
            p.s->answer->numbers.passes++;
            for (int i = 0; i < p.count; i++) {
                const size_t j = size_t(p.first + i);
                lane[j] = {p.s->session, feed[j], ends && i >= p.given - 1 ? &state[j * D] : nullptr};
            }
        }
        const double start = now();
        if (zd_run(lane.data(), int(lane.size()))) {
            const std::string e = zd_error();
            for (auto& p : piece) finish(*p.s, Answer::FAILED, e.c_str());
            return;
        }
        learn(int(lane.size()), now() - start);
        for (auto& p : piece) p.s->fed += size_t(p.given);
    }
    // Rows whose next token is wanted: greedy answers need the exact best token, the others the quick scores of the
    // best ones.
    int64_t guessed = 0, right = 0, written = 0;
    for (int greedy = 0; greedy < 2; greedy++) {
        std::vector<int> row;
        std::vector<Share*> of;
        int k = 1;
        for (auto& p : piece)
            if (p.s->answer && p.s->fed == p.s->tokens.size() && (p.s->answer->o.temperature <= 0) == (greedy == 1)) {
                if (!greedy) k = std::max(k, p.s->answer->o.top_k);
                for (int i = p.given - 1; i < p.count; i++) {
                    row.push_back(p.first + i);
                    of.push_back(&p);
                }
            }
        if (row.empty()) continue;
        std::vector<float> h(row.size() * D), score(row.size() * size_t(k));
        std::vector<uint32_t> id(score.size());
        for (size_t i = 0; i < row.size(); i++) std::memcpy(&h[i * D], &state[size_t(row[i]) * D], D * 4);
        if (zd_select(m, h.data(), int(row.size()), k, greedy, id.data(), score.data())) {
            const std::string e = zd_error();
            for (auto& p : piece)
                if (p.s->answer) finish(*p.s, Answer::FAILED, e.c_str());
            return;
        }
        for (size_t i = 0; i < row.size();) {
            // Guesses that were right.
            Share& p = *of[i];
            Seat& s = *p.s;
            const size_t first = i;
            const int length = int(s.fed);
            int used = 0;
            for (;; i++) {
                const int64_t t = choose(&id[i * size_t(k)], &score[i * size_t(k)], s.answer->o, s.tokens.size());
                const int next = p.given + used;
                const bool same = next < p.count && feed[size_t(p.first + next)] == t;
                add(s, t);
                written++;
                if (!same || !s.answer) break;
                used++;
                s.fed++;
            }
            // So every kind gets another try after a while.
            const int tried = p.count - p.given;
            for (double& e : s.ease) e *= .99;
            for (int j = 0; j < std::min(used + 1, tried); j++) {
                const Guess& g = p.plan->guess[size_t(j)];
                double& e = s.ease[g.kind];
                e = std::clamp(e + .25 * ((j < used) - g.right), -4., 4.);
            }
            guessed += tried;
            right += used;
            if (tried > used && zd_truncate(s.session, length + used) && s.answer)
                finish(s, Answer::FAILED, zd_error());
            s.keep(size_t(length + used));
            i = first + size_t(p.count - p.given + 1);
        }
    }
    std::lock_guard<std::mutex> g(lock);
    sum.passes++;
    sum.written += written;
    sum.guessed += guessed;
    sum.right += right;
}

void Scheduler::add(Seat& s, int64_t t) {
    Answer& a = *s.answer;
    if (!a.numbers.written++) a.numbers.first = now() - a.start;
    if (m->text.special(t)) {
        finish(s, Answer::STOP);
        return;
    }
    s.push(t);
    const size_t before = a.text.size();
    m->text.decode(t, a.text);
    size_t longest = 0, cut = std::string::npos;
    for (auto& x : a.o.stop) longest = std::max(longest, x.size());
    for (auto& x : a.o.stop) cut = std::min(cut, a.text.find(x, before - std::min(before, longest - 1)));
    if (cut != std::string::npos) {
        a.text.resize(cut);
        finish(s, Answer::STOP);
        return;
    }
    if (a.numbers.written >= a.o.limit || s.tokens.size() >= size_t(limits.context)) {
        finish(s, Answer::LENGTH);
        return;
    }
    publish(a, false);
}

void Scheduler::publish(Answer& a, bool all) {
    size_t end = a.text.size();
    // This may become a stop text.
    if (!all) {
        end = whole(a.text);
        size_t hold = 0;
        for (auto& x : a.o.stop)
            for (size_t n = std::min(x.size() - 1, end); n > hold; n--)
                if (!a.text.compare(end - n, n, x, 0, n)) {
                    hold = n;
                    break;
                }
        end -= hold;
    }
    if (end <= a.sent && !all) return;
    {
        std::lock_guard<std::mutex> g(a.lock);
        if (end > a.sent) {
            a.ready.append(a.text, a.sent, end - a.sent);
            a.sent = end;
        }
    }
    a.more.notify_all();
}

void Scheduler::finish(Seat& s, Answer::State state, const char* error) {
    std::shared_ptr<Answer> a = std::move(s.answer);
    s.answer = nullptr;
    s.tokens.resize(std::min(s.fed, s.tokens.size()));
    s.keep(s.tokens.size());
    s.used = ++clock;
    a->numbers.total = now() - a->start;
    publish(*a, true);
    if (state == Answer::FAILED) {
        zd_session_close(s.session);
        s.session = zd_session_open(m, limits.context);
        s.tokens.clear();
        s.fed = 0;
        s.keep(0);
    }
    {
        std::lock_guard<std::mutex> g(lock);
        sum.answers++;
        sum.reused += a->numbers.reused;
    }
    {
        std::lock_guard<std::mutex> g(a->lock);
        a->error = error;
        a->state = state;
    }
    a->more.notify_all();
}
} // namespace zd
