#include "scheduler.hpp"
#include "session.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>

namespace zd {
namespace {
constexpr int ROWS = 256;  // most tokens of a pass
constexpr int AHEAD = 16;  // most tokens of the draft model for one answer
constexpr int TREE = 23;   // most other guesses for one answer
constexpr int DEEP = 24;   // and most of them behind each other
constexpr double LEAST = .004; // chance of a guess that is worth a thought
constexpr double SURE = .97;   // highest chance that the table gives
constexpr int LONG = 1024; // tokens of a prompt that is alone in a pass
constexpr double SOON = .35; // a row whose token is needed with this chance is looked up together with others
constexpr double MORE = .2;  // time for another row of a pass in memory, against the first one, before it is measured
constexpr int MOST = 1024;   // tokens to choose from

double uniform(uint64_t seed, uint64_t n) {
    uint64_t z = seed + 0x9E3779B97F4A7C15ull * (n + 1);
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ z >> 27) * 0x94D049BB133111EBull;
    return double((z ^ z >> 31) >> 11) * 0x1p-53;
}

// Draws the next token. id, score: the k best tokens, in order.
int64_t choose(const uint32_t* id, const float* score, int k, const Options& o, uint64_t position) {
    if (o.temperature <= 0) return id[0];
    double w[MOST], sum = 0, part = 0;
    int n = 0;
    for (int i = 0; i < k; i++) sum += w[i] = std::exp((double(score[i]) - double(score[0])) / o.temperature);
    while (n < k && (!n || part < o.top_p * sum))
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

// Most rows of a class.
int widest(int n) { return n < 2 ? n + 1 : (n & 1 ? 4 : 3) << (n / 2 - 1); }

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

double Scheduler::Seat::expected(int kind, double p) const { return 1 / (1 + std::exp(ease[kind] - odds(p))); }

Scheduler::Scheduler(zd_model* model, Limits l, zd_model* small) : m(model), limits(l), draft(small) {
    int64_t v[13];
    zd_info(m, v);
    unit = v[9];
    fits = int(v[6]);
    need(limits.sessions > 0 && limits.sessions <= ROWS / 2 && (!l.context || l.context >= 16) && limits.queue > 0,
         "invalid limits");
    if (draft) {
        zd_info(draft, v);
        unit += v[9];
        need(draft->h.vocab == m->h.vocab && m->text.same(draft->text), "the draft model has other tokens");
        fits = int(std::min<int64_t>(fits, v[6]));
    }
    // Conversations of files of kinds 3 and 4 never go to a temporary file. So the memory decides how long one can be.
    if (m->shape && m->feed)
        for (const size_t all = m->store->spare(); fits > R && m->shape->room(fits) > all;) fits = (fits - 1) / R * R;
    limits.context = l.context ? std::min(l.context, fits) : fits;
    thread = std::thread([this] { work(); });
}

void Scheduler::end() {
    {
        std::lock_guard<std::mutex> g(lock);
        stop = true;
    }
    wake.notify_all();
    if (thread.joinable()) thread.join();
}

std::shared_ptr<Answer> Scheduler::ask(std::vector<int64_t> prompt, Options o, std::string owner) {
    if (prompt.empty()) throw std::invalid_argument("empty prompt");
    if (prompt.size() >= size_t(limits.context))
        throw TooLong("the prompt has " + std::to_string(prompt.size()) + " tokens, the context holds " +
                      std::to_string(limits.context));
    for (int64_t t : prompt)
        if (t < 0 || t >= m->h.vocab) throw std::invalid_argument("invalid token");
    if (!(o.temperature >= 0 && o.temperature <= 100 && o.top_p >= 0 && o.top_p <= 1) || o.limit < 0)
        throw std::invalid_argument("invalid sampling options");
    o.top_k = o.top_k <= 0 ? MOST : std::min(o.top_k, MOST);
    o.top_k = int(std::min<int64_t>(o.top_k, m->h.vocab));
    std::erase_if(o.stop, [](const std::string& s) { return s.empty(); });
    auto a = std::make_shared<Answer>();
    a->numbers.prompt = int(prompt.size());
    a->place = m->text.place(prompt);
    a->musing = m->text.musing(prompt);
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
            sum.cache = sum.filed = 0;
            for (auto& s : seat) {
                sum.active += s->answer != nullptr;
                for (auto* x : {s->session, s->aid})
                    if (x) {
                        sum.cache += int64_t(x->bytes());
                        sum.filed += int64_t(x->filed());
                    }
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
        // The longest common beginning that need not be read again, and the seat that was idle for the longest time.
        Seat *best = nullptr, *old = nullptr;
        size_t same = 0;
        for (auto& s : seat) {
            if (!s->answer && (!old || s->used < old->used)) old = s.get();
            if (s->owner != a->owner) continue;
            size_t n = size_t(std::mismatch(s->tokens.begin(),
                                                  s->tokens.begin() + int64_t(std::min(s->fed, a->tokens.size() - 1)),
                                                  a->tokens.begin())
                                        .first -
                                    s->tokens.begin());
            if (s->session && s->session->past) n = size_t(s->session->past->left(int(n)));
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
        a->fed.store(int(same), std::memory_order_relaxed);
        s->answer = a;
        s->waits = std::any_of(seat.begin(), seat.end(), [&](auto& o) { return o->answer && o->waits; });
        if (!ok) finish(*s, Answer::FAILED, zd_error());
        // Idle conversations are forgotten, the oldest first, when all together are too large. Those of files of kinds 3
        // and 4 are never in a temporary file and begin with tens of megabytes. They take the place of experts, so that
        // every token gets slower: an eighth of this memory is enough for them.
        for (;;) {
            int64_t n = 0, had = 0, idle = 0;
            size_t oldest = seat.size();
            for (size_t i = 0; i < seat.size(); i++) {
                const Seat& x = *seat[i];
                const int64_t now = m->shape && x.session ? zd_size(x.session) : 0;
                n += bytes(x.tokens.size());
                had += now;
                if (x.answer) continue;
                idle += now;
                if (oldest == seat.size() || x.used < seat[oldest]->used) oldest = i;
            }
            const int64_t spare = m->shape && m->store ? int64_t(m->store->spare()) : 0;
            if ((n <= limits.cache && (!spare || idle <= (spare + had) / 8)) || oldest == seat.size()) break;
            seat.erase(seat.begin() + int64_t(oldest));
        }
    }
}

// If a pass had no room for its conversations, those that are idle go, and it can start again. If there are none, the
// answer that began last waits until the others have finished.
bool Scheduler::less() {
    if (std::strcmp(zd_error(), NO_ROOM)) return false;
    if (std::erase_if(seat, [](auto& s) { return !s->answer; })) return true;
    Seat* last = nullptr;
    int active = 0;
    for (auto& s : seat)
        if (!s->waits) {
            active++;
            if (!last || s->answer->start > last->answer->start) last = s.get();
        }
    if (active < 2 || zd_truncate(last->session, 0)) return false;
    last->fed = 0;
    return last->waits = true;
}

// A size without a measurement is judged by the nearest one that has one. If weights come from the disk, more rows are
// expected to cost nothing, so they will be tried.
double Scheduler::cost(int rows) const {
    const int n = size(rows);
    const double more = m->feed ? 0 : MORE;
    int from = n;
    while (from >= 0 && pace[from] <= 0) from--;
    if (from < 0)
        for (from = n; from < 16 && pace[from] <= 0;) from++;
    if (from == 16) return 1 + more * (rows - 1);
    double t = pace[from];
    for (int i = 0; i < from && i < n; i++) t = std::max(t, pace[i]);
    return from == n ? t : t * (1 + more * (rows - 1)) / (1 + more * (widest(from) - 1));
}

// Old measurements fade, so other sizes and the draft model get another try.
void Scheduler::learn(int rows, double t) {
    for (double& c : pace) c *= .999;
    step *= .999;
    double& c = pace[size(rows)];
    c = c > 0 ? c + .2 * (t - c) : t;
}

// Guesses for the tokens after the last one. After the last token and after every guess come a copy of what followed the
// same three or two tokens before, and the tokens of the table. The most likely ones of the whole tree come first.
void Scheduler::foresee(Plan& p) const {
    const Seat& s = *p.s;
    const auto& all = s.tokens;
    const size_t n = all.size();

    // A guess that may join, and where a copy goes on after it: 0 if it is not a copy.
    struct Next {
        Guess g;
        size_t at;
        int match, depth;
    };
    std::vector<Next> next;
    std::vector<double> rank;
    const auto later = [](const Next& a, const Next& b) { return a.g.all < b.g.all; };
    int64_t text[DEEP];

    const auto follow = [&](int after, double chance, size_t at, int match, int depth) {
        // The last tokens before the place.
        int64_t* const end = text + DEEP;
        int64_t* begin = end;
        for (int i = after; i >= 0 && begin > text; i = p.guess[size_t(i)].after) *--begin = p.guess[size_t(i)].token;
        for (size_t i = n; i && begin > text; i--) *--begin = all[i - 1];
        const int size = int(end - begin);
        for (int count = 3; count > 1 && (!at || at >= n); count--) {
            at = size < count ? 0 : s.echo.find(all, end, count);
            if (!at) continue;
            match = count;
            while (match < size && size_t(match) < at && all[at - size_t(match) - 1] == end[-match - 1]) match++;
        }
        const auto add = [&](int64_t token, int kind, double right, size_t go_on) {
            // The end needs no guess: the row before it shows it.
            if (chance * right < LEAST || m->text.special(token)) return;
            next.push_back({{token, kind, after, right, chance * right}, go_on, match + 1, depth + 1});
            std::push_heap(next.begin(), next.end(), later);
        };
        double copy = 0;
        if (at && at < n) {
            copy = s.chance(0, copied(match));
            add(all[at], 0, copy, at + 1);
        }
        // The table may be on the disk. It is not asked if enough better guesses are waiting.
        const size_t open = size_t(p.most) - p.guess.size();
        double least = LEAST;
        if (next.size() >= open) {
            rank.clear();
            for (const Next& x : next) rank.push_back(x.g.all);
            std::nth_element(rank.begin(), rank.begin() + int64_t(open) - 1, rank.end(), std::greater<>());
            least = std::max(least, rank[open - 1]);
        }
        const double share = chance * (1 - copy);
        if (share * s.chance(2, SURE) <= least) return;
        Likely list[8];
        const int k = m->likely(end, std::min(3, size), list, 8, float(s.expected(2, least / share)));
        for (int i = 0; i < k; i++)
            if (!copy || list[i].token != all[at])
                add(list[i].token, 2, (1 - copy) * s.chance(2, std::min(double(list[i].chance), SURE)), 0);
    };

    follow(-1, 1, 0, 0, 0);
    while (!next.empty() && int(p.guess.size()) < p.most) {
        std::pop_heap(next.begin(), next.end(), later);
        const Next x = next.back();
        next.pop_back();
        if (p.line && x.g.after + 1 != int(p.guess.size())) continue;
        p.guess.push_back(x.g);
        const int last = int(p.guess.size());
        if (x.depth < p.deep && last < p.most) follow(last - 1, x.g.all, x.at, x.match, x.depth);
    }
}

// Chooses the guesses with the most expected tokens per second. No guess is more likely than the one that it follows, so
// the best set of any size consists of the most likely ones of all plans. Where the draft model writes, its tokens replace
// the other guesses.
void Scheduler::weigh(std::vector<Plan>& plan, int others) {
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
        for (size_t i = 0, more = 0;; i++) {
            const double rate = tokens / (cost(rows + int(more)) + depth * step + tokens * glance);
            if (rate > most * 1.001) {
                most = rate;
                write = length;
                use = i;
            }
            if (i == list.size()) break;
            if (length && plan[list[i].second].write) continue;
            tokens += list[i].first;
            more++;
        }
    }
    std::vector<size_t> count(plan.size());
    for (size_t i = 0; i < use; i++)
        if (!write || !plan[list[i].second].write) count[list[i].second]++;
    for (size_t i = 0; i < plan.size(); i++) {
        plan[i].guess.resize(count[i]);
        plan[i].write = std::min(write, plan[i].write);
    }
    if (!plan.empty()) wide = 2 * int(*std::max_element(count.begin(), count.end())) + 3;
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
            const Options& o = p.s->answer->o;
            const int64_t t = choose(&id[i * size_t(k)], &score[i * size_t(k)], o.top_k, o, p.s->tokens.size() + p.guess.size());
            if (m->text.special(t)) continue;
            const double right = p.s->chance(1, .7), before = p.guess.empty() ? 1 : p.guess.back().all;
            p.guess.push_back({t, 1, int(p.guess.size()) - 1, right, before * right});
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
        bool tree = false; // its guesses do not simply follow each other, so the session waits for zd_keep
        // If the next token is wanted: the rows from the last token on have their results in `states`, from `at` on.
        int rows = 0, at = 0;
        bool greedy = false;
        std::vector<int32_t> way{0}; // the last token, then the numbers of the guesses that were right, from 1 on
        std::vector<int> spot{};     // where the best tokens after a row are in `found`, -1: they were not looked up
    };

    Seat* turn = nullptr;
    bool busy = false;
    for (auto& s : seat)
        if (s->answer) {
            busy |= !s->waits;
            if (s->waits && (!turn || s->answer->start < turn->answer->start)) turn = s.get();
        }
    if (turn && !busy) turn->waits = false;
    std::vector<Seat*> writers, readers;
    for (auto& s : seat)
        if (s->answer) {
            if (__atomic_load_n(&s->answer->quit, __ATOMIC_RELAXED)) {
                finish(*s, Answer::CANCELLED);
                continue;
            }
            if (s->waits) continue;
            if (!s->due())
                finish(*s, Answer::LENGTH);
            else
                (s->tokens.size() - s->fed == 1 ? writers : readers).push_back(s.get());
        }
    if (writers.empty() && readers.empty()) return;
    const size_t D = size_t(m->h.dim);
    std::vector<int64_t> feed;
    std::vector<Share> piece;
    std::vector<Plan> plan;
    // Greedy answers need the exact best token, the others the quick scores of the best ones, and come first.
    std::vector<Share*> open;
    double spent = 0;
    const auto arrange = [&] {
        size_t all = 0;
        for (int greedy = 0; greedy < 2; greedy++)
            for (auto& p : piece) {
                p.greedy = p.s->answer->o.temperature <= 0;
                if (p.greedy != (greedy == 1) || p.s->fed + size_t(p.given) < p.s->tokens.size()) continue;
                p.rows = p.count - p.given + 1;
                p.at = int(all);
                all += size_t(p.rows);
                open.push_back(&p);
            }
        states.resize(std::max<size_t>(1, all) * D);
    };
    // A long prompt that is alone.
    if (writers.empty() && readers.size() == 1 && readers[0]->due() > ROWS / 4) {
        Seat& s = *readers[0];
        // Passes of the same size. All but the last one end where the memory of a conversation has a new block.
        // Its passes have the same size. All but the last one end where the memory of a conversation has a new block.
        const auto part = [](int fed, int due) {
            const int parts = (due + fed % R + LONG - 1) / LONG;
            return parts < 2 ? due : std::min((fed + due / parts + R - 1) / R * R, fed / R * R + LONG) - fed;
        };
        const int due = int(s.due()), n = part(int(s.fed), due);
        piece.push_back({&s, 0, n, n, nullptr});
        arrange();
        const auto from = s.tokens.begin() + ptrdiff_t(s.fed) + n;
        s.session->soon.assign(from, from + part(int(s.fed) + n, due - n));
        const int wrong = zd_append(s.session, s.tokens.data() + s.fed, n, ZD_ROW, states.data(), &s.answer->quit);
        s.session->soon.clear();
        if (wrong) {
            if (less()) return;
            const bool quit = __atomic_load_n(&s.answer->quit, __ATOMIC_RELAXED);
            finish(s, quit ? Answer::CANCELLED : Answer::FAILED, zd_error());
            return;
        }
        s.answer->numbers.passes++;
        s.fed += size_t(n);
        s.answer->fed.store(int(s.fed), std::memory_order_relaxed);
    } else {
        size_t others = 0;
        for (Seat* s : readers) others += s->due();
        // More rows would need more memory.
        const int room = m->feed && !others && writers.size() < size_t(FEW) ? FEW : ROWS;
        for (Seat* s : writers) {
            // A guess needs a row and, if it is right, a place in the answer.
            const int deep = std::min(DEEP, s->answer->o.limit - s->answer->numbers.written - 1),
                      back = m->shape ? s->session->past->back() : TREE, // some conversations cannot take many rows back
                      most = !s->answer->o.guess || deep < 1
                                 ? 0
                                 : std::max(0, std::min({back, wide, room / int(writers.size()) - 1,
                                                         limits.context - int(s->tokens.size())}));
            Plan p{s, most, deep, 0, m->shape != nullptr, {}};
            if (most) foresee(p);
            if (draft && (p.guess.empty() || p.guess[0].right < s->chance(1, .7) - .1))
                p.write = std::min({most, deep, AHEAD});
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
            const int n = int(std::min<size_t>(size_t(left), s->due()));
            if (!n) break;
            piece.push_back({s, int(feed.size()), n, n, nullptr});
            feed.insert(feed.end(), s->tokens.begin() + int64_t(s->fed), s->tokens.begin() + int64_t(s->fed) + n);
            left -= n;
        }
        std::vector<zd_lane> lane(feed.size());
        std::vector<int32_t> parent(feed.size());
        arrange();
        for (auto& p : piece) {
            p.tree = p.plan && !p.plan->chain();
            for (int i = 0; i < p.count; i++) {
                const size_t j = size_t(p.first + i);
                const int row = i - (p.count - p.rows);
                lane[j] = {p.s->session, feed[j], row < 0 ? nullptr : &states[size_t(p.at + row) * D]};
                parent[j] = !i                       ? (p.tree ? -1 : -2)
                            : p.tree && i >= p.given ? p.first + p.given + p.plan->guess[size_t(i - p.given)].after
                                                     : int32_t(j) - 1;
            }
        }
        const double start = now();
        if (zd_run_tree(lane.data(), parent.data(), int(lane.size()))) {
            if (less()) return;
            const std::string e = zd_error();
            for (auto& p : piece) finish(*p.s, Answer::FAILED, e.c_str());
            return;
        }
        spent = now() - start;
        for (auto& p : piece) {
            p.s->answer->numbers.passes++;
            p.s->fed += size_t(p.given);
            if (p.s->answer) p.s->answer->fed.store(int(p.s->fed), std::memory_order_relaxed);
        }
    }
    // The next tokens. If the table of all tokens comes from the disk, one look at it serves all rows. In memory every row
    // takes time, so a look is for the rows that are needed, and for those that probably will be.
    int64_t guessed[2] = {}, right[2] = {}, written = 0; // [1]: guesses of the draft model
    double looked = 0;
    std::vector<int> ask;
    while (!open.empty()) {
        ask.clear();
        int quick = 0, k = 1;
        for (Share* p : open) {
            const int last = p->way.back();
            p->spot.assign(size_t(p->rows), -1);
            const auto guess = [&](int row) -> const Guess& { return p->plan->guess[size_t(row) - 1]; };
            const double least = m->feed ? 0 : SOON * (last ? guess(last).all : 1);
            for (int i = last; i < p->rows; i++) {
                int from = i;
                while (from > last) from = guess(from).after + 1;
                if (from != last || (i > last && guess(i).all < least)) continue;
                p->spot[size_t(i)] = int(ask.size());
                ask.push_back(p->at + i);
            }
            if (p->greedy) continue;
            quick = int(ask.size());
            k = std::max(k, p->s->answer->o.top_k);
        }
        const float* x = states.data();
        if (ask.size() < states.size() / D) {
            asked.resize(ask.size() * D);
            for (size_t i = 0; i < ask.size(); i++) std::copy_n(&states[size_t(ask[i]) * D], D, &asked[i * D]);
            x = asked.data();
        }
        found.resize(ask.size() * size_t(k));
        scores.resize(found.size());
        const double start = now();
        const auto look = [&](int from, int to, int best, int exact) {
            const size_t at = size_t(from) * size_t(k);
            return from < to && zd_select(m, x + size_t(from) * D, to - from, best, exact, &found[at], &scores[at]);
        };
        if (look(0, quick, k, 0) || look(quick, int(ask.size()), 1, 1)) {
            const std::string e = zd_error();
            for (auto& p : piece)
                if (p.s->answer) finish(*p.s, Answer::FAILED, e.c_str());
            return;
        }
        looked += now() - start;
        size_t left = 0;
        for (Share* p : open) {
            Seat& s = *p->s;
            const int tried = p->count - p->given;
            // So every kind gets another try after a while.
            if (p->way.size() == 1)
                for (double& e : s.ease) e *= .99;
            // Guesses that were right.
            bool more = true;
            while (more && p->spot[size_t(p->way.back())] >= 0) {
                const int last = p->way.back();
                const int row = p->spot[size_t(last)];
                const size_t j = size_t(std::min(row, quick)) * size_t(k) + size_t(std::max(0, row - quick));
                const int64_t t = next(s, x + size_t(row) * D, &found[j], &scores[j]);
                int hit = 0;
                for (int g = last; g < tried; g++) {
                    const Guess& y = p->plan->guess[size_t(g)];
                    if (y.after != last - 1) continue;
                    if (y.token == t) hit = g + 1;
                    double& e = s.ease[y.kind];
                    e = std::clamp(e + .25 * ((y.token == t) - y.right), -4., 4.);
                }
                const size_t had = s.tokens.size();
                add(s, t);
                written++;
                more = hit && s.answer && s.tokens.size() == had + 1; // or its thoughts are over
                if (!more) break;
                p->way.push_back(hit);
                s.fed++;
            }
            if (more) {
                open[left++] = p;
                continue;
            }
            const int used = int(p->way.size()) - 1;
            const bool drafted = tried && p->plan->guess[0].kind == 1; // then all of them are
            guessed[drafted] += tried;
            right[drafted] += used;
            if (p->tree ? zd_keep(s.session, p->way.data(), used + 1)
                        : tried > used && zd_truncate(s.session, int(s.fed))) {
                if (s.answer)
                    finish(s, Answer::FAILED, zd_error());
                else
                    restart(s);
            }
            s.keep(s.fed);
        }
        open.resize(left);
    }
    if (spent > 0) learn(int(feed.size()), m->feed ? spent + looked : spent);
    if (written && !m->feed) glance += (glance > 0 ? .2 : 1) * (looked / double(written) - glance);
    std::lock_guard<std::mutex> g(lock);
    sum.passes++;
    sum.written += written;
    sum.guessed += guessed[0] + guessed[1];
    sum.right += right[0] + right[1];
    sum.drafted += guessed[1];
    sum.drafted_right += right[1];
}

int64_t Scheduler::next(const Seat& s, const float* x, const uint32_t* id, const float* score) {
    const Answer& a = *s.answer;
    const int k = a.o.temperature <= 0 ? 1 : a.o.top_k;
    if (!a.o.plain) return choose(id, score, k, a.o, s.tokens.size());
    uint32_t good[MOST];
    float best[MOST];
    std::string text;
    int n = 0;
    const auto sift = [&](const uint32_t* v, const float* w, int count) {
        for (int i = n = 0; i < count && n < k; i++) {
            text.clear();
            m->text.decode(v[i], text);
            if (!a.o.plain->fits(a.text, text)) continue;
            good[n] = v[i];
            best[n++] = w[i];
        }
        return n > 0;
    };
    if (!sift(id, score, k)) { // rare
        const int most = int(std::min<int64_t>(MOST, m->h.vocab));
        std::vector<uint32_t> more(static_cast<size_t>(most));
        std::vector<float> value(more.size());
        need(!zd_select(m, x, 1, most, a.o.temperature <= 0, more.data(), value.data()), zd_error());
        if (!sift(more.data(), value.data(), most)) return id[0];
    }
    return choose(good, best, n, a.o, s.tokens.size());
}

void Scheduler::add(Seat& s, int64_t t) {
    Answer& a = *s.answer;
    if (!a.numbers.written++) a.numbers.first = now() - a.start;
    const size_t before = a.text.size();
    if (!m->text.next(t, a.place, a.text)) {
        finish(s, Answer::STOP);
        return;
    }
    s.push(t);
    size_t longest = 0, cut = std::string::npos;
    for (auto& x : a.o.stop) longest = std::max(longest, x.size());
    for (auto& x : a.o.stop) cut = std::min(cut, a.text.find(x, before - std::min(before, longest - 1)));
    if (cut != std::string::npos) {
        a.text.resize(cut);
        finish(s, Answer::STOP);
        return;
    }
    a.musing = m->text.musing(a.musing, t, a.place);
    a.mused += a.musing;
    if (const int most = a.o.thoughts; a.musing && most && a.mused >= most) {
        // At the end of a line, soon also at the end of a sentence, and then anywhere.
        const std::string& x = a.text;
        const size_t n = x.size();
        const bool line = n && x[n - 1] == '\n', full = n > 1 && std::strchr(".!?", x[n - 1]) && !std::isdigit(uint8_t(x[n - 2]));
        const int late = a.mused - most;
        if (line || (full && late >= most / 16 + 16) || late >= most / 8 + 32) {
            const auto write = [&](const std::vector<int64_t>& v) {
                for (int64_t i : v) s.push(i);
                a.numbers.written += int(v.size());
            };
            if (!line && !m->text.hint().empty()) {
                std::vector<int64_t> gap;
                m->text.encode("\n\n", false, gap);
                write(gap);
            }
            write(m->text.hint());
            write(m->text.finish());
            for (int64_t i : m->text.finish()) m->text.next(i, a.place, a.text);
            a.musing = false;
        }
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

// Forgets the conversation of a seat.
void Scheduler::restart(Seat& s) {
    zd_session_close(s.session);
    s.session = zd_session_open(m, limits.context);
    s.tokens.clear();
    s.fed = 0;
    s.keep(0);
}

void Scheduler::finish(Seat& s, Answer::State state, const char* error) {
    std::shared_ptr<Answer> a = std::move(s.answer);
    s.answer = nullptr;
    s.waits = false;
    s.tokens.resize(std::min(s.fed, s.tokens.size()));
    s.keep(s.tokens.size());
    s.used = ++clock;
    a->numbers.total = now() - a->start;
    publish(*a, true);
    if (state == Answer::FAILED) restart(s);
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
