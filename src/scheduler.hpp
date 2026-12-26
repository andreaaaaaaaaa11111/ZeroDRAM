// Several answers at once. One thread owns all sessions, and every pass over the weights carries the next token of each
// conversation, guesses for the tokens after it, and pieces of new prompts. The company never changes an answer: the
// engine gives the same bits for every split, and the random number of a token depends only on the seed and on its
// position. This also holds for guesses. The large model checks them all in the pass that also computes the next token.
// They come from what followed the same words earlier in the conversation, from the table of likely next tokens in the
// weight file, or from a draft model, which chooses with the random numbers that the large model will use, so it is
// right more often.
#pragma once
#include "model.hpp"
#include "plain.hpp"
#include <condition_variable>
#include <deque>
#include <optional>
#include <stdexcept>

namespace zd {
struct TooLong : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

struct Options {
    double temperature = .2, top_p = .9; // temperature 0: always the best token
    int top_k = 40;
    int limit = 1024; // most tokens of the answer. 0: only read the prompt, for the next one that begins like it
    uint64_t seed = 0;
    std::vector<std::string> stop;
    bool guess = true; // false: one pass per token
    int thoughts = 0;  // most tokens of the thoughts, 0: no limit. Then the answer begins at the end of the line
    std::optional<Plain> plain; // no emojis, except for these
};

class Answer {
public:
    enum State { OPEN, STOP, LENGTH, CANCELLED, FAILED };

    // Adds new text to `text`, and waits for some if there is none. OPEN: more may come.
    State read(std::string& text, int milliseconds);

    void cancel() { __atomic_store_n(&quit, 1, __ATOMIC_RELAXED); }

    // So many tokens of the prompt have been read.
    int done() const { return fed.load(std::memory_order_relaxed); }

    struct Numbers {
        int prompt = 0, reused = 0, written = 0, passes = 0;
        double wait = 0, first = 0, total = 0; // seconds: in the queue, to the first token, all
    };

    // Valid at the end.
    Numbers numbers;
    std::string error;

private:
    friend class Scheduler;
    std::vector<int64_t> tokens;
    Options o;
    std::string owner, text, ready;
    size_t sent = 0;
    int place = 0; // see Text::next
    bool musing = false; // it is inside of its thoughts
    int mused = 0;       // and these have so many tokens
    int32_t quit = 0;
    std::atomic<int> fed{0};
    State state = OPEN;
    double start = 0;
    std::mutex lock;
    std::condition_variable more;
};

// Where the last two or three tokens of a conversation occurred before.
class Echo {
public:
    void push(const std::vector<int64_t>& all); // after a token was added
    // Position after the previous occurrence of the `count` tokens that end here, 0 for none.
    size_t find(const std::vector<int64_t>& all, const int64_t* end, int count) const;

    void clear() {
        for (auto& t : last) t.clear();
    }

private:
    static size_t hash(const int64_t* end, int count) {
        uint64_t k = 0;
        for (int i = count; i; i--) k = k * 0x9E3779B97F4A7C15ull + uint64_t(end[-i]) + 1;
        return size_t(k ^ k >> 29);
    }

    void add(const std::vector<int64_t>& all, size_t n); // the contexts before token n-1
    // For contexts of two and of three tokens. A newer one replaces an older one with the same hash.
    std::vector<uint32_t> last[2];
};

class Scheduler {
public:
    struct Limits {
        int sessions = 8;
        int context = 0; // tokens of a conversation, 0: all positions of the model
        int queue = 64;
        int64_t cache = int64_t(1) << 30; // bytes of all conversations before idle ones are forgotten
    };

    struct Totals {
        int64_t answers = 0, written = 0, passes = 0, guessed = 0, right = 0, reused = 0;
        int64_t drafted = 0, drafted_right = 0; // the guesses of the draft model
        int sessions = 0, active = 0, waiting = 0;
        int64_t cache = 0, filed = 0; // bytes of the conversations, and of what is in temporary files
    };

    // draft: a smaller model with the same tokens that writes ahead.
    Scheduler(zd_model*, Limits, zd_model* draft = nullptr);

    ~Scheduler() { end(); }

    // Conversations with the same owner may continue from each other's cache. Different owners cannot notice each
    // other's prompts.
    std::shared_ptr<Answer> ask(std::vector<int64_t> prompt, Options, std::string owner = {});
    Totals totals();
    // Cancels all answers. No others are possible afterwards.
    void end();

    int context() const { return limits.context; }
    int longest() const { return fits; } // the same without a wish: what the model and the memory allow

    zd_model* helper() const { return draft; }

private:
    // One conversation.
    struct Seat {
        zd_session* session = nullptr;
        std::string owner;
        std::vector<int64_t> tokens;
        size_t fed = 0;                 // so many tokens are in the cache
        uint64_t used = 0;              // when it was used
        std::shared_ptr<Answer> answer; // the one that is being written, if any
        bool waits = false;             // until the others have finished, as there is no room beside them
        zd_session* aid = nullptr;      // the session of the draft model
        size_t aided = 0;               // and its tokens
        // Guesses are copies from the conversation (kind 0), tokens of the draft model (1) or of the table (2). ease:
        // how much more often than expected those of a kind were right lately, as an addition to the log odds.
        Echo echo;
        double ease[3] = {};

        void push(int64_t token) {
            tokens.push_back(token);
            echo.push(tokens);
        }

        // Tokens that must be read. The last one is only needed for an answer.
        size_t due() const { return tokens.size() - fed - !answer->o.limit; }

        double chance(int kind, double expected) const;
        double expected(int kind, double chance) const; // the other way round

        // The draft model forgets all tokens after the first n.
        void keep(size_t n) {
            if (aided > n) {
                aided = n;
                if (zd_truncate(aid, int(n))) aided = 0;
            }
        }

        ~Seat() {
            zd_session_close(session);
            zd_session_close(aid);
        }
    };

    struct Guess {
        int64_t token;
        int kind;
        int after;         // the guess that it follows, -1: the last token of the conversation
        double right, all; // chance that it is right there, and that all on the way to it are, too
    };

    // The guesses for one answer in a pass. They form a tree: only one of those with the same `after` can be right.
    struct Plan {
        Seat* s;
        int most;  // so many are allowed
        int deep;  // so many behind each other
        int write; // so many come from the draft model
        bool line; // every guess must follow the one before
        std::vector<Guess> guess;

        // Each follows the one before, so the session can take them as they are.
        bool chain() const {
            for (size_t i = 0; i < guess.size(); i++)
                if (guess[i].after != int(i) - 1) return false;
            return true;
        }
    };

    void work();
    void admit();
    void pass();
    void add(Seat&, int64_t token);
    // The next token. x: the state that it comes from, id, score: the best ones.
    int64_t next(const Seat&, const float* x, const uint32_t* id, const float* score);
    void finish(Seat&, Answer::State, const char* error = "");
    void restart(Seat&);
    void publish(Answer&, bool all);
    void foresee(Plan&) const;
    void weigh(std::vector<Plan>&, int others);
    void write_ahead(std::vector<Plan>&);
    double cost(int rows) const;
    void learn(int rows, double seconds);

    int64_t bytes(size_t tokens) const { return int64_t((tokens + R - 1) / R) * unit; }

    zd_model* m;
    Limits limits;
    int64_t unit = 0;
    int fits = 0; // tokens of the longest conversation
    std::vector<std::unique_ptr<Seat>> seat;
    bool less();
    uint64_t clock = 0;
    zd_model* draft;
    // Seconds of a pass with 1, 2, 3, 4, up to 6, 8, 12, 16, .. 256 rows, of a pass of the draft model, and for the choice
    // of a token. The last one is in `pace` if the table of all tokens comes from the disk.
    double pace[16] = {}, step = 0, glance = 0;
    int wide = 7; // look for so many guesses for an answer, more than were worth a try lately
    // Results of a pass, and the best tokens after its rows. Kept, so the heap stays small.
    std::vector<float> states, asked, scores;
    std::vector<uint32_t> found;
    std::mutex lock;
    std::condition_variable wake;
    std::deque<std::shared_ptr<Answer>> queue;
    Totals sum;
    bool stop = false;
    std::thread thread;
};

double now(); // seconds
} // namespace zd
