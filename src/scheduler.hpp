// Several answers at once. One thread owns all sessions, and every pass over the weights carries the next token of each
// conversation, guesses for the tokens after it, and pieces of new prompts. The company never changes an answer: the engine
// gives the same bits for every split, and the random number of a token depends only on the seed and on its position.
#pragma once
#include "model.hpp"
#include <condition_variable>
#include <deque>
#include <unordered_map>
namespace zd {
struct Options{ // temperature 0: always the best token. limit: most tokens of the answer. guess: see Seat::guess
    double temperature=.2,top_p=.9;int top_k=40,limit=1024;uint64_t seed=0;std::vector<std::string> stop;bool guess=true;
};
class Answer{
public:
    enum State{OPEN,STOP,LENGTH,CANCELLED,FAILED};
    State read(std::string& text,int milliseconds); // adds new text; waits for some if there is none. OPEN: more may come
    void cancel(){__atomic_store_n(&quit,1,__ATOMIC_RELAXED);}
    struct Numbers{int prompt=0,reused=0,written=0,passes=0;double wait=0,first=0,total=0;}; // tokens, then seconds: in the queue, to the first token, all
    Numbers numbers;std::string error;                                                       // valid at the end
private:
    friend class Scheduler;
    std::vector<int64_t> tokens;Options o;std::string owner,text,ready;size_t sent=0;int32_t quit=0;State state=OPEN;double start=0;std::mutex lock;std::condition_variable more;
};
class Scheduler{
public:
    struct Limits{int sessions=8,context=0,queue=64;int64_t cache=int64_t(1)<<30;}; // context 0: all positions of the model. cache: bytes of all conversations before idle ones are forgotten
    struct Totals{int64_t answers=0,written=0,passes=0,guessed=0,right=0,reused=0;int sessions=0,active=0,waiting=0;int64_t cache=0;};
    Scheduler(zd_model*,Limits);
    ~Scheduler();
    // Conversations with the same owner may continue from each other's cache. Different owners cannot notice each other's prompts.
    std::shared_ptr<Answer> ask(std::vector<int64_t> prompt,Options,std::string owner={});
    Totals totals();
    int context()const{return limits.context;}
private:
    struct Seat{ // a session, its tokens (the first `fed` are in the cache) and the answer that is being written, if any
        zd_session* session=nullptr;std::string owner;std::vector<int64_t> tokens;size_t fed=0;uint64_t used=0;std::shared_ptr<Answer> answer;
        // Guesses copy what followed the last three tokens at their previous occurrence. They are checked before use.
        std::unordered_map<uint64_t,uint32_t> after;double trust=.6;
        void push(int64_t token);
        size_t guess(int most)const; // position of the continuation, 0 for none
        ~Seat(){if(session)zd_session_close(session);}
    };
    void work();
    void admit();
    void pass();
    void add(Seat&,int64_t token);
    void finish(Seat&,Answer::State,const char* error="");
    void publish(Answer&,bool all);
    int reach(const Seat&,int writers)const;
    void measure();
    int64_t bytes(size_t tokens)const{return int64_t((tokens+R-1)/R)*unit;}
    zd_model* m;Limits limits;int64_t unit=0;std::vector<std::unique_ptr<Seat>> seat;uint64_t clock=0;double cost[3]={1,1,1}; // of a pass with 1, 2, and 3 or more tokens
    std::mutex lock;std::condition_variable wake;std::deque<std::shared_ptr<Answer>> queue;Totals sum;bool stop=false;std::thread thread;
};
double now(); // seconds
}
