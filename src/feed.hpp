// Weights that do not stay in memory. Every pass uses the layers and the parts of the token table in the same order, so two
// threads read them ahead into a few slots. The system is told not to cache these reads.
#pragma once
#include "map.hpp"
#include <cerrno>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>
#include <fcntl.h>
namespace zd {
constexpr int64_t PAGE=16384,SPARE=512; // unit of the reads; kernels may touch this many bytes after a piece
struct Piece{int64_t from,to;const uint8_t* base=nullptr;}; // part of the file. base: where offset 0 of the file would be, for pieces that stay
inline int64_t first_page(int64_t from){return from/PAGE*PAGE;}
inline size_t room(const Piece& p){return size_t((p.to+SPARE+PAGE-1)/PAGE*PAGE-first_page(p.from));}
inline const uint8_t* load(int file,const Piece& p,uint8_t* to){ // room(p) bytes at `to`, returns the base. Throws
    int64_t at=first_page(p.from);const uint8_t* base=to-at;
    while(at<p.to){
        const ssize_t n=pread(file,to,size_t((p.to-at+PAGE-1)/PAGE*PAGE),at);if(n<0&&errno==EINTR)continue;
        if(n<=0)throw std::runtime_error("cannot read the weight file");
#if !defined(__APPLE__)
        posix_fadvise(file,at,n,POSIX_FADV_DONTNEED);
#endif
        at+=n;to+=n;}
    return base;}
class Feed{
public:
    static constexpr int SLOTS=3;
    Feed(int fd,const std::vector<Piece>& all):file(fd),piece(all),place(all.size()){ // takes the file over
        size_t width=0;for(size_t i=0;i<all.size();i++)if(!all[i].base){place[i]=turn.size();turn.push_back(int(i));width=std::max(width,room(all[i]));}
        slot.resize(std::min<size_t>(SLOTS,turn.size()));ring=Map(width*slot.size());for(size_t i=0;i<slot.size();i++)slot[i].p=ring.p+i*width;
        for(size_t i=0;i<std::min<size_t>(2,slot.size());i++)reader.emplace_back([this]{read();});
    }
    ~Feed(){{std::lock_guard<std::mutex> g(lock);stop=true;}work.notify_all();for(auto& t:reader)t.join();close(file);}
    Feed(const Feed&)=delete;Feed& operator=(const Feed&)=delete;
    const uint8_t* take(int i){ // waits for a piece and holds it
        if(const uint8_t* b=piece[size_t(i)].base)return b;
        std::unique_lock<std::mutex> g(lock);
        for(;;){
            if(failed)throw std::runtime_error("cannot read the weight file");
            Slot* s=find(i);if(s&&s->ready){s->held=true;return s->base;}
            if(!s){next=place[size_t(i)];for(auto& x:slot)if(x.ready&&!x.held)x={x.p};work.notify_all();} // a jump: what was read ahead is of no use
            done.wait(g);}
    }
    void drop(int i){ // its slot is free again
        if(piece[size_t(i)].base)return;
        {std::lock_guard<std::mutex> g(lock);if(Slot* s=find(i))*s={s->p};}
        work.notify_one();}
    void reset(){std::lock_guard<std::mutex> g(lock);for(auto& s:slot)s.held=false;} // after a pass that ended early
    const uint8_t* kept(int i)const{return piece[size_t(i)].base;}
    int fd()const{return file;}
    size_t bytes()const{return ring.n;}
private:
    struct Slot{uint8_t* p;int piece=-1;bool ready=false,held=false;const uint8_t* base=nullptr;};
    Slot* find(int i){for(auto& s:slot)if(s.piece==i)return &s;return nullptr;}
    void read(){
        std::unique_lock<std::mutex> g(lock);
        for(;;){
            Slot* s=nullptr;work.wait(g,[&]{s=failed?nullptr:find(-1);return stop||s;});if(stop)return;
            const int i=turn[next];next=(next+1)%turn.size();if(find(i))continue; // there are not more slots than pieces, so this ends
            s->piece=i;g.unlock();const uint8_t* base=nullptr;try{base=load(file,piece[size_t(i)],s->p);}catch(...){}
            g.lock();s->base=base;s->ready=base;failed|=!base;done.notify_all();}
    }
    int file;std::vector<Piece> piece;std::vector<int> turn;std::vector<size_t> place;Map ring;std::vector<Slot> slot;
    std::mutex lock;std::condition_variable work,done;size_t next=0;bool stop=false,failed=false;std::vector<std::thread> reader;
};
}
