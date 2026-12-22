// Weights that do not stay in memory. Every pass uses the pieces of the file in the same order, so two threads read them ahead
// into a few slots. The system is told not to cache these reads.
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
constexpr size_t WIDTH=512<<10;         // two reads of this size at a time reach the full speed of a fast disk
struct Piece{int64_t from,to;const uint8_t* base=nullptr;}; // part of the file. base: where offset 0 of the file would be, for pieces that stay
inline int64_t first_page(int64_t from){return from/PAGE*PAGE;}
inline size_t room(const Piece& p){return size_t((p.to+SPARE+PAGE-1)/PAGE*PAGE-first_page(p.from));}
inline void transfer(int file,bool write,uint8_t* p,size_t n,int64_t at,const char* error){ // up to the end of the file
    while(n){
        const ssize_t k=write?pwrite(file,p,n,at):pread(file,p,n,at);if(k<0&&errno==EINTR)continue;
        if(!k&&!write)return;
        if(k<=0)throw std::runtime_error(error);
#if !defined(__APPLE__)
        if(!write)posix_fadvise(file,at,k,POSIX_FADV_DONTNEED);
#endif
        p+=k;at+=k;n-=size_t(k);}}
inline const uint8_t* load(int file,const Piece& p,uint8_t* to){ // room(p) bytes at `to`, returns the base. Throws
    const int64_t at=first_page(p.from);transfer(file,false,to,size_t((p.to-at+PAGE-1)/PAGE*PAGE),at,"cannot read the weight file");return to-at;}
class Feed{
public:
    static constexpr int SLOTS=4;
    Feed(int fd,const std::vector<Piece>& all):file(fd),piece(all),place(all.size()){ // takes the file over
        size_t width=0;for(size_t i=0;i<all.size();i++){place[i]=turn.size();if(!all[i].base){turn.push_back(int(i));width=std::max(width,room(all[i]));}}
        slot.resize(std::min<size_t>(SLOTS,turn.size()));ring=Map(width*slot.size());for(size_t i=0;i<slot.size();i++)slot[i].p=ring.p+i*width;
        for(size_t i=0;i<std::min<size_t>(3,slot.size());i++)reader.emplace_back([this]{read();});
    }
    ~Feed(){{std::lock_guard<std::mutex> g(lock);stop=true;}work.notify_all();for(auto& t:reader)t.join();close(file);}
    Feed(const Feed&)=delete;Feed& operator=(const Feed&)=delete;
    // Pieces i, i+1, .. come next, and nobody uses a piece now. What was read ahead stays if the first of them is there.
    void start(int i){
        const size_t n=turn.size();if(!n)return;
        {std::lock_guard<std::mutex> g(lock);const size_t first=place[size_t(i)]%n;size_t run=0;while(run<slot.size()&&find(turn[(first+run)%n]))run++;
            for(auto& s:slot)if(s.piece>=0&&(place[size_t(s.piece)]+n-first)%n>=run){if(s.ready)s={s.p};else s.stale=true;}
            next=(first+run)%n;halted=false;}
        work.notify_all();}
    void halt(){{std::lock_guard<std::mutex> g(lock);halted=true;}done.notify_all();} // the pass ends early: nobody waits any longer
    const uint8_t* take(int i){ // waits for a piece
        if(const uint8_t* b=piece[size_t(i)].base)return b;
        std::unique_lock<std::mutex> g(lock);const Slot* s=nullptr;done.wait(g,[&]{s=find(i);return failed||halted||(s&&s->ready);});
        if(failed)throw std::runtime_error("cannot read the weight file");
        if(halted)throw std::runtime_error("interrupted");
        return s->base;}
    void drop(int i){ // its slot is free again
        if(piece[size_t(i)].base)return;
        {std::lock_guard<std::mutex> g(lock);if(Slot* s=find(i))*s={s->p};}
        work.notify_one();}
    const uint8_t* kept(int i)const{return piece[size_t(i)].base;}
    int fd()const{return file;}
    size_t bytes()const{return ring.n;}
private:
    struct Slot{uint8_t* p;int piece=-1;bool ready=false,stale=false;const uint8_t* base=nullptr;}; // stale: being read, but not wanted any more
    Slot* find(int i){for(auto& s:slot)if(s.piece==i&&!s.stale)return &s;return nullptr;}
    Slot* free(){ // a slot for the next piece, unless that one is still in use: then there are not more pieces than slots
        if(!failed&&!find(turn[next]))for(auto& s:slot)if(s.piece<0)return &s;
        return nullptr;}
    void read(){
        std::unique_lock<std::mutex> g(lock);
        for(;;){
            Slot* s=nullptr;work.wait(g,[&]{return stop||(s=free());});if(stop)return;
            const int i=turn[next];next=(next+1)%turn.size();s->piece=i;g.unlock();const uint8_t* base=nullptr;try{base=load(file,piece[size_t(i)],s->p);}catch(...){}
            g.lock();failed|=!base;if(s->stale)*s={s->p};else{s->base=base;s->ready=base;}done.notify_all();}
    }
    int file;std::vector<Piece> piece;std::vector<int> turn;std::vector<size_t> place;Map ring;std::vector<Slot> slot;
    std::mutex lock;std::condition_variable work,done;size_t next=0;bool stop=false,failed=false,halted=false;std::vector<std::thread> reader;
};
}
