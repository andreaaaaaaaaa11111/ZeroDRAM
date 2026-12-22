// Conversations: a session with its cache, and the caches that do not stay in memory.
#pragma once
#include "cipher.hpp"
#include "model.hpp"
#include <cstdlib>
struct zd_session{
    zd_model* m;int limit,cap,n=0;
    zd::Map kv;                   // the whole cache. With a file: the panel (32 positions) that is being filled, for all layers
    std::atomic<bool> busy{false};
    struct View{uint8_t* p;size_t step;} view[2]; // where the panels of even and odd layers are now, see record()
    int file=-1,stored=0,sealed=0;std::vector<uint64_t> stamp; // file: finished panels. stored: positions in kv and file. sealed: panels of the views that are encrypted. stamp: number of every panel for the cipher
    zd_session(zd_model* model,int c);
    ~zd_session(){if(file>=0)close(file);zd_close(m);}
    zd_session(const zd_session&)=delete;zd_session& operator=(const zd_session&)=delete;
    // Kind 0 stores FP32 rows, kind 1 one record per layer, head and 32 positions. Records of the same positions are neighbours.
    float* keys(int l,int g)const{return reinterpret_cast<float*>(kv.p)+(size_t(l)*2*size_t(m->h.kv)+size_t(g))*size_t(cap)*zd::HD;} // [cap/16][64][16]
    float* values(int l,int g)const{return keys(l,int(m->h.kv)+g);}                                                               // [cap][64]
    uint8_t* record(const zd::Slot& c,int panel)const{const View& v=view[c.layer&1];return v.p+size_t(panel)*v.step+c.at;}
    const uint8_t* open(const zd::Slot& c,int panel,size_t from,size_t bytes,uint8_t* room)const; // a part of a record. Uses room if it is encrypted
    int64_t region(int l)const;                      // of a layer in the file
    void rewind(int n);                              // forget the positions from n on
    void fetch(const zd::Slot& c,int panel,uint8_t* to)const; // one record between passes
};
namespace zd {
constexpr const char* NO_FILE="cannot use the temporary file of the conversation";
// The panels of a session are in an unnamed temporary file, layer after layer, encrypted with a key that exists only in memory.
// During a pass one thread reads the next layer and writes the new panels of the last one.
class Spill{
public:
    explicit Spill(zd_model& model):m(model),helper([this]{work();}){}
    ~Spill(){{std::lock_guard<std::mutex> g(lock);stop=true;}wake.notify_all();helper.join();}
    Spill(const Spill&)=delete;Spill& operator=(const Spill&)=delete;
    void begin(zd_session* s,int first,int count){ // this pass appends positions to the session
        const int full=(first+count)/R;need(first==s->stored,"unexpected position");if(s->stamp.size()<size_t(full))s->stamp.resize(size_t(full));
        for(int p=first/R;p<full;p++)s->stamp[size_t(p)]=++number;
        s->sealed=first/R;guests.push_back({s,first,first+count,0,first/R!=full&&(first+count)%R?Map(m.segment):Map()});}
    void run(){ // the pass starts
        size_t size=0,used=0;for(auto& g:guests){g.at=size;size+=size_t(g.s->region(1));used+=size_t((g.after+R-1)/R)*m.widest;}
        size_t most=peak.load(std::memory_order_relaxed);if(window.n<2*size||used*4<most){window=Map(2*size);most=0;} // give back what one long conversation needed
        peak.store(std::max(most,used),std::memory_order_relaxed);half=size;{std::lock_guard<std::mutex> g(lock);loaded=freed=0;failed=skip=false;busy=true;}wake.notify_all();}
    bool ready(int l)const{return loaded.load(std::memory_order_acquire)>l;} // the views are those of layer l
    bool broken()const{return failed.load(std::memory_order_relaxed);}
    void acquire(int l){std::unique_lock<std::mutex> g(lock);done.wait(g,[&]{return ready(l)||failed;});need(ready(l),NO_FILE);}
    void release(int l){{std::lock_guard<std::mutex> g(lock);freed=l+1;}wake.notify_all();} // no thread uses the panels of layer l any more
    void end(bool good){ // waits for the file. Without success the sessions stay as they were
        {std::unique_lock<std::mutex> g(lock);if(!good){skip=true;freed=int(m.h.layers);wake.notify_all();}done.wait(g,[&]{return !busy;});good&=!failed;}
        if(good)for(auto& g:guests){if(g.tail.p)std::swap(g.s->kv,g.tail);g.s->stored=g.after;}
        guests.clear();need(!failed,NO_FILE);}
    size_t bytes()const{return 2*peak.load(std::memory_order_relaxed);} // pages of the window that were used
    Cipher cipher;
private:
    struct Guest{zd_session* s;int before,after;size_t at;Map tail;}; // tail: the unfinished panel after this pass, if it is another one. Until the end nothing in the session is lost
    uint8_t* panels(const Guest& g,int l)const{return window.p+size_t(l&1)*half+g.at;}
    void load(int l){
        const size_t w=m.width(l);
        for(auto& g:guests){
            uint8_t* p=panels(g,l);const size_t sealed=size_t(g.before/R)*w;if(sealed)transfer(g.s->file,false,p,(sealed+size_t(PAGE)-1)/size_t(PAGE)*size_t(PAGE),g.s->region(l),NO_FILE);
            if(g.before%R)std::memcpy(p+sealed,g.s->kv.p+m.place[size_t(l)],w);
            g.s->view[l&1]={p-m.place[size_t(l)],w};}}
    void store(int l){
        const size_t w=m.width(l);
        for(auto& g:guests){
            uint8_t* p=panels(g,l);const int first=g.before/R,full=g.after/R;if(g.after%R)std::memcpy((g.tail.p?g.tail:g.s->kv).p+m.place[size_t(l)],p+size_t(full)*w,w);
            for(int i=first;i<full;i++)cipher.apply(g.s->stamp[size_t(i)],uint64_t(l)<<32,p+size_t(i)*w,p+size_t(i)*w,w);
            if(full>first)transfer(g.s->file,true,p+size_t(first)*w,size_t(full-first)*w,g.s->region(l)+int64_t(size_t(first)*w),NO_FILE);}}
    void work(){
        const int L=int(m.h.layers);std::unique_lock<std::mutex> g(lock);
        for(;;){
            wake.wait(g,[&]{return stop||busy;});if(stop)return;
            for(int l=0;l<L+2;l++){
                if(l>1){wake.wait(g,[&]{return freed>l-2;});if(!skip&&!failed){g.unlock();bool ok=true;try{store(l-2);}catch(...){ok=false;}g.lock();if(!ok)failed=true;}}
                if(l<L){if(!skip&&!failed){g.unlock();bool ok=true;try{load(l);}catch(...){ok=false;}g.lock();if(!ok)failed=true;}
                    if(!failed)loaded.store(l+1,std::memory_order_release);
                    done.notify_all();}
                if(failed)freed=L;
            }
            busy=false;done.notify_all();}
    }
    zd_model& m;std::vector<Guest> guests;Map window;size_t half=0;std::atomic<size_t> peak{0};uint64_t number=0;
    std::mutex lock;std::condition_variable wake,done;std::atomic<int> loaded{0};std::atomic<bool> failed{false};int freed=0;bool stop=false,busy=false,skip=false;std::thread helper;
};
}
