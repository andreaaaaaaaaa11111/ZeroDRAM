#include "scheduler.hpp"
#include <chrono>
namespace zd {
namespace {
constexpr int ROWS=256,AHEAD=16,LONG=1024; // tokens of a pass, longest guess, prompt tokens of a pass with a single conversation
double uniform(uint64_t seed,uint64_t n){uint64_t z=seed+0x9E3779B97F4A7C15ull*(n+1);z=(z^z>>30)*0xBF58476D1CE4E5B9ull;z=(z^z>>27)*0x94D049BB133111EBull;return double((z^z>>31)>>11)*0x1p-53;}
int64_t choose(const uint32_t* id,const float* score,const Options& o,uint64_t position){ // from the best tokens, in order
    if(o.temperature<=0)return id[0];
    double w[1024],sum=0,part=0;int n=0;for(int i=0;i<o.top_k;i++)sum+=w[i]=std::exp((double(score[i])-double(score[0]))/o.temperature);
    while(n<o.top_k&&(!n||part<o.top_p*sum))part+=w[n++]; // the fewest tokens with this share of the weight
    double u=uniform(o.seed,position)*part;for(int i=0;i<n-1;i++)if((u-=w[i])<0)return id[i];
    return id[n-1];}
}
double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
Answer::State Answer::read(std::string& out,int ms){
    std::unique_lock<std::mutex> g(lock);if(ready.empty()&&state==OPEN)more.wait_for(g,std::chrono::milliseconds(ms),[&]{return !ready.empty()||state!=OPEN;});
    out+=ready;ready.clear();return state;}
void Scheduler::Seat::push(int64_t t){
    tokens.push_back(t);const size_t n=tokens.size();if(n>3)after[uint64_t(tokens[n-4])<<40|uint64_t(tokens[n-3])<<20|uint64_t(tokens[n-2])]=uint32_t(n-1);} // what came before the newest token
size_t Scheduler::Seat::guess(int most)const{
    const size_t n=tokens.size();if(n<3||most<1)return 0;const auto i=after.find(uint64_t(tokens[n-3])<<40|uint64_t(tokens[n-2])<<20|uint64_t(tokens[n-1]));return i==after.end()||i->second>=n?0:i->second;}
Scheduler::Scheduler(zd_model* model,Limits l):m(model),limits(l){
    int64_t v[10];zd_info(m,v);unit=v[9];limits.context=l.context>0?int(std::min<int64_t>(l.context,v[6])):int(v[6]);need(limits.sessions>0&&limits.sessions<=ROWS/2&&limits.context>=16&&limits.queue>0,"invalid limits");
    measure();thread=std::thread([this]{work();});}
Scheduler::~Scheduler(){{std::lock_guard<std::mutex> g(lock);stop=true;}wake.notify_all();thread.join();}
void Scheduler::measure(){ // how much longer a pass takes with a guess
    zd_session* s=zd_session_open(m,64);need(s,zd_error());std::vector<float> h(size_t(m->h.dim));
    for(int round=0;round<3;round++)for(int n=1;n<=3;n++){zd_lane v[3];for(int i=0;i<n;i++)v[i]={s,m->text.ready()?m->text.end():0,i==n-1?h.data():nullptr};const double t=now();if(zd_run(v,n))break;const double d=now()-t;cost[n-1]=round?std::min(cost[n-1],d):d;}
    zd_session_close(s);}
std::shared_ptr<Answer> Scheduler::ask(std::vector<int64_t> prompt,Options o,std::string owner){
    if(prompt.empty())throw std::invalid_argument("empty prompt");if(prompt.size()>=size_t(limits.context))throw std::invalid_argument("the prompt has "+std::to_string(prompt.size())+" tokens, the context holds "+std::to_string(limits.context));
    for(int64_t t:prompt)if(t<0||t>=m->h.vocab)throw std::invalid_argument("invalid token");
    if(!(o.temperature>=0&&o.temperature<=100&&o.top_p>=0&&o.top_p<=1)||o.limit<1)throw std::invalid_argument("invalid sampling options");
    o.top_k=o.top_k<=0?1024:std::min(o.top_k,1024);o.top_k=int(std::min<int64_t>(o.top_k,m->h.vocab));std::erase_if(o.stop,[](const std::string& s){return s.empty();});
    auto a=std::make_shared<Answer>();a->numbers.prompt=int(prompt.size());a->tokens=std::move(prompt);a->o=std::move(o);a->owner=std::move(owner);a->start=now();
    {std::lock_guard<std::mutex> g(lock);need(!stop,"shutting down");if(queue.size()>=size_t(limits.queue))fail("too many waiting requests");queue.push_back(a);}
    wake.notify_all();return a;}
Scheduler::Totals Scheduler::totals(){std::lock_guard<std::mutex> g(lock);Totals t=sum;t.waiting=int(queue.size());return t;}
void Scheduler::work(){
    for(;;){
        {std::unique_lock<std::mutex> g(lock);sum.sessions=int(seat.size());sum.active=0;sum.cache=0;for(auto& s:seat){sum.active+=s->answer!=nullptr;sum.cache+=bytes(s->fed);}
            wake.wait(g,[&]{return stop||!queue.empty()||sum.active;});if(stop)break;}
        try{admit();pass();}catch(const std::exception& e){for(auto& s:seat)if(s->answer)finish(*s,Answer::FAILED,e.what());}}
    for(auto& s:seat)if(s->answer)finish(*s,Answer::CANCELLED);
    std::lock_guard<std::mutex> g(lock);for(auto& a:queue){std::lock_guard<std::mutex> h(a->lock);a->state=Answer::CANCELLED;a->more.notify_all();}queue.clear();}
void Scheduler::admit(){
    for(;;){
        std::shared_ptr<Answer> a;{std::lock_guard<std::mutex> g(lock);if(queue.empty())return;a=queue.front();}
        Seat *best=nullptr,*old=nullptr;size_t same=0; // the longest common beginning, and the seat that was idle for the longest time
        for(auto& s:seat){
            if(!s->answer&&(!old||s->used<old->used))old=s.get();if(s->owner!=a->owner)continue;
            const size_t n=size_t(std::mismatch(s->tokens.begin(),s->tokens.begin()+int64_t(std::min(s->fed,a->tokens.size()-1)),a->tokens.begin()).first-s->tokens.begin());
            if(n>same||(n==same&&n&&best->answer&&!s->answer)){same=n;best=s.get();}}
        const bool room=seat.size()<size_t(limits.sessions);if(!room&&!old)return; // all are busy
        {std::lock_guard<std::mutex> g(lock);queue.pop_front();}
        a->numbers.wait=now()-a->start;Seat* s=nullptr;
        // Go on in the same session if little of it would be lost. Otherwise copy the common beginning: both share its memory.
        if(best&&!best->answer&&(best->fed-same<=64||(!room&&old==best)))s=best;
        else{
            zd_session* copy=best&&same>=R?zd_fork(best->session):nullptr;if(!copy)same=0;
            if(room){seat.push_back(std::make_unique<Seat>());s=seat.back().get();}else{s=old;zd_session_close(s->session);s->session=nullptr;}
            s->session=copy?copy:zd_session_open(m,limits.context);}
        const bool ok=s->session&&!zd_truncate(s->session,int(same));s->owner=a->owner;s->fed=same;s->tokens.clear();s->after.clear();s->trust=.6;for(int64_t t:a->tokens)s->push(t);
        a->tokens.clear();a->numbers.reused=int(same);s->answer=a;if(!ok)finish(*s,Answer::FAILED,zd_error());
        // Idle conversations are forgotten, the oldest first, when all together are too large.
        for(;;){int64_t n=0;size_t oldest=seat.size();for(size_t i=0;i<seat.size();i++){n+=bytes(seat[i]->tokens.size());if(!seat[i]->answer&&(oldest==seat.size()||seat[i]->used<seat[oldest]->used))oldest=i;}
            if(n<=limits.cache||oldest==seat.size())break;seat.erase(seat.begin()+int64_t(oldest));}
    }
}
int Scheduler::reach(const Seat& s,int writers)const{ // tokens to guess: the best expected number of tokens per unit of time
    if(!s.answer->o.guess)return 0;const double p=std::min(s.trust,.98);if(writers>2)return p<.3?1:p<.8?4:AHEAD; // the pass is large anyway
    const double one=1/cost[0],two=(1+p)/cost[1],many=1/(1-p)/cost[2];return many>one&&many>two?(p<.8?6:AHEAD):two>one?1:0;}
void Scheduler::pass(){
    struct Share{Seat* s;int first,count,given;}; // lanes of a seat: tokens of the conversation, then guesses
    std::vector<Seat*> writers,readers;for(auto& s:seat)if(s->answer){if(__atomic_load_n(&s->answer->quit,__ATOMIC_RELAXED)){finish(*s,Answer::CANCELLED);continue;}(s->tokens.size()-s->fed==1?writers:readers).push_back(s.get());}
    if(writers.empty()&&readers.empty())return;
    const size_t D=size_t(m->h.dim);std::vector<int64_t> feed;std::vector<Share> piece;std::vector<float> state;feed.reserve(ROWS);
    if(writers.empty()&&readers.size()==1&&readers[0]->tokens.size()-readers[0]->fed>ROWS/4){ // one long prompt
        Seat& s=*readers[0];const int n=int(std::min<size_t>(s.tokens.size()-s.fed,LONG));state.resize(D);s.answer->numbers.passes++;
        if(zd_append(s.session,s.tokens.data()+s.fed,n,ZD_ROW,state.data(),&s.answer->quit)){const bool quit=__atomic_load_n(&s.answer->quit,__ATOMIC_RELAXED);finish(s,quit?Answer::CANCELLED:Answer::FAILED,zd_error());return;}
        s.fed+=size_t(n);feed.push_back(0);piece.push_back({&s,0,1,1});
    }else{
        int left=ROWS;
        for(Seat* s:writers){
            const int most=std::min({reach(*s,int(writers.size()+readers.size())),left/int(writers.size())-1,limits.context-int(s->tokens.size()),s->answer->o.limit-s->answer->numbers.written-1});const size_t at=s->guess(most);
            const int g=at?std::min<int>(most,int(s->tokens.size()-at)):0;piece.push_back({s,int(feed.size()),1+g,1});feed.push_back(s->tokens.back());for(int i=0;i<g;i++)feed.push_back(s->tokens[at+size_t(i)]);left-=1+g;}
        for(Seat* s:readers){const int n=int(std::min<size_t>(size_t(left),s->tokens.size()-s->fed));if(!n)break;piece.push_back({s,int(feed.size()),n,n});feed.insert(feed.end(),s->tokens.begin()+int64_t(s->fed),s->tokens.begin()+int64_t(s->fed)+n);left-=n;}
        std::vector<zd_lane> lane(feed.size());state.resize(feed.size()*D);
        for(auto& p:piece){const bool ends=p.s->fed+size_t(p.given)==p.s->tokens.size();p.s->answer->numbers.passes++;for(int i=0;i<p.count;i++){const size_t j=size_t(p.first+i);lane[j]={p.s->session,feed[j],ends&&i>=p.given-1?&state[j*D]:nullptr};}}
        if(zd_run(lane.data(),int(lane.size()))){const std::string e=zd_error();for(auto& p:piece)finish(*p.s,Answer::FAILED,e.c_str());return;}
        for(auto& p:piece)p.s->fed+=size_t(p.given);
    }
    // Rows whose next token is wanted: greedy answers need the exact best token, the others the quick scores of the best ones.
    int64_t guessed=0,right=0,written=0;
    for(int greedy=0;greedy<2;greedy++){
        std::vector<int> row;std::vector<Share*> of;int k=1;
        for(auto& p:piece)if(p.s->answer&&p.s->fed==p.s->tokens.size()&&(p.s->answer->o.temperature<=0)==(greedy==1)){if(!greedy)k=std::max(k,p.s->answer->o.top_k);for(int i=p.given-1;i<p.count;i++){row.push_back(p.first+i);of.push_back(&p);}}
        if(row.empty())continue;
        std::vector<float> h(row.size()*D),score(row.size()*size_t(k));std::vector<uint32_t> id(score.size());for(size_t i=0;i<row.size();i++)std::memcpy(&h[i*D],&state[size_t(row[i])*D],D*4);
        if(zd_select(m,h.data(),int(row.size()),k,greedy,id.data(),score.data())){const std::string e=zd_error();for(auto& p:piece)if(p.s->answer)finish(*p.s,Answer::FAILED,e.c_str());return;}
        for(size_t i=0;i<row.size();){
            Share& p=*of[i];Seat& s=*p.s;const size_t first=i;const int length=int(s.fed);int used=0; // guesses that were right
            for(;;i++){
                const int64_t t=choose(&id[i*size_t(k)],&score[i*size_t(k)],s.answer->o,s.tokens.size());const int next=p.given+used;const bool same=next<p.count&&feed[size_t(p.first+next)]==t;
                add(s,t);written++;if(!same||!s.answer)break;
                used++;s.fed++;}
            const int tried=p.count-p.given;for(int j=0;j<std::min(used+1,tried);j++)s.trust=.85*s.trust+(j<used?.15:0);
            guessed+=tried;right+=used;if(tried>used&&zd_truncate(s.session,length+used)&&s.answer)finish(s,Answer::FAILED,zd_error());
            i=first+size_t(p.count-p.given+1);}
    }
    std::lock_guard<std::mutex> g(lock);sum.passes++;sum.written+=written;sum.guessed+=guessed;sum.right+=right;
}
void Scheduler::add(Seat& s,int64_t t){
    Answer& a=*s.answer;if(!a.numbers.written++)a.numbers.first=now()-a.start;
    if(m->text.special(t)){finish(s,Answer::STOP);return;}
    s.push(t);const size_t before=a.text.size();m->text.decode(t,a.text);size_t longest=0,cut=std::string::npos;for(auto& x:a.o.stop)longest=std::max(longest,x.size());
    for(auto& x:a.o.stop)cut=std::min(cut,a.text.find(x,before-std::min(before,longest-1)));
    if(cut!=std::string::npos){a.text.resize(cut);finish(s,Answer::STOP);return;}
    if(a.numbers.written>=a.o.limit||s.tokens.size()>=size_t(limits.context)){finish(s,Answer::LENGTH);return;}
    publish(a,false);}
void Scheduler::publish(Answer& a,bool all){
    size_t end=a.text.size();
    if(!all){end=whole(a.text);size_t hold=0;for(auto& x:a.o.stop)for(size_t n=std::min(x.size()-1,end);n>hold;n--)if(!a.text.compare(end-n,n,x,0,n)){hold=n;break;} // this may become a stop text
        end-=hold;}
    if(end<=a.sent&&!all)return;
    {std::lock_guard<std::mutex> g(a.lock);if(end>a.sent){a.ready.append(a.text,a.sent,end-a.sent);a.sent=end;}}
    a.more.notify_all();}
void Scheduler::finish(Seat& s,Answer::State state,const char* error){
    std::shared_ptr<Answer> a=std::move(s.answer);s.answer=nullptr;s.tokens.resize(std::min(s.fed,s.tokens.size()));s.used=++clock;a->numbers.total=now()-a->start;publish(*a,true);
    if(state==Answer::FAILED){zd_session_close(s.session);s.session=zd_session_open(m,limits.context);s.tokens.clear();s.fed=0;}
    {std::lock_guard<std::mutex> g(lock);sum.answers++;sum.reused+=a->numbers.reused;}
    {std::lock_guard<std::mutex> g(a->lock);a->error=error;a->state=state;}
    a->more.notify_all();}
}
