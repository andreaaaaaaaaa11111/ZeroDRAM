#include "text.hpp"
#include <algorithm>
#include <cstring>
#include <queue>
#include <stdexcept>
namespace zd {
namespace {
#include "unicode.inc"
enum Kind{OTHER,LETTER_,NUMBER_,SPACE_};
template<size_t N> bool in(const uint32_t (&t)[N],uint32_t c){return (std::upper_bound(t,t+N,c)-t)&1;}
Kind kind(uint32_t c){
    if(c<128)return (c|32)-'a'<26u?LETTER_:c-'0'<10u?NUMBER_:c==32||c-9<5u?SPACE_:OTHER;
    return in(LETTER,c)?LETTER_:in(NUMBER,c)?NUMBER_:in(SPACE,c)?SPACE_:OTHER;}
struct Char{Kind kind;uint32_t at;}; // kind and first byte
// Characters of valid UTF-8. Bytes that belong to none count as one character of kind OTHER.
std::vector<Char> characters(std::string_view s){
    std::vector<Char> o;o.reserve(s.size()+1);
    for(size_t i=0;i<s.size();){
        const auto at=[&](size_t j){return j<s.size()?uint8_t(s[j]):0u;};const uint32_t b=at(i);uint32_t c=b,n=1;const auto tail=[&](size_t k){for(size_t j=1;j<k;j++)if((at(i+j)&0xC0)!=0x80)return false;return true;};
        if(b>=0xC2&&b<0xE0&&tail(2)){c=(b&31)<<6|(at(i+1)&63);n=2;}
        else if((b&0xF0)==0xE0&&tail(3)){c=(b&15)<<12|(at(i+1)&63)<<6|(at(i+2)&63);n=c<0x800||c-0xD800<0x800u?1:3;}
        else if(b>=0xF0&&b<0xF5&&tail(4)){c=(b&7)<<18|(at(i+1)&63)<<12|(at(i+2)&63)<<6|(at(i+3)&63);n=c<0x10000||c>0x10FFFF?1:4;}
        o.push_back({n==1&&b>=128?OTHER:kind(c),uint32_t(i)});i+=n;}
    o.push_back({SPACE_,uint32_t(s.size())});return o;
}
}
size_t whole(std::string_view s){
    for(size_t n=1;n<=3&&n<=s.size();n++){const uint8_t b=uint8_t(s[s.size()-n]);if((b&0xC0)==0x80)continue;return b>=0xF0?s.size()-(n<4?n:0):b>=0xE0?s.size()-(n<3?n:0):b>=0xC0?s.size()-(n<2?n:0):s.size();}
    return s.size();}
void Text::open(const uint8_t* p,int64_t bytes,int64_t vocab){
    const auto need=[](bool v){if(!v)throw std::runtime_error("damaged tokenizer in the weight file");};
    need(bytes>=int64_t(sizeof(TextFile)));const TextFile* f=reinterpret_cast<const TextFile*>(p);wide=vocab>65536;const int64_t one=wide?8:4;
    need(f->bytes==bytes&&f->specials>0&&f->singles>0&&f->singles<=256&&f->merges>=0&&int64_t(f->specials)+f->singles+f->merges==vocab&&f->start>=0&&f->start<f->specials&&f->end>=0&&f->end<f->specials);
    int64_t at=sizeof(TextFile);singles=p+at;at+=(f->singles+3)/4*4;pairs=p+at;at+=f->merges*one;need(at<=bytes);first=int64_t(f->specials)+f->singles;file=f;std::fill_n(byte,256,0u);
    for(int i=0;i<f->singles;i++)byte[singles[i]]=uint32_t(f->specials+i);
    const auto text=[&]{need(at+2<=bytes);uint16_t n;std::memcpy(&n,p+at,2);at+=2;need(at+n<=bytes);at+=n;return std::string(reinterpret_cast<const char*>(p)+at-n,n);};
    names.clear();for(int i=0;i<f->specials;i++){names.push_back(text());need(!names.back().empty());}
    prompt=text();need(at==bytes);
    size_t size=1024;while(size<size_t(f->merges)*2)size*=2;table.assign(size,0);
    for(int64_t t=first;t<vocab;t++){
        const uint32_t a=part(t,0),b=part(t,1);need(a>=uint32_t(f->specials)&&b>=uint32_t(f->specials)&&a<t&&b<t);
        size_t h=(uint64_t(a)<<32|b)*0x9E3779B97F4A7C15ull>>40&(size-1);while(table[h])h=(h+1)&(size-1);table[h]=uint32_t(t);}
}
uint32_t Text::join(uint32_t a,uint32_t b)const{
    const size_t m=table.size()-1;for(size_t h=(uint64_t(a)<<32|b)*0x9E3779B97F4A7C15ull>>40&m;table[h];h=(h+1)&m)if(part(table[h],0)==a&&part(table[h],1)==b)return table[h];
    return 0;}
// Merges the pair of lowest rank first, the leftmost one of equals, until no pair of neighbours has a token.
void Text::word(std::string_view s,std::vector<int64_t>& out)const{
    struct Part{uint32_t token;int prev,next;};struct Pair{uint32_t token;int at;uint32_t a,b;bool operator<(const Pair& o)const{return token!=o.token?token>o.token:at>o.at;}};
    std::vector<Part> v;v.reserve(s.size());for(char c:s)if(const uint32_t t=byte[uint8_t(c)])v.push_back({t,int(v.size())-1,int(v.size())+1}); // bytes without a token are skipped
    if(v.empty())return;
    v.back().next=-1;std::vector<Pair> store;store.reserve(v.size());std::priority_queue<Pair> q({},std::move(store));
    const auto look=[&](int i){const int j=i<0?-1:v[size_t(i)].next;if(j<0)return;const uint32_t a=v[size_t(i)].token,b=v[size_t(j)].token,t=join(a,b);if(t)q.push({t,i,a,b});};
    for(int i=0;i+1<int(v.size());i++)look(i);
    while(!q.empty()){
        const Pair p=q.top();q.pop();Part& a=v[size_t(p.at)];if(a.token!=p.a||a.next<0||v[size_t(a.next)].token!=p.b)continue; // one part is gone
        Part& b=v[size_t(a.next)];a.token=p.token;b.token=0;a.next=b.next;if(b.next>=0)v[size_t(b.next)].prev=p.at;
        look(a.prev);look(p.at);}
    for(int i=0;i>=0;i=v[size_t(i)].next)out.push_back(v[size_t(i)].token);
}
// Numbers stand alone. The rest is cut by the pattern of GPT-2: 's|'t|'re|'ve|'m|'ll|'d| ?letters| ?others|spaces.
void Text::encode(std::string_view text,bool special,std::vector<int64_t>& out)const{
    if(special){
        for(size_t from=0;from<=text.size();){
            size_t best=text.size();int which=-1;
            for(size_t i=0;i<names.size();i++){const size_t a=text.find(names[i],from);if(a<best||(a==best&&which>=0&&names[i].size()>names[size_t(which)].size())){best=a;which=int(i);}}
            encode(text.substr(from,best-from),false,out);if(which<0)return;
            out.push_back(which);from=best+names[size_t(which)].size();}
        return;}
    const std::vector<Char> c=characters(text);const size_t n=c.size()-1;const auto cut=[&](size_t a,size_t b){word(text.substr(c[a].at,c[b].at-c[a].at),out);};
    for(size_t i=0,e;i<n;i=e){
        const Kind k=c[i].kind;e=i+1;if(k==NUMBER_){cut(i,e);continue;}
        if(text[c[i].at]=='\''){
            static constexpr std::string_view tail[]={"s","t","re","ve","m","ll","d"};size_t m=0;for(auto t:tail)if(text.substr(c[i].at+1,t.size())==t){m=t.size();break;}
            if(m){e=i+1+m;cut(i,e);continue;}}
        const bool space=text[c[i].at]==' '&&i+1<n&&(c[i+1].kind==LETTER_||c[i+1].kind==OTHER);const Kind r=space?c[i+1].kind:k;
        while(e<n&&c[e].kind==r)e++;
        if(!space&&k==SPACE_&&e<n&&c[e].kind!=NUMBER_&&e-i>1)e--; // the last space belongs to the next word. A number starts a new text
        cut(i,e);}
}
void Text::decode(int64_t t,std::string& out)const{
    if(t<file->specials||t>=first+file->merges)return;
    uint32_t stack[512];int n=0;stack[n++]=uint32_t(t); // the parts of a merge have lower numbers
    while(n){const uint32_t a=stack[--n];if(a<first){out.push_back(char(singles[a-uint32_t(file->specials)]));continue;}if(n>510)return;stack[n++]=part(a,1);stack[n++]=part(a,0);}
}
void Text::message(std::string_view role,std::string_view text,std::vector<int64_t>& out)const{
    out.push_back(file->start);encode(std::string(role)+"\n"+std::string(text),false,out);out.push_back(file->end);encode("\n",false,out);}
void Text::answer(std::vector<int64_t>& out)const{out.push_back(file->start);encode("assistant\n",false,out);}
}
