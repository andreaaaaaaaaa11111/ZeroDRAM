// Text to tokens and back: byte-level BPE as used by SmolLM2, read from the weight file.
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>
namespace zd {
// Section of the weight file. Token numbers: special tokens, single bytes, then the merges in the order of their rank.
// After this header: the bytes of the single byte tokens, the parts of all merges (two numbers each, 16 bits if the vocabulary
// allows it, 4-byte aligned), then the special tokens and the default system message, each as a length (16 bits) and its bytes.
struct TextFile{int32_t specials,singles,merges,start,end,bytes;}; // start, end: special tokens around a message. bytes: of the section
class Text{
public:
    void open(const uint8_t* section,int64_t bytes,int64_t vocab); // throws if the section is damaged
    bool ready()const{return file!=nullptr;}
    // special: strings of special tokens in the text become these tokens. Leave it off for text that is not trusted.
    void encode(std::string_view text,bool special,std::vector<int64_t>& out)const;
    void decode(int64_t token,std::string& out)const; // special tokens are left out
    void message(std::string_view role,std::string_view text,std::vector<int64_t>& out)const;
    void answer(std::vector<int64_t>& out)const;      // the start of the next message of the model
    bool special(int64_t token)const{return token<file->specials;}
    int64_t end()const{return file->end;}
    const std::string& system()const{return prompt;}
private:
    uint32_t part(int64_t token,int side)const{const int64_t i=2*(token-first)+side;return wide?reinterpret_cast<const uint32_t*>(pairs)[i]:reinterpret_cast<const uint16_t*>(pairs)[i];}
    uint32_t join(uint32_t a,uint32_t b)const; // token of a pair, 0 if there is none
    void word(std::string_view,std::vector<int64_t>& out)const;
    const TextFile* file=nullptr;const uint8_t *singles=nullptr,*pairs=nullptr;int64_t first=0;bool wide=false; // first: number of the first merge
    std::vector<uint32_t> table;uint32_t byte[256]={};std::vector<std::string> names;std::string prompt;
};
size_t whole(std::string_view); // bytes before an unfinished UTF-8 character at the end
}
