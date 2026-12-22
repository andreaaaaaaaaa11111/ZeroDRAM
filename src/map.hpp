#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>
namespace zd {
struct Map{ // anonymous pages, touched on demand, or a file
    uint8_t* p=nullptr;size_t n=0;
    Map()=default;
    explicit Map(size_t bytes){
        if(!bytes)return;
        const size_t q=size_t(sysconf(_SC_PAGESIZE));n=(bytes+q-1)/q*q;
        void* m=mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
        if(m==MAP_FAILED)throw std::bad_alloc();
        p=static_cast<uint8_t*>(m);}
    Map(Map&& o)noexcept:p(o.p),n(o.n){o.p=nullptr;o.n=0;}
    Map& operator=(Map&& o)noexcept{std::swap(p,o.p);std::swap(n,o.n);return *this;}
    ~Map(){if(p)munmap(p,n);}
    void clear(){if(p&&mmap(p,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON|MAP_FIXED,-1,0)==MAP_FAILED)throw std::bad_alloc();} // zeros again, without memory
};
}
