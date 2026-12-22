#pragma once
#include "scheduler.hpp"
namespace zd {
struct Site{std::string host="127.0.0.1",key,name;int port=8080,connections=64;Options defaults;};
void serve(zd_model*,Scheduler&,const Site&,const std::atomic<bool>& stop); // returns after stop. Throws if the address is not free
std::string report(zd_model*,Scheduler&); // JSON: memory and work so far
int64_t footprint();                      // memory of this process in bytes, without the pages of files. -1: unknown
}
