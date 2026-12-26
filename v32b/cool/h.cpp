#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <unistd.h>
#include <vector>
using Ref = const void*;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) {
    double t = now();
    void* const io = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_LAZY);
    void* const cf = dlopen("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation", RTLD_LAZY);
    printf("open %.2f ms %p %p\n", 1e3 * (now() - t), io, cf);
#define F(lib, ret, name, ...) const auto name = reinterpret_cast<ret (*)(__VA_ARGS__)>(dlsym(lib, #name)); if (!name) { puts("no " #name); return 1; }
    F(io, Ref, IOHIDEventSystemClientCreate, Ref)
    F(io, int, IOHIDEventSystemClientSetMatching, Ref, Ref)
    F(io, Ref, IOHIDEventSystemClientCopyServices, Ref)
    F(io, Ref, IOHIDServiceClientCopyProperty, Ref, Ref)
    F(io, Ref, IOHIDServiceClientCopyEvent, Ref, int64_t, int32_t, int64_t)
    F(io, double, IOHIDEventGetFloatValue, Ref, int32_t)
    F(cf, Ref, CFStringCreateWithCString, Ref, const char*, uint32_t)
    F(cf, bool, CFStringGetCString, Ref, char*, long, uint32_t)
    F(cf, Ref, CFNumberCreate, Ref, long, const void*)
    F(cf, Ref, CFDictionaryCreate, Ref, const void**, const void**, long, const void*, const void*)
    F(cf, long, CFArrayGetCount, Ref)
    F(cf, Ref, CFArrayGetValueAtIndex, Ref, long)
    F(cf, void, CFRelease, Ref)
    const void* kk = dlsym(cf, "kCFTypeDictionaryKeyCallBacks"), *kv = dlsym(cf, "kCFTypeDictionaryValueCallBacks");
    t = now();
    const uint32_t UTF8 = 0x08000100;
    const auto text = [&](const char* s) { return CFStringCreateWithCString(nullptr, s, UTF8); };
    const int page = 0xff00, usage = 5;
    const void* keys[] = {text("PrimaryUsagePage"), text("PrimaryUsage")};
    const void* values[] = {CFNumberCreate(nullptr, 3, &page), CFNumberCreate(nullptr, 3, &usage)};
    const Ref client = IOHIDEventSystemClientCreate(nullptr);
    IOHIDEventSystemClientSetMatching(client, CFDictionaryCreate(nullptr, keys, values, 2, kk, kv));
    printf("client %.2f ms\n", 1e3 * (now() - t));
    t = now();
    const Ref all = IOHIDEventSystemClientCopyServices(client);
    printf("services %.2f ms\n", 1e3 * (now() - t));
    t = now();
    const Ref product = text("Product");
    std::vector<Ref> die;
    std::vector<std::string> names;
    for (long i = 0; i < CFArrayGetCount(all); i++) {
        const Ref s = CFArrayGetValueAtIndex(all, i);
        char name[99] = "";
        const Ref n = IOHIDServiceClientCopyProperty(s, product);
        if (n) CFStringGetCString(n, name, sizeof name, UTF8), CFRelease(n);
        if (strstr(name, "tdie")) die.push_back(s), names.push_back(name);
    }
    printf("names %.2f ms, %zu sensors\n", 1e3 * (now() - t), die.size());
    for (int k = 0; k < (argc > 1 ? 12 : 4); k++) {
        t = now();
        double most = 0, sum = 0; int which = 0;
        for (size_t i = 0; i < die.size(); i++) {
            const Ref e = IOHIDServiceClientCopyEvent(die[i], 15, 0, 0);
            if (!e) continue;
            const double x = IOHIDEventGetFloatValue(e, 15 << 16);
            CFRelease(e);
            if (k == 0 && argc > 1) printf("%s %.1f  ", names[i].c_str(), x);
            if (x > most) most = x, which = int(i);
            sum += x;
        }
        const double cost = now() - t;
        printf("%.1f (%s) mean %.1f, %.2f ms\n", most, names[which].c_str(), sum / double(die.size()), 1e3 * cost);
        usleep(200000);
    }
}
