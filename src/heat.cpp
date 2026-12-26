#include "heat.hpp"
#if defined(__APPLE__) && defined(__aarch64__)
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <vector>

namespace zd {
namespace {
using Ref = const void*;

// The functions for these sensors are in no header of macOS. So they are looked for, and if they are missing some day nothing
// else is.
struct Chip {
    static constexpr int TEMPERATURE = 15;
    Ref (*event)(Ref, int64_t, int32_t, int64_t) = nullptr;
    double (*value)(Ref, int32_t) = nullptr;
    void (*release)(Ref) = nullptr;
    std::vector<Ref> places; // empty: nothing is known

    Chip() {
        void* const kit = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_LAZY);
        void* const core = dlopen("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation", RTLD_LAZY);
        if (!kit || !core) return;
        bool all = true;
        const auto find = [&](void* library, const char* name, auto& f) {
            f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(dlsym(library, name));
            all = all && f;
        };
        Ref (*client)(Ref) = nullptr, (*services)(Ref) = nullptr, (*property)(Ref, Ref) = nullptr;
        int (*match)(Ref, Ref) = nullptr;
        Ref (*text)(Ref, const char*, uint32_t) = nullptr, (*number)(Ref, long, Ref) = nullptr, (*element)(Ref, long) = nullptr;
        Ref (*dictionary)(Ref, const Ref*, const Ref*, long, Ref, Ref) = nullptr;
        bool (*letters)(Ref, char*, long, uint32_t) = nullptr;
        long (*count)(Ref) = nullptr;
        Ref keys = nullptr, values = nullptr;
        find(kit, "IOHIDEventSystemClientCreate", client);
        find(kit, "IOHIDEventSystemClientSetMatching", match);
        find(kit, "IOHIDEventSystemClientCopyServices", services);
        find(kit, "IOHIDServiceClientCopyProperty", property);
        find(kit, "IOHIDServiceClientCopyEvent", event);
        find(kit, "IOHIDEventGetFloatValue", value);
        find(core, "CFStringCreateWithCString", text);
        find(core, "CFStringGetCString", letters);
        find(core, "CFNumberCreate", number);
        find(core, "CFDictionaryCreate", dictionary);
        find(core, "CFArrayGetCount", count);
        find(core, "CFArrayGetValueAtIndex", element);
        find(core, "CFRelease", release);
        find(core, "kCFTypeDictionaryKeyCallBacks", keys);
        find(core, "kCFTypeDictionaryValueCallBacks", values);
        if (!all) return;
        constexpr uint32_t UTF8 = 0x08000100;
        constexpr long INT = 9; // kCFNumberIntType
        const int page = 0xff00, usage = 5;
        const Ref name[] = {text(nullptr, "PrimaryUsagePage", UTF8), text(nullptr, "PrimaryUsage", UTF8)}, product = text(nullptr, "Product", UTF8),
                  wanted[] = {number(nullptr, INT, &page), number(nullptr, INT, &usage)},
                  sensors = dictionary(nullptr, name, wanted, 2, keys, values), system = client(nullptr);
        if (!system) return;
        match(system, sensors);
        const Ref found = services(system); // it stays, and the places in it
        for (long i = 0; found && i < count(found); i++) {
            const Ref s = element(found, i), n = property(s, product);
            char is[64] = "";
            if (!n) continue;
            letters(n, is, sizeof is, UTF8);
            release(n);
            if (std::strstr(is, "tdie")) places.push_back(s);
        }
        for (const Ref x : {name[0], name[1], product, wanted[0], wanted[1], sensors}) release(x);
    }
};
} // namespace

float hottest() {
    static const Chip& chip = *new Chip; // threads may still ask when the program ends
    double most = 0;
    for (const Ref s : chip.places)
        if (const Ref e = chip.event(s, Chip::TEMPERATURE, 0, 0)) {
            if (const double t = chip.value(e, Chip::TEMPERATURE << 16); t > 5 && t < 130) most = std::max(most, t);
            chip.release(e);
        }
    return float(most);
}
} // namespace zd
#else
float zd::hottest() { return 0; }
#endif
