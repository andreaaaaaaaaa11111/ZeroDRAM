// Prints the temperature of the hottest sensor in an Apple chip, the mean of them, that of the battery, and what the system says
// about heat (0 normal, 3 critical). With an argument: every sensor. The functions are not in the headers of macOS.
//
//     clang -O2 -fobjc-arc -framework Foundation -framework IOKit heat.m -o heat
#import <Foundation/Foundation.h>

typedef struct __IOHIDEventSystemClient* Client;
typedef struct __IOHIDServiceClient* Service;
typedef struct __IOHIDEvent* Event;
Client IOHIDEventSystemClientCreate(CFAllocatorRef);
int IOHIDEventSystemClientSetMatching(Client, CFDictionaryRef);
CFArrayRef IOHIDEventSystemClientCopyServices(Client);
CFTypeRef IOHIDServiceClientCopyProperty(Service, CFStringRef);
Event IOHIDServiceClientCopyEvent(Service, int64_t type, int32_t options, int64_t time);
double IOHIDEventGetFloatValue(Event, int32_t field);

int main(int argc, char** argv) {
    enum { TEMPERATURE = 15 };
    @autoreleasepool {
        const Client client = IOHIDEventSystemClientCreate(kCFAllocatorDefault);
        IOHIDEventSystemClientSetMatching(client, (__bridge CFDictionaryRef) @{@"PrimaryUsagePage" : @0xff00, @"PrimaryUsage" : @5});
        NSArray* services = (__bridge_transfer NSArray*)IOHIDEventSystemClientCopyServices(client);
        double most = 0, sum = 0, battery = 0;
        int n = 0;
        for (id x in services) {
            const Service s = (__bridge Service)x;
            NSString* name = (__bridge_transfer NSString*)IOHIDServiceClientCopyProperty(s, CFSTR("Product"));
            const Event e = IOHIDServiceClientCopyEvent(s, TEMPERATURE, 0, 0);
            if (!e) continue;
            const double t = IOHIDEventGetFloatValue(e, TEMPERATURE << 16);
            CFRelease((CFTypeRef)e);
            if (argc > 1) printf("%s %.1f\n", name.UTF8String, t);
            if (t < 5 || t > 130) continue; // a sensor that is not there
            if ([name containsString:@"tdie"]) {
                most = MAX(most, t);
                sum += t;
                n++;
            } else if ([name containsString:@"battery"])
                battery = MAX(battery, t);
        }
        printf("%.1f %.1f %.1f %ld\n", most, n ? sum / n : 0, battery, (long)NSProcessInfo.processInfo.thermalState);
    }
    return argv ? 0 : 1;
}
