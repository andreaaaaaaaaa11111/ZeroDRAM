// ZeroDRAM.app: a window around the chat page. The program zerodram does the work; this one starts it, shows its page and
// ends it. Made by app.sh.
//
//   ZeroDRAM                      the app
//   ZeroDRAM --icon FOLDER        draws the icon in all sizes
//   ZeroDRAM --picture FILE.png [SCRIPT [WIDTH HEIGHT]]   for tests: starts everything, runs a script in the page (or takes its
//                                 text), writes the result, saves a picture and ends
#import <Cocoa/Cocoa.h>
#import <IOKit/ps/IOPSKeys.h>
#import <IOKit/ps/IOPowerSources.h>
#import <WebKit/WebKit.h>

#include <arpa/inet.h>
#include <initializer_list>
#include <sys/socket.h>
#include <unistd.h>

namespace {
constexpr int FIRST = 47381, PORTS = 40; // the chats belong to the address of the page, so it is the same every time

NSString* words(NSString* english, NSString* italian) {
    static const bool it = [NSLocale.preferredLanguages.firstObject hasPrefix:@"it"];
    return it ? italian : english;
}

bool portable() { // has this computer a battery?
    const CFTypeRef all = IOPSCopyPowerSourcesInfo();
    if (!all) return false;
    bool yes = false;
    for (id one in (NSArray*)CFBridgingRelease(IOPSCopyPowerSourcesList(all))) {
        NSDictionary* const what = (__bridge NSDictionary*)IOPSGetPowerSourceDescription(all, (__bridge CFTypeRef)one);
        yes |= [what[@kIOPSTypeKey] isEqual:@kIOPSInternalBatteryType];
    }
    CFRelease(all);
    return yes;
}

bool vacant(int port) {
    const int s = socket(AF_INET, SOCK_STREAM, 0), on = 1;
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(uint16_t(port));
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
    const bool ok = !bind(s, reinterpret_cast<const sockaddr*>(&a), sizeof a);
    close(s);
    return ok;
}

NSColor* colour(unsigned rgb, double alpha = 1) {
    return [NSColor colorWithSRGBRed:(rgb >> 16) / 255. green:(rgb >> 8 & 255) / 255. blue:(rgb & 255) / 255. alpha:alpha];
}

bool save(NSBitmapImageRep* picture, NSString* path) {
    return [[picture representationUsingType:NSBitmapImageFileTypePNG properties:@{}] writeToFile:path atomically:YES];
}

int icon(NSString* folder) {
    for (const int points : {16, 32, 128, 256, 512})
        for (const int scale : {1, 2}) {
            const int n = points * scale;
            NSBitmapImageRep* const b = [[NSBitmapImageRep alloc] initWithBitmapDataPlanes:nullptr
                                                                                 pixelsWide:n
                                                                                 pixelsHigh:n
                                                                              bitsPerSample:8
                                                                            samplesPerPixel:4
                                                                                   hasAlpha:YES
                                                                                   isPlanar:NO
                                                                             colorSpaceName:NSCalibratedRGBColorSpace
                                                                                bytesPerRow:0
                                                                               bitsPerPixel:0];
            [NSGraphicsContext saveGraphicsState];
            NSGraphicsContext.currentContext = [NSGraphicsContext graphicsContextWithBitmapImageRep:b];
            NSAffineTransform* const t = [NSAffineTransform transform];
            [t scaleBy:n / 1024.];
            [t concat];
            NSBezierPath* const plate = [NSBezierPath bezierPathWithRoundedRect:NSMakeRect(100, 100, 824, 824) xRadius:186 yRadius:186];
            [NSGraphicsContext saveGraphicsState];
            NSShadow* const shadow = [NSShadow new];
            shadow.shadowColor = colour(0, .3);
            shadow.shadowBlurRadius = 24 * n / 1024.;
            shadow.shadowOffset = NSMakeSize(0, -10 * n / 1024.);
            [shadow set];
            [colour(0x22604a) setFill];
            [plate fill];
            [NSGraphicsContext restoreGraphicsState];
            [[[NSGradient alloc] initWithStartingColor:colour(0x2f7a60) endingColor:colour(0x174a39)] drawInBezierPath:plate angle:-90];
            for (int i = 0; i < 9; i++) { // the cells of a memory, few of them in use
                const bool lit = i == 0 || i == 2 || i == 4 || i == 6;
                [lit ? colour(0xf2c65f) : colour(0xffffff, .17) setFill];
                [[NSBezierPath bezierPathWithRoundedRect:NSMakeRect(252 + i % 3 * 184, 620 - i / 3 * 184, 152, 152) xRadius:34 yRadius:34] fill];
            }
            [NSGraphicsContext restoreGraphicsState];
            if (!save(b, [folder stringByAppendingFormat:@"/icon_%dx%d%s.png", points, points, scale == 2 ? "@2x" : ""])) return 1;
        }
    return 0;
}
} // namespace

@interface App : NSObject <NSApplicationDelegate, NSWindowDelegate, WKNavigationDelegate, WKUIDelegate, WKDownloadDelegate, WKScriptMessageHandler>
@property NSString *picture, *script; // --picture
@property NSSize size;
@end

@implementation App {
    NSWindow* window;
    WKWebView* view;
    NSTask* task;
    NSPipe* life; // the program ends when nobody holds the other end any more, also if this app crashes
    NSString *key, *address, *log;
    id<NSObject> work; // answers and downloads: the computer does not fall asleep
    int port;
    bool leaving;
}

// ---------------------------------------------------------------------------------------------------- the program
- (void)start {
    port = int([NSUserDefaults.standardUserDefaults integerForKey:@"port"]);
    if (port < FIRST || port >= FIRST + PORTS || !vacant(port))
        for (port = FIRST; port < FIRST + PORTS - 1 && !vacant(port);) port++;
    if (!self.picture) [NSUserDefaults.standardUserDefaults setInteger:port forKey:@"port"];
    address = [NSString stringWithFormat:@"http://127.0.0.1:%d", port];
    unsigned char raw[24];
    arc4random_buf(raw, sizeof raw);
    NSMutableString* const k = [NSMutableString string];
    for (const unsigned char c : raw) [k appendFormat:@"%02x", c];
    key = k;

    NSURL* const logs = [[NSFileManager.defaultManager URLForDirectory:NSLibraryDirectory inDomain:NSUserDomainMask appropriateForURL:nil create:NO
                                                                 error:nil] URLByAppendingPathComponent:@"Logs"];
    [NSFileManager.defaultManager createDirectoryAtURL:logs withIntermediateDirectories:YES attributes:nil error:nil];
    log = [logs URLByAppendingPathComponent:@"ZeroDRAM.log"].path;
    [NSFileManager.defaultManager createFileAtPath:log contents:nil attributes:nil];

    task = [NSTask new];
    task.executableURL = [NSBundle.mainBundle.bundleURL URLByAppendingPathComponent:@"Contents/Helpers/zerodram"];
    task.arguments = @[@"serve", @"--tied", @"--port", @(port).stringValue, @"--power", portable() ? @"auto" : @"full"];
    NSMutableDictionary* const all = [NSProcessInfo.processInfo.environment mutableCopy];
    all[@"ZERODRAM_KEY"] = key;
    task.environment = all;
    task.currentDirectoryURL = [NSURL fileURLWithPath:@"/"];
    life = [NSPipe pipe];
    task.standardInput = life;
    NSFileHandle* const to = [NSFileHandle fileHandleForWritingAtPath:log];
    task.standardError = to;
    task.standardOutput = to;
    __weak App* const me = self;
    task.terminationHandler = ^(NSTask*) {
        dispatch_async(dispatch_get_main_queue(), ^{ [me ended]; });
    };
    NSError* e = nil;
    if (![task launchAndReturnError:&e]) return [self stop:e.localizedDescription];
    [self ask:0];
}

- (void)ask:(int)times { // until the program answers
    if (leaving || !task.running) return;
    NSMutableURLRequest* const r = [NSMutableURLRequest requestWithURL:[NSURL URLWithString:[address stringByAppendingString:@"/engine"]]];
    [r setValue:[@"Bearer " stringByAppendingString:key] forHTTPHeaderField:@"Authorization"];
    r.timeoutInterval = 5;
    [[NSURLSession.sharedSession dataTaskWithRequest:r
                                   completionHandler:^(NSData*, NSURLResponse* a, NSError*) {
                                       const bool ok = [a isKindOfClass:NSHTTPURLResponse.class] && ((NSHTTPURLResponse*)a).statusCode == 200;
                                       dispatch_after(dispatch_time(DISPATCH_TIME_NOW, ok ? 0 : NSEC_PER_MSEC * 60), dispatch_get_main_queue(), ^{
                                           if (ok) [self show];
                                           else if (times < 400) [self ask:times + 1];
                                           else [self stop:words(@"The engine does not answer.", @"Il motore non risponde.")];
                                       });
                                   }] resume];
}

- (void)ended {
    if (leaving) return;
    NSString* const all = [NSString stringWithContentsOfFile:log encoding:NSUTF8StringEncoding error:nil] ?: @"";
    [self stop:all.length > 700 ? [all substringFromIndex:all.length - 700] : all];
}

- (void)stop:(NSString*)why {
    if (self.picture) {
        fprintf(stderr, "%s\n", why.UTF8String);
        [self finish];
        exit(1);
    }
    NSAlert* const a = [NSAlert new];
    a.messageText = words(@"The engine has stopped", @"Il motore si è fermato");
    a.informativeText = why;
    [a addButtonWithTitle:words(@"Start again", @"Riavvia")];
    [a addButtonWithTitle:words(@"Quit", @"Esci")];
    if ([a runModal] != NSAlertFirstButtonReturn) return [NSApp terminate:nil];
    [self finish];
    leaving = false;
    [self start];
}

- (void)finish {
    leaving = true;
    [life.fileHandleForWriting closeFile];
    for (int i = 0; i < 300 && task.running; i++) usleep(10000);
    if (task.running) kill(task.processIdentifier, SIGKILL);
}

// ----------------------------------------------------------------------------------------------------- the window
- (void)show {
    [view.configuration.userContentController removeAllUserScripts];
    NSString* s = [NSString stringWithFormat:@"if (location.origin === '%@') sessionStorage.setItem('key', '%@');", address, key];
    if (self.picture) s = [s stringByAppendingString:@"Object.defineProperty(document, 'hidden', {get: () => false});"]; // no window
    [view.configuration.userContentController addUserScript:[[WKUserScript alloc] initWithSource:s
                                                                                   injectionTime:WKUserScriptInjectionTimeAtDocumentStart
                                                                                forMainFrameOnly:YES]];
    [view loadRequest:[NSURLRequest requestWithURL:[NSURL URLWithString:[address stringByAppendingString:@"/"]]]];
}

- (void)applicationDidFinishLaunching:(NSNotification*)__unused n {
    WKWebViewConfiguration* const c = [WKWebViewConfiguration new];
    [c.userContentController addScriptMessageHandler:self name:@"app"];
    c.preferences.tabFocusesLinks = YES;
    if (self.picture) c.websiteDataStore = WKWebsiteDataStore.nonPersistentDataStore;
    const NSRect size = NSMakeRect(0, 0, self.size.width, self.size.height);
    view = [[WKWebView alloc] initWithFrame:size configuration:c];
    view.navigationDelegate = self;
    view.UIDelegate = self;
    [view setValue:@NO forKey:@"drawsBackground"]; // no white flash
    const NSWindowStyleMask style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable |
                                    NSWindowStyleMaskResizable | NSWindowStyleMaskFullSizeContentView;
    window = [[NSWindow alloc] initWithContentRect:size styleMask:style backing:NSBackingStoreBuffered defer:NO];
    window.releasedWhenClosed = NO;
    window.title = @"ZeroDRAM";
    window.titleVisibility = NSWindowTitleHidden;
    window.titlebarAppearsTransparent = YES;
    window.minSize = NSMakeSize(420, 480);
    window.delegate = self;
    window.contentView = view;
    window.backgroundColor = [NSColor colorWithName:nil
                                    dynamicProvider:^(NSAppearance* a) {
                                        return [[a bestMatchFromAppearancesWithNames:@[NSAppearanceNameAqua, NSAppearanceNameDarkAqua]] isEqual:NSAppearanceNameDarkAqua]
                                                   ? colour(0x262523)
                                                   : colour(0xfaf8f3);
                                    }];
    [window center];
    if (!self.picture) {
        window.frameAutosaveName = @"main";
        [window makeKeyAndOrderFront:nil];
        [NSApp activateIgnoringOtherApps:YES];
    }
    [self start];
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)__unused a { return YES; }
- (BOOL)applicationSupportsSecureRestorableState:(NSApplication*)__unused a { return YES; }
- (void)applicationWillTerminate:(NSNotification*)__unused n { [self finish]; }
- (void)run:(NSString*)script { [view evaluateJavaScript:script completionHandler:nil]; }
- (void)windowWillEnterFullScreen:(NSNotification*)__unused n { [self run:@"document.documentElement.classList.add('full')"]; }
- (void)windowDidExitFullScreen:(NSNotification*)__unused n { [self run:@"document.documentElement.classList.remove('full')"]; }

- (void)userContentController:(WKUserContentController*)__unused c didReceiveScriptMessage:(WKScriptMessage*)m { // what the page asks for
    if (![m.body isKindOfClass:NSString.class] || !m.frameInfo.isMainFrame) return;
    NSString* const what = m.body;
    if ([what isEqual:@"folder"]) return [self folder:nil];
    if ([what isEqual:@"drag"] && NSApp.currentEvent) return [window performWindowDragWithEvent:NSApp.currentEvent];
    if ([what isEqual:@"zoom"]) {
        NSString* const wish = [NSUserDefaults.standardUserDefaults stringForKey:@"AppleActionOnDoubleClick"];
        if ([wish isEqual:@"Minimize"]) [window performMiniaturize:nil];
        else if (![wish isEqual:@"None"]) [window performZoom:nil];
    }
    if ([what isEqual:@"busy"] && !work)
        work = [NSProcessInfo.processInfo beginActivityWithOptions:NSActivityUserInitiated reason:@"answers and downloads"];
    if ([what isEqual:@"idle"] && work) {
        [NSProcessInfo.processInfo endActivity:work];
        work = nil;
    }
    if ([what hasPrefix:@"load"] && what.length < 12) NSApp.dockTile.badgeLabel = what.length > 4 ? [what substringFromIndex:4] : nil;
    if ([what isEqual:@"ready"]) [NSApp requestUserAttention:NSInformationalRequest]; // nothing happens if the app is in front
    if ([what isEqual:@"dark"]) window.appearance = [NSAppearance appearanceNamed:NSAppearanceNameDarkAqua];
    if ([what isEqual:@"light"]) window.appearance = [NSAppearance appearanceNamed:NSAppearanceNameAqua];
    if ([what isEqual:@"system"]) window.appearance = nil;
}

- (void)folder:(id)__unused from {
    const char* const own = getenv("ZERODRAM_FOLDER");
    NSURL* const u = own ? [NSURL fileURLWithPath:@(own)]
                         : [[NSFileManager.defaultManager URLForDirectory:NSApplicationSupportDirectory inDomain:NSUserDomainMask appropriateForURL:nil
                                                                   create:YES
                                                                    error:nil] URLByAppendingPathComponent:@"ZeroDRAM/models"];
    [NSFileManager.defaultManager createDirectoryAtURL:u withIntermediateDirectories:YES attributes:nil error:nil];
    [NSWorkspace.sharedWorkspace openURL:u];
}
- (void)chat:(id)__unused from { [self run:@"select(fresh())"]; }
- (void)models:(id)__unused from { [self run:@"go('models')"]; }
- (void)larger:(id)__unused from { view.pageZoom = MIN(view.pageZoom + .1, 2); }
- (void)smaller:(id)__unused from { view.pageZoom = MAX(view.pageZoom - .1, .5); }
- (void)usual:(id)__unused from { view.pageZoom = 1; }
- (void)site:(id)__unused from { [NSWorkspace.sharedWorkspace openURL:[NSURL URLWithString:@"https://github.com/andreaaaaaaaaa11111/ZeroDRAM"]]; }

// ------------------------------------------------------------------------------------------- what the page cannot do
- (bool)mine:(NSURL*)u { return [u.scheme isEqual:@"blob"] || [u.absoluteString hasPrefix:[address stringByAppendingString:@"/"]]; }

- (void)webView:(WKWebView*)__unused w decidePolicyForNavigationAction:(WKNavigationAction*)a decisionHandler:(void (^)(WKNavigationActionPolicy))answer {
    NSURL* const u = a.request.URL;
    if ([self mine:u]) return answer(a.shouldPerformDownload ? WKNavigationActionPolicyDownload : WKNavigationActionPolicyAllow);
    answer(WKNavigationActionPolicyCancel);
    if (a.navigationType == WKNavigationTypeLinkActivated) [self outside:u];
}
- (WKWebView*)webView:(WKWebView*)__unused w
    createWebViewWithConfiguration:(WKWebViewConfiguration*)__unused c
               forNavigationAction:(WKNavigationAction*)a
                    windowFeatures:(WKWindowFeatures*)__unused f {
    [self outside:a.request.URL];
    return nil;
}
- (void)outside:(NSURL*)u { // links open in the browser
    if ([u.scheme isEqual:@"https"] || [u.scheme isEqual:@"http"]) [NSWorkspace.sharedWorkspace openURL:u];
}
- (void)webView:(WKWebView*)__unused w
    runOpenPanelWithParameters:(WKOpenPanelParameters*)p
              initiatedByFrame:(WKFrameInfo*)__unused f
             completionHandler:(void (^)(NSArray<NSURL*>*))done {
    NSOpenPanel* const o = [NSOpenPanel openPanel];
    o.allowsMultipleSelection = p.allowsMultipleSelection;
    [o beginSheetModalForWindow:window completionHandler:^(NSModalResponse r) { done(r == NSModalResponseOK ? o.URLs : nil); }];
}
- (void)webView:(WKWebView*)__unused w navigationAction:(WKNavigationAction*)__unused a didBecomeDownload:(WKDownload*)d { d.delegate = self; }
- (void)download:(WKDownload*)__unused d
    decideDestinationUsingResponse:(NSURLResponse*)__unused r
                 suggestedFilename:(NSString*)name
                 completionHandler:(void (^)(NSURL*))done {
    NSSavePanel* const s = [NSSavePanel savePanel];
    s.nameFieldStringValue = name;
    [s beginSheetModalForWindow:window
              completionHandler:^(NSModalResponse r) {
                  if (r == NSModalResponseOK) [NSFileManager.defaultManager removeItemAtURL:s.URL error:nil]; // the panel has asked
                  done(r == NSModalResponseOK ? s.URL : nil);
              }];
}
- (void)webViewWebContentProcessDidTerminate:(WKWebView*)__unused w { [self show]; }
- (void)webView:(WKWebView*)__unused w didFinishNavigation:(WKNavigation*)__unused n {
    if (!self.picture) return;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{
        [view callAsyncJavaScript:self.script ?: @"return document.body.innerText"
                        arguments:nil
                          inFrame:nil
                   inContentWorld:WKContentWorld.pageWorld
                completionHandler:^(id text, NSError* e) {
                    puts(e ? e.description.UTF8String : [text description].UTF8String);
                    [view takeSnapshotWithConfiguration:nil
                                      completionHandler:^(NSImage* i, NSError*) {
                                          const bool ok = i && save([NSBitmapImageRep imageRepWithData:i.TIFFRepresentation], self.picture);
                                          [self finish];
                                          exit(ok && !e ? 0 : 1);
                                      }];
                }];
    });
}
@end

namespace {
void menus(App* app) {
    NSMenu* const bar = [NSMenu new];
    const auto menu = [&](NSString* title) {
        NSMenu* const m = [[NSMenu alloc] initWithTitle:title];
        [bar addItemWithTitle:title action:nil keyEquivalent:@""].submenu = m;
        return m;
    };
    const auto own = [&](NSMenu* m, NSString* title, SEL what, NSString* k) { [m addItemWithTitle:title action:what keyEquivalent:k].target = app; };
    NSMenu* m = menu(@"ZeroDRAM");
    [m addItemWithTitle:words(@"About ZeroDRAM", @"Informazioni su ZeroDRAM") action:@selector(orderFrontStandardAboutPanel:) keyEquivalent:@""];
    [m addItem:NSMenuItem.separatorItem];
    [m addItemWithTitle:words(@"Hide ZeroDRAM", @"Nascondi ZeroDRAM") action:@selector(hide:) keyEquivalent:@"h"];
    [m addItemWithTitle:words(@"Hide others", @"Nascondi altre") action:@selector(hideOtherApplications:) keyEquivalent:@"h"].keyEquivalentModifierMask =
        NSEventModifierFlagCommand | NSEventModifierFlagOption;
    [m addItem:NSMenuItem.separatorItem];
    [m addItemWithTitle:words(@"Quit ZeroDRAM", @"Esci da ZeroDRAM") action:@selector(terminate:) keyEquivalent:@"q"];
    m = menu(words(@"File", @"File"));
    own(m, words(@"New chat", @"Nuova chat"), @selector(chat:), @"n");
    own(m, words(@"Models", @"Modelli"), @selector(models:), @"");
    own(m, words(@"Show the folder of the models", @"Mostra la cartella dei modelli"), @selector(folder:), @"");
    [m addItem:NSMenuItem.separatorItem];
    [m addItemWithTitle:words(@"Close", @"Chiudi") action:@selector(performClose:) keyEquivalent:@"w"];
    m = menu(words(@"Edit", @"Modifica"));
    [m addItemWithTitle:words(@"Undo", @"Annulla") action:@selector(undo:) keyEquivalent:@"z"];
    [m addItemWithTitle:words(@"Redo", @"Ripristina") action:@selector(redo:) keyEquivalent:@"Z"];
    [m addItem:NSMenuItem.separatorItem];
    [m addItemWithTitle:words(@"Cut", @"Taglia") action:@selector(cut:) keyEquivalent:@"x"];
    [m addItemWithTitle:words(@"Copy", @"Copia") action:@selector(copy:) keyEquivalent:@"c"];
    [m addItemWithTitle:words(@"Paste", @"Incolla") action:@selector(paste:) keyEquivalent:@"v"];
    [m addItemWithTitle:words(@"Select all", @"Seleziona tutto") action:@selector(selectAll:) keyEquivalent:@"a"];
    m = menu(words(@"View", @"Vista"));
    own(m, words(@"Larger", @"Ingrandisci"), @selector(larger:), @"+");
    own(m, words(@"Smaller", @"Riduci"), @selector(smaller:), @"-");
    own(m, words(@"Actual size", @"Dimensioni reali"), @selector(usual:), @"0");
    [m addItem:NSMenuItem.separatorItem];
    [m addItemWithTitle:words(@"Full screen", @"A tutto schermo") action:@selector(toggleFullScreen:) keyEquivalent:@"f"].keyEquivalentModifierMask =
        NSEventModifierFlagCommand | NSEventModifierFlagControl;
    m = menu(words(@"Window", @"Finestra"));
    [m addItemWithTitle:words(@"Minimise", @"Contrai") action:@selector(performMiniaturize:) keyEquivalent:@"m"];
    [m addItemWithTitle:words(@"Zoom", @"Ridimensiona") action:@selector(performZoom:) keyEquivalent:@""];
    NSApp.windowsMenu = m;
    m = menu(words(@"Help", @"Aiuto"));
    own(m, words(@"ZeroDRAM on GitHub", @"ZeroDRAM su GitHub"), @selector(site:), @"");
    NSApp.helpMenu = m;
    NSApp.mainMenu = bar;
}
} // namespace

int main(int n, char** v) {
    @autoreleasepool {
        if (n == 3 && !strcmp(v[1], "--icon")) return icon(@(v[2]));
        NSApplication* const a = NSApplication.sharedApplication;
        App* const app = [App new];
        app.size = NSMakeSize(1160, 780);
        if (n >= 3 && !strcmp(v[1], "--picture")) app.picture = @(v[2]);
        if (n >= 4 && app.picture) app.script = @(v[3]);
        if (n == 6 && app.picture) app.size = NSMakeSize(MAX(200, atoi(v[4])), MAX(200, atoi(v[5])));
        a.delegate = app;
        a.activationPolicy = app.picture ? NSApplicationActivationPolicyProhibited : NSApplicationActivationPolicyRegular;
        menus(app);
        [a run];
    }
}
