// zerodram-reader: the text of a document or a picture, for models that can only read text. It works on this computer, with
// what macOS brings along: PDFKit, the text recognition of the Vision framework, and the readers for office files.
//
//   zerodram-reader NAME < FILE
//
// NAME tells the kind of the file. Every page becomes a line of JSON:
//   {"page": 1, "pages": 3, "text": "..", "seen": true}      seen: the text comes from a picture of the page
// or, if nothing can be read, {"error": ".."}.
#import <AppKit/AppKit.h>
#import <PDFKit/PDFKit.h>
#import <Vision/Vision.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>

// In the system, but not in its headers.
extern "C" __attribute__((weak_import)) int sandbox_init_with_parameters(const char* rules, uint64_t flags, const char* const* more, char** problem);

namespace {
constexpr NSUInteger PAGES = 2000;
constexpr double SIDE = 2600; // longest side in pixels of a page that is recognised

FILE* out; // The frameworks print messages now and then. They go to the errors, not between these lines.

void say(NSDictionary* d) {
    NSData* const j = [NSJSONSerialization dataWithJSONObject:d options:NSJSONWritingWithoutEscapingSlashes error:nil];
    fwrite(j.bytes, 1, j.length, out);
    fputc('\n', out);
    if (fflush(out)) exit(1); // nobody listens
}

int refuse(NSString* why) {
    say(@{@"error" : why});
    return 1;
}

// The lines in reading order. Vision gives them in this order, columns included; an empty line where there is a gap.
NSString* lines(NSArray<VNRecognizedTextObservation*>* all) {
    NSMutableString* const s = [NSMutableString string];
    CGRect before = CGRectNull;
    for (VNRecognizedTextObservation* x in all) {
        NSString* const t = [x topCandidates:1].firstObject.string;
        if (!t.length) continue;
        const CGRect b = x.boundingBox;
        if (!CGRectIsNull(before)) {
            const double middle = CGRectGetMidY(before) - CGRectGetMidY(b), high = MAX(before.size.height, b.size.height);
            if (middle > -.5 * high && middle < .5 * high)
                [s appendString:@"\t"]; // the same line of the page, such as the cells of a table
            else
                [s appendString:middle > 2.2 * high || middle < 0 ? @"\n\n" : @"\n"];
        }
        [s appendString:t];
        before = b;
    }
    return s;
}

// What is written in a picture. about: also codes, and what it shows.
NSString* look(CGImageRef image, CGImagePropertyOrientation way, bool about) {
    VNRecognizeTextRequest* const text = [VNRecognizeTextRequest new];
    text.recognitionLevel = VNRequestTextRecognitionLevelAccurate;
    text.usesLanguageCorrection = YES;
    if (@available(macOS 13.0, *)) text.automaticallyDetectsLanguage = YES;
    // The language of the user first: it decides when a text is short.
    NSError* e = nil;
    NSArray<NSString*>* const known = [text supportedRecognitionLanguagesAndReturnError:&e];
    NSMutableOrderedSet<NSString*>* const wanted = [NSMutableOrderedSet orderedSet];
    for (NSString* mine in [NSLocale.preferredLanguages arrayByAddingObject:@"en-US"])
        for (NSString* k in known)
            if ([[k substringToIndex:2] isEqualToString:[mine substringToIndex:MIN(2u, mine.length)]]) [wanted addObject:k];
    if (wanted.count) text.recognitionLanguages = wanted.array;
    VNDetectBarcodesRequest* const codes = [VNDetectBarcodesRequest new];
    VNClassifyImageRequest* const kinds = [VNClassifyImageRequest new];
    VNImageRequestHandler* const h = [[VNImageRequestHandler alloc] initWithCGImage:image orientation:way options:@{}];
    if (![h performRequests:@[ text ] error:&e]) return nil;
    NSMutableString* const s = [lines(text.results) mutableCopy];
    if (!about) return s;
    [h performRequests:@[ codes ] error:nil];
    for (VNBarcodeObservation* c in codes.results)
        if (c.payloadStringValue.length) [s appendFormat:@"%@[code in the picture: %@]", s.length ? @"\n" : @"", c.payloadStringValue];
    [h performRequests:@[ kinds ] error:nil];
    NSMutableArray<NSString*>* const names = [NSMutableArray array];
    for (VNClassificationObservation* k in kinds.results)
        if (names.count < 8 && k.hasPrecisionRecallCurve && [k hasMinimumRecall:.01f forPrecision:.9f])
            [names addObject:[k.identifier stringByReplacingOccurrencesOfString:@"_" withString:@" "]];
    if (names.count) [s appendFormat:@"%@[the picture seems to show: %@]", s.length ? @"\n\n" : @"", [names componentsJoinedByString:@", "]];
    return s;
}

int picture(NSData* data) {
    CGImageSourceRef const source = CGImageSourceCreateWithData((__bridge CFDataRef)data, nil);
    const size_t pages = source ? MIN(CGImageSourceGetCount(source), PAGES) : 0;
    NSString* const type = source ? (__bridge NSString*)CGImageSourceGetType(source) : nil;
    const bool many = [type isEqualToString:@"public.tiff"]; // in other files these are smaller versions, or a film
    if (!pages) return refuse(@"this file cannot be read");
    for (size_t i = 0; i < (many ? pages : 1); i++) @autoreleasepool {
            // Turned as the camera was held, and not larger than useful.
            NSDictionary* const how = @{
                (id)kCGImageSourceCreateThumbnailFromImageAlways : @YES,
                (id)kCGImageSourceCreateThumbnailWithTransform : @YES,
                (id)kCGImageSourceThumbnailMaxPixelSize : @4000
            };
            CGImageRef const image = CGImageSourceCreateThumbnailAtIndex(source, i, (__bridge CFDictionaryRef)how);
            NSString* const s = image ? look(image, kCGImagePropertyOrientationUp, true) : nil;
            if (image) CGImageRelease(image);
            if (!s) return refuse(@"this picture cannot be read");
            say(@{@"page" : @(i + 1), @"pages" : @(many ? pages : 1), @"text" : s, @"seen" : @YES});
        }
    CFRelease(source);
    return 0;
}

// Letters and digits that are not leftovers of a font without a table of its characters.
NSUInteger useful(NSString* s) {
    NSUInteger n = 0;
    NSCharacterSet* const good = NSCharacterSet.alphanumericCharacterSet;
    for (NSUInteger i = 0; i < s.length; i++) {
        const unichar c = [s characterAtIndex:i];
        n += [good characterIsMember:c] && !(c >= 0xe000 && c <= 0xf8ff);
    }
    return n;
}

int pdf(NSData* data) {
    PDFDocument* const d = [[PDFDocument alloc] initWithData:data];
    if (!d) return refuse(@"this PDF is damaged");
    if (d.isLocked && ![d unlockWithPassword:@""]) return refuse(@"this PDF asks for a password");
    const NSUInteger pages = MIN(d.pageCount, PAGES);
    for (NSUInteger i = 0; i < pages; i++) @autoreleasepool {
            PDFPage* const p = [d pageAtIndex:i];
            NSString* s = p.string ?: @"";
            bool seen = false;
            if (useful(s) < 24) { // a scan
                const CGRect box = [p boundsForBox:kPDFDisplayBoxCropBox];
                const double scale = SIDE / MAX(1, MAX(box.size.width, box.size.height));
                NSImage* const image = [p thumbnailOfSize:NSMakeSize(box.size.width * scale, box.size.height * scale) forBox:kPDFDisplayBoxCropBox];
                CGImageRef const c = [image CGImageForProposedRect:nil context:nil hints:nil];
                NSString* const t = c ? look(c, kCGImagePropertyOrientationUp, false) : nil;
                if (useful(t ?: @"") > useful(s)) {
                    s = t;
                    seen = true;
                }
            }
            say(@{@"page" : @(i + 1), @"pages" : @(pages), @"text" : s, @"seen" : @(seen)});
        }
    if (!pages) return refuse(@"this PDF has no pages");
    return 0;
}

int office(NSData* data, NSString* ending) {
    NSDictionary<NSString*, NSAttributedStringDocumentType>* const kinds = @{
        @"rtf" : NSRTFTextDocumentType,
        @"doc" : NSDocFormatTextDocumentType,
        @"docx" : NSOfficeOpenXMLTextDocumentType,
        @"odt" : NSOpenDocumentTextDocumentType,
        @"xml" : NSWordMLTextDocumentType
    };
    NSError* e = nil;
    NSAttributedString* const s = [[NSAttributedString alloc] initWithData:data
                                                                   options:@{NSDocumentTypeDocumentOption : kinds[ending]}
                                                        documentAttributes:nil
                                                                     error:&e];
    if (!s) return refuse(@"this document cannot be opened");
    NSString* const plain = [s.string stringByReplacingOccurrencesOfString:@"\uFFFC" withString:@""]; // pictures
    say(@{@"page" : @1, @"pages" : @1, @"text" : plain, @"seen" : @NO});
    return 0;
}
} // namespace

int main(int n, char** v) {
    @autoreleasepool {
        if (n != 2) {
            fputs("zerodram-reader NAME < FILE\n", stderr);
            return 2;
        }
        const int own = dup(1);
        if (own < 0 || dup2(2, 1) < 0 || !(out = fdopen(own, "w"))) return 1;
        // The recognition asks for the working folder. It might be one that macOS lets a program open only with the user's
        // permission (the desktop, the documents), and this one needs none of them.
        chdir("/");
        // A file may come from anywhere: this process cannot use the network, and does not live long. It can write only to
        // its own cache, where the system puts the text recognition when it has prepared it for this computer.
        char* problem = nullptr;
        NSString* const cache = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Caches/zerodram-reader"];
        [NSFileManager.defaultManager createDirectoryAtPath:cache withIntermediateDirectories:YES attributes:nil error:nil];
        char real[PATH_MAX];
        const char* const more[] = {"CACHE", realpath(cache.fileSystemRepresentation, real) ? real : "/dev/null", nullptr};
        if (sandbox_init_with_parameters)
            sandbox_init_with_parameters("(version 1)(allow default)(deny network*)(deny file-write*)"
                                         "(allow file-write* (subpath (param \"CACHE\")))", 0, more, &problem);
        const rlimit seconds{1800, 1800};
        setrlimit(RLIMIT_CPU, &seconds);
        struct stat s;
        if (fstat(0, &s) || !S_ISREG(s.st_mode) || s.st_size <= 0) return refuse(@"the file is empty");
        void* const p = mmap(nullptr, size_t(s.st_size), PROT_READ, MAP_PRIVATE, 0, 0);
        if (p == MAP_FAILED) return refuse(@"the file cannot be read");
        NSData* const data = [NSData dataWithBytesNoCopy:p length:size_t(s.st_size) freeWhenDone:NO];
        NSString* const ending = (@(v[1]) ?: @"").pathExtension.lowercaseString;
        const auto begins = [&](const char* with) { return size_t(s.st_size) >= strlen(with) && !memcmp(p, with, strlen(with)); };
        if (begins("%PDF") || [ending isEqualToString:@"pdf"]) return pdf(data);
        if ([@[ @"rtf", @"doc", @"docx", @"odt" ] containsObject:ending]) return office(data, ending);
        return picture(data);
    }
}
