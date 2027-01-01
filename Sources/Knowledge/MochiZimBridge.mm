#import "MochiZimBridge.h"

#include <algorithm>
#include <memory>
#include <mutex>
#include <stdlib.h>
#include <string>
#include <unordered_map>
#include <vector>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdocumentation"
#include "zim/archive.h"
#include "zim/entry.h"
#include "zim/error.h"
#include "zim/item.h"
#include "zim/search.h"
#include "zim/suggestion.h"
#pragma clang diagnostic pop

@interface MochiZimHit ()
@property (nonatomic, copy, readwrite) NSString *archiveName;
@property (nonatomic, copy, readwrite) NSString *title;
@property (nonatomic, copy, readwrite) NSString *path;
@property (nonatomic, copy, readwrite) NSString *snippet;
@property (nonatomic, assign, readwrite) double score;
@end

@implementation MochiZimHit
@end

@interface MochiZimArchiveSummary ()
@property (nonatomic, copy, readwrite) NSString *fileName;
@property (nonatomic, copy, readwrite) NSString *title;
@property (nonatomic, assign, readwrite) uint64_t byteSize;
@property (nonatomic, assign, readwrite) uint32_t articleCount;
@property (nonatomic, assign, readwrite) BOOL hasFullTextIndex;
@end

@implementation MochiZimArchiveSummary
@end

namespace {

/// Trims trailing incomplete UTF-8 multi-byte sequence so NSString UTF-8 conversion never returns nil.
void trimIncompleteUTF8(std::string &s) {
    if (s.empty()) return;
    size_t n = s.size();
    size_t i = n;
    size_t cont = 0;
    while (i > 0 && cont < 3 && (static_cast<unsigned char>(s[i - 1]) & 0xC0) == 0x80) {
        --i;
        ++cont;
    }
    if (i == 0) return;
    unsigned char lead = static_cast<unsigned char>(s[i - 1]);
    size_t expected = 1;
    if ((lead & 0x80) == 0) expected = 1;
    else if ((lead & 0xE0) == 0xC0) expected = 2;
    else if ((lead & 0xF0) == 0xE0) expected = 3;
    else if ((lead & 0xF8) == 0xF0) expected = 4;
    else {
        // Lone invalid lead byte at the cut boundary.
        s.resize(i - 1);
        return;
    }
    size_t avail = n - (i - 1);
    if (avail < expected) {
        s.resize(i - 1);
    }
}

NSString *safeNSString(const std::string &raw) {
    if (raw.empty()) return @"";
    std::string copy = raw;
    trimIncompleteUTF8(copy);
    NSString *s = [[NSString alloc] initWithBytes:copy.data() length:copy.size() encoding:NSUTF8StringEncoding];
    if (s) return s;
    return [[NSString alloc] initWithBytes:copy.data() length:copy.size() encoding:NSISOLatin1StringEncoding] ?: @"";
}

std::string stripHTMLToPlainText(const std::string &raw, size_t limit, size_t maxScanBytes = 96000) {
    std::string out;
    out.reserve(std::min(raw.size(), limit + 64));
    bool inTag = false;
    bool inSkipTag = false;
    std::string tagBuf;
    size_t scanLimit = std::min(raw.size(), maxScanBytes);

    for (size_t i = 0; i < scanLimit; ++i) {
        char c = raw[i];
        if (c == '<') {
            inTag = true;
            tagBuf.clear();
            continue;
        }
        if (inTag) {
            if (c == '>') {
                inTag = false;
                for (char &tc : tagBuf) tc = static_cast<char>(tolower(static_cast<unsigned char>(tc)));
                if (tagBuf.rfind("script", 0) == 0 || tagBuf.rfind("style", 0) == 0) {
                    inSkipTag = true;
                } else if (tagBuf.rfind("/script", 0) == 0 || tagBuf.rfind("/style", 0) == 0) {
                    inSkipTag = false;
                }
                if (!out.empty() && out.back() != ' ') out.push_back(' ');
            } else if (tagBuf.size() < 24) {
                tagBuf.push_back(c);
            }
            continue;
        }
        if (inSkipTag) continue;
        if (c == '\r' || c == '\n' || c == '\t') c = ' ';
        if (c == ' ' && (out.empty() || out.back() == ' ')) continue;
        out.push_back(c);
        if (out.size() >= limit) break;
    }

    trimIncompleteUTF8(out);
    while (!out.empty() && out.back() == ' ') out.pop_back();
    if (out.size() >= limit) out += "...";
    return out;
}

} // namespace

@implementation MochiZimBridge {
    std::mutex _mu;
    std::unordered_map<std::string, std::shared_ptr<zim::Archive>> _archives;
    std::string _cachedSearcherDir;
    std::vector<std::string> _cachedFulltextNames;
    std::unique_ptr<zim::Searcher> _unifiedSearcher;
    std::unordered_map<std::string, std::string> _uuidToName;
}

+ (instancetype)shared {
    static MochiZimBridge *instance = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        instance = [[MochiZimBridge alloc] init];
    });
    return instance;
}

- (instancetype)init {
    self = [super init];
    if (self) {
        setenv("ZIM_CLUSTERCACHE", "16M", 0);
    }
    return self;
}

- (std::shared_ptr<zim::Archive>)openArchiveAtPath:(NSString *)path {
    std::string key = path.UTF8String ? std::string(path.UTF8String) : std::string();
    if (key.empty()) return nullptr;
    auto it = _archives.find(key);
    if (it != _archives.end()) return it->second;
    try {
        auto arch = std::make_shared<zim::Archive>(key);
        _archives[key] = arch;
        return arch;
    } catch (...) {
        return nullptr;
    }
}

/// Builds or reuses ONE unified XapianSearcher across all full-text ZIM archives in directoryPath.
- (void)ensureUnifiedSearcherForDirectory:(NSString *)directoryPath
                                 zimNames:(NSArray<NSString *> *)sortedZims {
    std::string dirStr = directoryPath.UTF8String ? std::string(directoryPath.UTF8String) : std::string();
    std::vector<std::string> fulltextNames;
    std::vector<zim::Archive> fulltextArchives;

    for (NSString *name in sortedZims) {
        NSString *full = [directoryPath stringByAppendingPathComponent:name];
        auto arch = [self openArchiveAtPath:full];
        if (!arch) continue;
        std::string nStr = name.UTF8String ? std::string(name.UTF8String) : std::string();
        try {
            std::string uuidStr = static_cast<std::string>(arch->getUuid());
            _uuidToName[uuidStr] = nStr;
        } catch (...) {}
        if (arch->hasFulltextIndex()) {
            fulltextNames.push_back(nStr);
            fulltextArchives.push_back(*arch);
        }
    }

    if (_unifiedSearcher && _cachedSearcherDir == dirStr && _cachedFulltextNames == fulltextNames) {
        return;
    }

    _unifiedSearcher.reset();
    _cachedSearcherDir = dirStr;
    _cachedFulltextNames = fulltextNames;
    if (!fulltextArchives.empty()) {
        try {
            _unifiedSearcher = std::make_unique<zim::Searcher>(fulltextArchives);
        } catch (...) {
            _unifiedSearcher.reset();
        }
    }
}

- (NSArray<NSString *> *)sortedZimFileNamesInDirectory:(NSString *)directoryPath {
    NSFileManager *fm = [NSFileManager defaultManager];
    NSArray<NSString *> *items = [fm contentsOfDirectoryAtPath:directoryPath error:nil];
    if (!items) return @[];
    NSMutableArray<NSString *> *zims = [NSMutableArray array];
    for (NSString *name in items) {
        if ([name.lowercaseString hasSuffix:@".zim"]) {
            [zims addObject:name];
        }
    }
    [zims sortUsingSelector:@selector(localizedCaseInsensitiveCompare:)];
    return zims;
}

- (NSArray<MochiZimArchiveSummary *> *)scanDirectory:(NSString *)directoryPath {
    NSArray<NSString *> *zims = [self sortedZimFileNamesInDirectory:directoryPath];
    if (zims.count == 0) return @[];

    NSFileManager *fm = [NSFileManager defaultManager];
    NSMutableArray<MochiZimArchiveSummary *> *out = [NSMutableArray array];
    std::lock_guard<std::mutex> guard(_mu);
    for (NSString *name in zims) {
        NSString *full = [directoryPath stringByAppendingPathComponent:name];
        NSDictionary<NSFileAttributeKey, id> *attrs = [fm attributesOfItemAtPath:full error:nil];
        uint64_t byteSize = [attrs[NSFileSize] unsignedLongLongValue];
        auto arch = [self openArchiveAtPath:full];
        if (!arch) continue;

        MochiZimArchiveSummary *summary = [[MochiZimArchiveSummary alloc] init];
        summary.fileName = name;
        summary.byteSize = byteSize;
        summary.articleCount = arch->getArticleCount();
        summary.hasFullTextIndex = arch->hasFulltextIndex();
        try {
            std::string t = arch->getMetadata("Title");
            summary.title = t.empty() ? name : (safeNSString(t).length > 0 ? safeNSString(t) : name);
        } catch (...) {
            summary.title = name;
        }
        [out addObject:summary];
    }
    [self ensureUnifiedSearcherForDirectory:directoryPath zimNames:zims];
    return out;
}

- (NSArray<MochiZimHit *> *)searchQuery:(NSString *)query
                            inDirectory:(NSString *)directoryPath
                             maxResults:(NSUInteger)maxResults {
    NSString *trimmed = [query stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    if (trimmed.length == 0) return @[];
    NSUInteger limit = MAX((NSUInteger)1, MIN(maxResults, (NSUInteger)10));

    NSArray<NSString *> *zims = [self sortedZimFileNamesInDirectory:directoryPath];
    if (zims.count == 0) return @[];

    std::string qStr = trimmed.UTF8String ? std::string(trimmed.UTF8String) : std::string();
    if (qStr.empty()) return @[];

    NSMutableArray<MochiZimHit *> *hits = [NSMutableArray array];
    NSMutableSet<NSString *> *seenKeys = [NSMutableSet set];

    std::lock_guard<std::mutex> guard(_mu);
    [self ensureUnifiedSearcherForDirectory:directoryPath zimNames:zims];

    // 1. Unified globally-ranked full-text search across ALL indexed ZIM archives in one Xapian query.
    if (_unifiedSearcher) {
        try {
            auto search = _unifiedSearcher->search(zim::Query(qStr));
            auto resSet = search.getResults(0, static_cast<int>(limit));
            for (auto it = resSet.begin(); it != resSet.end(); ++it) {
                if (hits.count >= limit) break;
                zim::Item item = it->getItem(it->isRedirect());
                NSString *title = safeNSString(item.getTitle());
                NSString *itemPath = safeNSString(item.getPath());
                std::string archNameStr = "library.zim";
                try {
                    std::string uStr = static_cast<std::string>(it.getZimId());
                    auto uIt = _uuidToName.find(uStr);
                    if (uIt != _uuidToName.end()) archNameStr = uIt->second;
                } catch (...) {}
                NSString *archName = safeNSString(archNameStr);
                NSString *dedup = [NSString stringWithFormat:@"%@|%@", archName, itemPath];
                if ([seenKeys containsObject:dedup]) continue;
                [seenKeys addObject:dedup];

                // Prefer Xapian's query-matched snippet first (fast + directly relevant); fall back to lead text.
                std::string plain = stripHTMLToPlainText(it.getSnippet(), 380, 16000);
                if (plain.size() < 40 && item.getMimetype().find("text") != std::string::npos) {
                    zim::Blob blob = item.getData();
                    plain = stripHTMLToPlainText(std::string(blob.data(), std::min<size_t>(blob.size(), 32000)), 380, 32000);
                }

                MochiZimHit *hit = [[MochiZimHit alloc] init];
                hit.archiveName = archName;
                hit.title = title.length > 0 ? title : itemPath;
                hit.path = itemPath;
                hit.snippet = safeNSString(plain);
                hit.score = it.getScore();
                [hits addObject:hit];
            }
        } catch (...) {
            // Fall through to suggestion pass if unified Xapian query throws on syntax edge cases.
        }
    }

    // 2. Round-robin fallback over suggestion-only archives (or if full-text returned fewer than limit).
    if (hits.count < limit) {
        for (NSString *name in zims) {
            if (hits.count >= limit) break;
            NSString *full = [directoryPath stringByAppendingPathComponent:name];
            auto arch = [self openArchiveAtPath:full];
            if (!arch || arch->hasFulltextIndex()) continue;
            try {
                auto sug = zim::SuggestionSearcher(*arch).suggest(qStr).getResults(0, 2);
                for (auto it = sug.begin(); it != sug.end(); ++it) {
                    if (hits.count >= limit) break;
                    std::string pStr = it->getPath();
                    NSString *itemPath = safeNSString(pStr);
                    NSString *dedup = [NSString stringWithFormat:@"%@|%@", name, itemPath];
                    if ([seenKeys containsObject:dedup]) continue;
                    [seenKeys addObject:dedup];

                    zim::Entry entry = arch->getEntryByPath(pStr);
                    zim::Item item = entry.getItem(entry.isRedirect());
                    NSString *title = safeNSString(item.getTitle());
                    std::string plain;
                    if (item.getMimetype().find("text") != std::string::npos) {
                        zim::Blob blob = item.getData();
                        plain = stripHTMLToPlainText(std::string(blob.data(), std::min<size_t>(blob.size(), 24000)), 340, 24000);
                    }

                    MochiZimHit *hit = [[MochiZimHit alloc] init];
                    hit.archiveName = name;
                    hit.title = title.length > 0 ? title : itemPath;
                    hit.path = itemPath;
                    hit.snippet = safeNSString(plain);
                    hit.score = 10.0;
                    [hits addObject:hit];
                }
            } catch (...) {
                continue;
            }
        }
    }

    return hits;
}

- (NSString *)readArticleAtPath:(NSString *)articlePath
                      inArchive:(NSString *)archiveName
                    inDirectory:(NSString *)directoryPath
                         offset:(NSUInteger)offset
                       maxChars:(NSUInteger)maxChars {
    NSString *cleanArch = [archiveName lastPathComponent];
    NSString *cleanPath = [articlePath stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    if (cleanArch.length == 0 || cleanPath.length == 0) {
        return @"Specify both archive name and article path (from search_knowledge).";
    }
    NSUInteger cap = MAX((NSUInteger)512, MIN(maxChars, (NSUInteger)4096));

    std::lock_guard<std::mutex> guard(_mu);
    NSString *full = [directoryPath stringByAppendingPathComponent:cleanArch];
    auto arch = [self openArchiveAtPath:full];
    if (!arch) {
        return [NSString stringWithFormat:@"Offline archive '%@' not found.", cleanArch];
    }

    try {
        std::string pStr = cleanPath.UTF8String ? std::string(cleanPath.UTF8String) : std::string();
        zim::Entry entry = arch->getEntryByPath(pStr);
        zim::Item item = entry.getItem(entry.isRedirect());
        if (item.getMimetype().find("text") == std::string::npos) {
            return @"Article is non-text media and cannot be read as plain text.";
        }
        zim::Blob blob = item.getData();
        std::string plain = stripHTMLToPlainText(std::string(blob.data(), std::min<size_t>(blob.size(), 256000)), 64000, 256000);
        NSString *fullText = safeNSString(plain);
        NSUInteger totalLen = fullText.length;
        if (offset >= totalLen) {
            return [NSString stringWithFormat:@"[%@ | %@] End of article (%lu chars total).", cleanArch, cleanPath, (unsigned long)totalLen];
        }
        NSUInteger sliceLen = MIN(cap, totalLen - offset);
        NSString *page = [fullText substringWithRange:NSMakeRange(offset, sliceLen)];
        NSUInteger nextOffset = offset + sliceLen;
        NSString *title = safeNSString(item.getTitle());
        if (nextOffset < totalLen) {
            return [NSString stringWithFormat:@"[%@ | %@ | chars %lu-%lu of %lu]\n%@\n... (pass offset=%lu for next page)",
                    cleanArch, title.length > 0 ? title : cleanPath,
                    (unsigned long)offset, (unsigned long)nextOffset, (unsigned long)totalLen,
                    page, (unsigned long)nextOffset];
        }
        return [NSString stringWithFormat:@"[%@ | %@ | chars %lu-%lu of %lu]\n%@",
                cleanArch, title.length > 0 ? title : cleanPath,
                (unsigned long)offset, (unsigned long)nextOffset, (unsigned long)totalLen, page];
    } catch (...) {
        return [NSString stringWithFormat:@"Article '%@' not found in '%@'.", cleanPath, cleanArch];
    }
}

@end
