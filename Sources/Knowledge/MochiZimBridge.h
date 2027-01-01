#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

@interface MochiZimHit : NSObject
@property (nonatomic, copy, readonly) NSString *archiveName;
@property (nonatomic, copy, readonly) NSString *title;
@property (nonatomic, copy, readonly) NSString *path;
@property (nonatomic, copy, readonly) NSString *snippet;
@property (nonatomic, assign, readonly) double score;
@end

@interface MochiZimArchiveSummary : NSObject
@property (nonatomic, copy, readonly) NSString *fileName;
@property (nonatomic, copy, readonly) NSString *title;
@property (nonatomic, assign, readonly) uint64_t byteSize;
@property (nonatomic, assign, readonly) uint32_t articleCount;
@property (nonatomic, assign, readonly) BOOL hasFullTextIndex;
@end

@interface MochiZimBridge : NSObject
+ (instancetype)shared;
- (NSArray<MochiZimArchiveSummary *> *)scanDirectory:(NSString *)directoryPath;
- (NSArray<MochiZimHit *> *)searchQuery:(NSString *)query
                            inDirectory:(NSString *)directoryPath
                             maxResults:(NSUInteger)maxResults;
- (NSString *)readArticleAtPath:(NSString *)articlePath
                      inArchive:(NSString *)archiveName
                    inDirectory:(NSString *)directoryPath
                         offset:(NSUInteger)offset
                       maxChars:(NSUInteger)maxChars;
@end

NS_ASSUME_NONNULL_END
