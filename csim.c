// LRU cache simulator with write-back and write-allocate policies.

#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
  uint64_t tag;
  size_t age; // Rank within this set: zero is most recently used.
  int valid;
  int dirty;
} CacheLine;

typedef struct {
  CacheLine *lines;
  size_t set_count;
  size_t associativity;
  unsigned int set_bits;
  unsigned int block_bits;
  int hits;
  int misses;
  int evictions;
  int verbose;
} Cache;

void printSummary(int hits, int misses, int evictions)
{
  printf("hits:%d misses:%d evictions:%d\n", hits, misses, evictions);
  FILE *output_fp = fopen(".csim_results", "w");
  assert(output_fp);
  fprintf(output_fp, "%d %d %d\n", hits, misses, evictions);
  fclose(output_fp);
}

void printHelp(const char *name)
{
  printf(
      "Usage: %s [-hv] -s <num> -E <num> -b <num> -t <file>\n"
      "Options:\n"
      "  -h         Print this help message.\n"
      "  -v         Optional verbose flag.\n"
      "  -s <num>   Number of set index bits.\n"
      "  -E <num>   Number of lines per set.\n"
      "  -b <num>   Number of block offset bits.\n"
      "  -t <file>  Trace file.\n\n"
      "Examples:\n"
      "  linux>  %s -s 4 -E 1 -b 4 -t traces/yi.trace\n"
      "  linux>  %s -v -s 8 -E 2 -b 4 -t traces/yi.trace\n",
      name, name, name);
}

/* Reject signs, overflow, and trailing text instead of silently using atoi. */
static int parse_unsigned(const char *text, uintmax_t *value)
{
  char *end;
  if (!isdigit((unsigned char)*text))
    return 0;
  errno = 0;
  *value = strtoumax(text, &end, 10);
  return errno != ERANGE && *end == '\0';
}

/* Return 0 for a blank line, 1 for an access, and -1 for invalid input. */
static int parse_trace(char *text, char *operation, uint64_t *address,
                       unsigned int *size)
{
  char *end;
  while (isspace((unsigned char)*text))
    ++text;
  if (*text == '\0')
    return 0;
  *operation = *text++;
  if (strchr("LSMI", *operation) == NULL ||
      !isspace((unsigned char)*text))
    return -1;
  while (isspace((unsigned char)*text))
    ++text;
  if (!isxdigit((unsigned char)*text))
    return -1;
  errno = 0;
  uintmax_t parsed_address = strtoumax(text, &end, 16);
  if (errno == ERANGE || parsed_address > UINT64_MAX || end == text ||
      *end != ',')
    return -1;
  text = end + 1;
  if (!isdigit((unsigned char)*text))
    return -1;
  errno = 0;
  uintmax_t parsed_size = strtoumax(text, &end, 10);
  if (errno == ERANGE || parsed_size == 0 || parsed_size > 8 ||
      (*end != '\0' && !isspace((unsigned char)*end)))
    return -1;
  text = end;
  while (isspace((unsigned char)*text))
    ++text;
  /* The optional register number belongs to Part B, not the cache model. */
  if (*text != '\0') {
    errno = 0;
    (void)strtol(text, &end, 10);
    if (errno == ERANGE || end == text)
      return -1;
    while (isspace((unsigned char)*end))
      ++end;
    if (*end != '\0')
      return -1;
  }
  *address = (uint64_t)parsed_address;
  *size = (unsigned int)parsed_size;
  return 1;
}

static int access_cache(Cache *cache, uint64_t address, int is_store)
{
  uint64_t block = address >> cache->block_bits;
  size_t set_index = (size_t)(block & (uint64_t)(cache->set_count - 1));
  /* Shifting by 64 is undefined, including when the intended tag is zero. */
  uint64_t tag = cache->set_bits + cache->block_bits == 64
                     ? 0
                     : block >> cache->set_bits;
  CacheLine *set = cache->lines + set_index * cache->associativity;
  size_t chosen = cache->associativity;
  size_t empty = cache->associativity;
  size_t oldest = 0;
  for (size_t i = 0; i < cache->associativity; ++i) {
    if (set[i].valid && set[i].tag == tag)
      chosen = i;
    if (!set[i].valid && empty == cache->associativity)
      empty = i;
    if (set[i].age > set[oldest].age)
      oldest = i;
  }

  size_t previous_age;
  if (chosen != cache->associativity) {
    if (cache->hits == INT_MAX)
      return 0;
    ++cache->hits;
    previous_age = set[chosen].age;
    if (cache->verbose)
      printf(" hit");
  } else {
    if (cache->misses == INT_MAX)
      return 0;
    ++cache->misses;
    if (cache->verbose)
      printf(" miss");
    if (empty != cache->associativity) {
      chosen = empty;
    } else {
      chosen = oldest;
      ++cache->evictions; // At most one eviction per miss, so no overflow.
      if (cache->verbose)
        printf(" eviction");
    }
    /* Write-allocate loads a line on a store miss. A dirty victim is written
       back to memory; that transfer is not another processor cache access. */
    set[chosen].tag = tag;
    set[chosen].dirty = 0;
    previous_age = cache->associativity;
  }

  /* Keeping ranks bounded by E-1 avoids timestamp overflow on long traces. */
  for (size_t i = 0; i < cache->associativity; ++i)
    if (i != chosen && set[i].valid && set[i].age < previous_age)
      ++set[i].age;
  set[chosen].valid = 1;
  set[chosen].age = 0;
  if (is_store)
    set[chosen].dirty = 1;
  return 1;
}

int main(int argc, char *argv[])
{
  Cache cache = {0};
  uintmax_t s = 0, E = 0, b = 0;
  int have_s = 0, have_E = 0, have_b = 0;
  const char *trace_path = NULL;
  int option;
  opterr = 0;
  while ((option = getopt(argc, argv, "hvs:E:b:t:")) != -1) {
    switch (option) {
    case 'h':
      printHelp(argv[0]);
      return EXIT_SUCCESS;
    case 'v':
      cache.verbose = 1;
      break;
    case 's':
      if (!parse_unsigned(optarg, &s))
        goto invalid_arguments;
      have_s = 1;
      break;
    case 'E':
      if (!parse_unsigned(optarg, &E))
        goto invalid_arguments;
      have_E = 1;
      break;
    case 'b':
      if (!parse_unsigned(optarg, &b))
        goto invalid_arguments;
      have_b = 1;
      break;
    case 't':
      trace_path = optarg;
      break;
    default:
      goto invalid_arguments;
    }
  }
  if (!have_s || !have_E || !have_b || trace_path == NULL || optind != argc ||
      s >= sizeof(size_t) * CHAR_BIT || s > 63 || b > 63 || s + b > 64 ||
      E == 0 || E > SIZE_MAX)
    goto invalid_arguments;
  cache.set_bits = (unsigned int)s;
  cache.block_bits = (unsigned int)b;
  cache.set_count = (size_t)1 << cache.set_bits;
  cache.associativity = (size_t)E;
  if (cache.set_count > SIZE_MAX / sizeof(CacheLine) / cache.associativity) {
    fprintf(stderr, "Cache allocation size is too large.\n");
    return EXIT_FAILURE;
  }
  cache.lines = calloc(cache.set_count * cache.associativity, sizeof(CacheLine));
  if (cache.lines == NULL) {
    perror("Cannot allocate cache");
    return EXIT_FAILURE;
  }
  FILE *trace = fopen(trace_path, "r");
  if (trace == NULL) {
    perror(trace_path);
    free(cache.lines);
    return EXIT_FAILURE;
  }

  char *line = NULL;
  size_t capacity = 0, line_number = 0;
  int status = EXIT_SUCCESS;
  while (getline(&line, &capacity, trace) != -1) {
    char operation;
    uint64_t address;
    unsigned int size;
    ++line_number;
    int parsed = parse_trace(line, &operation, &address, &size);
    if (parsed < 0) {
      fprintf(stderr, "%s:%zu: invalid trace record.\n", trace_path, line_number);
      status = EXIT_FAILURE;
      break;
    }
    if (parsed == 0 || operation == 'I')
      continue;
    if (cache.verbose)
      printf("%c %" PRIx64 ",%u", operation, address, size);
    /* Each trace record is one cache request; size and register do not change
       its count. Also accept conventional modify records as load then store. */
    if (!access_cache(&cache, address, operation == 'S') ||
        (operation == 'M' && !access_cache(&cache, address, 1))) {
      fprintf(stderr, "Trace counters exceed the printSummary integer range.\n");
      status = EXIT_FAILURE;
      break;
    }
    if (cache.verbose)
      putchar('\n');
  }
  if (status == EXIT_SUCCESS && !feof(trace)) {
    perror("Cannot read trace");
    status = EXIT_FAILURE;
  }
  free(line);
  fclose(trace);
  free(cache.lines);
  if (status == EXIT_SUCCESS)
    printSummary(cache.hits, cache.misses, cache.evictions);
  return status;

invalid_arguments:
  fprintf(stderr, "Invalid or missing arguments. Use %s -h for help.\n", argv[0]);
  return EXIT_FAILURE;
}
