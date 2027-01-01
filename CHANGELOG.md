# Changelog

All notable changes to PodGen are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.2.0] - 2026-12-31

### Added

- Opt-in parallel turn synthesis: `podgen generate --jobs N`, the `PODGEN_JOBS`
  environment variable, or `PipelineConfig.jobs`. `N` must be an integer from 1 to 32
  and defaults to 1 (the unchanged sequential path). Parallelism only applies to
  providers that declare `supports_concurrent_synthesis` (`openai` and `fake`). With
  `omnivoice`, or any provider that does not declare it, `--jobs` greater than 1 logs a
  warning and synthesis runs sequentially. Turn order, transcripts, chapter timings and
  `--on-error` semantics match a sequential run.
- Cache pruning: `podgen cache --prune` with `--max-age-days` and/or `--max-size`
  (at least one is required). It removes entries unused for longer than the age budget,
  then evicts least-recently-used entries until the cache fits the size budget.
  `--dry-run` reports what would be removed without deleting anything. Prune also
  removes orphaned halves of turn/prompt pairs and `.tmp_*` files older than one hour.
  `--turns-only` / `--prompts-only` limit pruning to one kind of entry. The same
  operation is available as `PodgenCache.prune()`, which returns a `CachePruneResult`.

### Changed

- Cache hits now refresh the entry's modification time (touch-on-hit), so a cache
  entry's mtime means "last used" rather than "saved". Entries created before this
  release keep their save-time mtime until their next cache hit, so they may look older
  to `--max-age-days` and LRU eviction than they really are.

### Fixed

- The `openai` provider no longer races on its `sample_rate` state when turns are
  synthesized concurrently; access is now guarded by a lock.

## [2.1.0] - 2026-12-29

### Added

- Slice previews.
- Turn seed re-roll.
- Pronunciation lexicon.
- JSON schemas.
- Release workflow with PyPI trusted publishing.

[2.2.0]: https://github.com/sandeepkv93/podgen/releases/tag/v2.2.0
[2.1.0]: https://github.com/sandeepkv93/podgen/releases/tag/v2.1.0
