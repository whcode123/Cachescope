# CacheScope

[简体中文](README_CN.md)

CacheScope makes provider-native cached-prefix feedback available to the next
memory decision on the same agent trajectory. It does not train a model,
replace the agent policy, add an agent-callable tool, or rewrite the memory
content proposed by the host agent.

The release contains:

- a missingness-aware provider-usage normalizer;
- a fixed, read-only cache-report renderer;
- a conservative provider-cost certificate;
- a safe memory boundary that changes physical placement while preserving the
  host policy's logical Todo snapshot;
- a layered OpenCode integration under `integrations/opencode/`; and
- provider-free unit tests.

## Method in one step

After provider call `t`, normalize its cache usage into an immutable report.
Before the memory decision at `t + 1`, expose that report in a fixed tail slot.
If the host proposes a non-urgent status-only update, CacheScope may keep the
new logical snapshot in the runtime tail when its conservative cost
certificate is positive. Semantic changes, terminal updates, invalid
telemetry, and nonpositive certificates pass through immediately.

## Install and test

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

The Python core uses only the standard library. The test suite makes no network
request and requires no credential.

## Minimal example

```bash
python examples/minimal_todo.py
```

The example creates synthetic provider usage locally and prints a placement
decision. It does not contact a model provider.

## OpenCode integration

`integrations/opencode/cachescope.ts` is the entry module. The integration is
split into three local layers:

1. `deferred_persistence.ts` captures native Todo proposals and preserves
   logical visibility;
2. `bounded_persistence.ts` enforces a finite release boundary; and
3. `cachescope.ts` applies the provider-cost certificate.

Set `CACHESCOPE_RUNTIME_DIR` to a new absolute directory owned by the current
run. Set `CACHESCOPE_CACHE_NAMESPACE` to an opaque value matching
`ns_[0-9a-f]{12}`. Copy all three TypeScript files together so their relative
imports remain intact. The integration reads no credential and contains no
provider endpoint.

The runtime directory may contain task text, call identifiers, and hashes
generated during use. Treat it as private run data and do not commit it.

## Scope

This package contains the CacheScope method and integration code only. It
intentionally excludes benchmark images, experimental trajectories, provider
responses, manuscript sources, machine-specific configuration, credentials,
and internal research-state files.

## License

Apache License 2.0. See `LICENSE` and `NOTICE`.
