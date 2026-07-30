# Security and privacy

Do not place provider credentials in source files, command-line arguments,
committed configuration, or the CacheScope runtime directory. Supply
credentials through the provider's supported secret mechanism.

CacheScope records hashes and decision metadata for reproducibility. A host
integration may also write task-derived Todo content and provider call
identifiers to its runtime directory. Use a fresh private directory for each
run, restrict its permissions, and exclude it from source control.

To report a vulnerability without disclosing sensitive data, use the private
security-reporting channel of the repository that publishes this package.
