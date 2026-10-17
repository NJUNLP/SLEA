# Repository rules

- Only the lead agent writes or integrates files in this repository. Other agents are read-only or work in isolated directories.
- Treat source papers, legacy code, datasets, weights, and historical outputs as immutable inputs.
- Preserve the paper's algorithms, data selection, prompt formatting, metrics, and aggregation. Document discrepancies instead of silently changing protocols.
- Keep machine-specific paths in an external configuration. Store environments, data, weights, caches, and raw run outputs outside this repository.
- Never add credentials, personal information, machine-specific absolute paths, or local assistant settings to public files.
- Distinguish historical evidence, newly executed results, external references, and unverified claims. Generate result tables from recorded measurements, never embedded paper scores.
- Record numerical differences without declaring them errors or stopping independent experiments. The author judges numerical variation versus mistakes. Mark only clear code-versus-paper protocol contradictions with [P] in the external errata record.
- GPU execution is authorized for the paper's scales, ablations, and cross-model experiments without the former two-GPU-hour cap. Record resource use and run independent jobs across the available GPUs; never split one joint edit into smaller edits and relabel it.
- Validate newly migrated behavior at small scale before expanding it. Stop affected jobs for implementation failures, invalid inputs, or protocol inconsistencies, not merely for differing scores.
- Do not modify the original environment or perform large downloads without explicit authorization. Train or optimize only what the authorized paper experiments require.
- Author identity, citation metadata, and the project license require user confirmation. Preserve applicable third-party notices.
- Do not create commits, push, or publish without explicit authorization.
