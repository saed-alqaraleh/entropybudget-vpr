# Historical stage-summed A100 profile (v1.0.0)

Recorded A100: one repetition per policy and dataset, 200-query fixed subsets, two datasets. The fields conditional_service_ms = fresh global query descriptor + exact top-100 search + query local matching/scoring path (stages timed separately). Gallery index/features and raw selected query image bytes were staged offline. Checkpointed direct_batch_completion_ms is contaminated by Drive pauses. Uninterrupted end-to-end batch time and throughput: NOT_MEASURED. CPU validation scripts are not hardware benchmarks.

This historical scope applies only to these stage-summed records. For the separately measured direct wall-clock profiles, see [extended experiments](../../extended/README.md).
