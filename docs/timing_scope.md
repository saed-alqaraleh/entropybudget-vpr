# Timing scope and measured service demand

The manuscript's query-service profile measures **stage-summed service demand** for BoQ-DINOv2 and SuperPoint–LightGlue on an NVIDIA A100-SXM4-40GB GPU. On each of two fixed 200-query cohorts (Nordland and Baidu), the policy verifies 80 queries at depth 50 and serves the other 120 at retrieval-only depth 0; uniform comparators use depths 20 and 50. Each dataset uses 20 warm-up queries followed by one measured pass per policy in fixed order.

For every measured query, service time is the sum of: (1) image decoding plus global descriptor extraction; (2) top-100 nearest-neighbor search; and (3) the local path through final scoring. At positive depth, the third stage includes query SuperPoint extraction, gallery local-feature load/transfer, LightGlue matching, MAGSAC geometry estimation, and budget-faithful scoring. Reported per-query means, medians, and p95 values are computed from these stage sums.

Reads from staged local files are included where they occur within timed stages. Offline gallery-descriptor and exact FAISS L2 index preparation, input staging, checkpoint I/O, batch waiting, entropy computation, and workload allocation fall outside the service sum. The retrieval prepass wall time and allocation overhead are reported separately. This paragraph describes the original stage-summed experiment only.

The timing reconstruction reads `profiling/a100/{nordland,baidu}/e2e_raw_query_timings.csv` and verifies all six summary rows. See manuscript Sections 4.5 and 5.10 and Table 9 for the reported, rounded values.

## Direct wall-clock profiles (v1.1.0)

The two additional A100 protocols are separate. The direct individual-request profile (B) times image-to-selected-top1 after the offline cohort calibration; the measured calibration prepass is 11.737892441 s. The simultaneous-submission profile (B2) measures from a common submission instant before any query-dependent processing through completion of each ordered top-100 ranking. The adaptive prepass and assignment, and queueing behind preceding requests, occur within the B2 interval. Uniform policies have no cohort allocation gate. Offline gallery preparation, staging, warm-up and checkpoint I/O are excluded. The final response defines batch completion. Each policy uses the same cohort, order and backend with one uninterrupted pass. The B2 workload is not a staggered-arrival, network latency or sustained-throughput measurement.

See [extended experiments](../extended/README.md) for the three measurement boundaries, raw records, exact recorded configurations and replay commands.
