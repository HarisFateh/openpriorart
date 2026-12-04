# OpenPriorArt research and infrastructure roadmap

## Verified as of 3 December 2026

- DAPFAM exploratory benchmark: 45,336 families, 1,247 queries; best nDCG@100 0.346124.
- EP week 49: 6,697 publication records; 4,987 searchable with English abstract or claims.
- Three document-view indexes and persistent HTTP search verified on Roihu.
- Allas database/index backups verified. Controlled warm-query benchmark passed: multi-view median server latency 71.36 ms on the small EP corpus.
- LUMI allocation verified (100,000 CPU core-hours, 1,000 GPU-hours, 20,000 storage TB-hours); AMD ROCm synthetic accelerator test passed. [Infrastructure report](infrastructure/lumi_smoke.json).

## Next steps

1. Claim passage index built on Roihu (64,471 vectors). Test evidence retrieval and compare against document-level search without overwriting existing indexes.
2. Historical EP and worldwide DOCDB ingestion: obtain authoritative delivery manifests, schema samples and access terms; sequential staging, checksums and restartable processing.
3. LUMI portability: allocation and synthetic GPU test verified. Synthetic Transformer inference passed in two GPU jobs. Two-device synthetic DDP training passed. Next: representative pretrained model inference and real relevance-supervised training. Verify data eligibility before transfer (especially personal data).
4. Research: passage retrieval on benchmark, patent-specific supervised ranking with temporal/family separation, multilingual evaluation, graph retrieval. Keep a held-out evaluation independent of tuning.
5. Product: private research UI and evidence comparison; commercial hosting must use resources permitted for that purpose.

The claim passage index builder and first passage search ran successfully on Roihu; relevance evaluation remains pending. Automated week 49 ingestion and restart skip verified. Explicit multi-feature similarity baseline executed on two queries; qualitative false evidence matches demonstrate need for independent evidence verification. They do not prove claim-level relevance or novelty. No private data or credentials are committed.

DOCDB pilot: first US backfile partition downloaded and outer CRC passed; source reports 22,605 records. Streaming parser and Parquet pilot executed successfully (22,605 publications, 45,208 text rows, 163,380 citation rows, 18.91 s); source coverage counts matched. [Measured report](epo/docdb_pilot_result.json). Field-level validation and cross-authority testing remain pending. Front-file update semantics not implemented.

DOCDB pilot normalized partition backed up to Allas: four files content-verified, zero differences. [Backup report](epo/docdb_pilot_backup.json).

EP week 49 claim passage index and automated normalized weekly partition backed up to Allas: 11 files content-verified, zero differences. Total bucket 34 objects, 718,834,736 bytes. [Backup report](epo/ep_week49_extended_backup.json). Raw archive backup not verified.

Two additional DOCDB partitions (026_C and 001_A) downloaded and outer CRC verified; EPO statistics report 24,605 and 2,223,256 records respectively. [Acquisition report](epo/docdb_extended_acquisition.json). US grant partition normalized successfully (24,605 records); international partition stopped on duplicate publication identity AT13317U8 after at least 225,000 records. [Results](epo/docdb_extended_results.json). Cross-authority validation pending.

DOCDB delivery metadata endpoint identified (product 14, delivery 3436, 170 archives). Metadata manifest builder executed successfully; all three local SHA-1 checks matched publisher metadata. [Verification](epo/docdb_manifest_verification.json). No mass download authorized by this step.

DOCDB collision diagnosed: AT13317U8 has distinct DOCDB IDs and publication dates, with different citation counts. Schema v2 preserves source occurrences and links child tables by record_id. Rebuild all partitions into a separate v2 root; do not combine v1 and v2. Execution validation pending. US grant v1 backup verified (4 files, zero differences). [Diagnostic](epo/docdb_identity_collision.json).

LUMI synthetic BERT inference passed in jobs 24240498 and 24246676 (4490.84 and 4410.93 sequences/s; different warmup counts). [Measured report](infrastructure/lumi_transformer_smoke.json). No real patent inference or training measured.

LUMI large synthetic Transformer scaling: 15/15 finite-output configurations passed, job 24246750. BF16 batch 128 reached 256.23 sequences/s vs FP32 85.46; batch 64 BF16 252.67 sequences/s. [Results](infrastructure/lumi_scaling.json) and [figure](infrastructure/lumi_scaling.svg). No retrieval-quality or real-data throughput measurement.

DOCDB schema v2 international archive 001_A completed, job 3691525: 2,223,256 source records, 2,223,253 distinct publication IDs, 3 repeated occurrences preserved, 2,440,559 text rows, 715,794 citation rows in 1003.57 s. [Measured report](epo/docdb_international_v2.json). Independent relational validation and v2 backup pending; smaller v2 manifests not yet reported.

All three DOCDB schema v2 partitions completed (2,270,466 source records, 2,534,405 text rows, 1,716,639 citation rows). International partition independently validated: unique record IDs, zero orphan children, original collision preserved; Allas backup four matching files. [Validation report](epo/docdb_v2_validation.json). All three v2 backups and both acquisition manifests content-verified (14 files, zero differences). [Backup report](epo/docdb_v2_backup.json). Smaller v2 independent relational validation pending; no canonical deduplication.

Roihu resource snapshot: 21G/250G scratch, reported remaining CPU 59,998 BU, GPU 9,835 BU, storage 29,998 BU. Bounded DOCDB batch acquisition script implemented (max five new archives per invocation, no deletion); network, compute-node Allas connectivity and restart behavior require real execution validation.

Parallel experiments prepared: DAPFAM PaECTER BF16 combined-view encoding with FP32 retrieval comparison, and LUMI two-device synthetic DDP training. Both require execution validation; no patent data transfer to LUMI.

LUMI DDP job 24247341 launched two ranks but failed with unused parameters 69/70, consistent with unused BERT pooler. Pooler disabled; synthetic loss and full parameter synchronization checks strengthened. Retest passed, job 24247366.

PaECTER combined-view BF16 encoding completed on Roihu, job 3692887: 45,336 corpus and 1,247 query embeddings, 570.43 corpus documents/s, 1.503 GiB peak allocated GPU memory. [Encoding results](dapfam/precision_encoding_result.json). Retrieval comparison pending; batch size and precision changed jointly.

LUMI corrected two-device DDP completed ten optimization steps with full parameter maximum difference 0.0 and nonzero embedding updates. [Result](infrastructure/lumi_ddp_result.json) and [loss figure](infrastructure/lumi_ddp_loss.svg). No patent retrieval training or multi-node scaling validated.

PaECTER BF16 retrieval comparison completed, job 3693054: nDCG@100 0.3428222285 versus FP32 0.3428638104; top-100 mean set overlap 0.9952526063. [Full metrics](dapfam/precision_comparison_result.json). BF16 is provisional bulk inference default for this model, pending additional corpus checks; no independent held-out validation.

Pinned PaECTER snapshot downloaded on LUMI (11 files, 2.6G cache). Offline pretrained FP32/BF16 inference and paired-vector comparison script prepared; execution pending. No patent dataset transfer.

LUMI pretrained PaECTER precision test passed, job 24247465: FP32 86.13 sequences/s, BF16 252.23 sequences/s at identical batch 64 and length 512; paired cosine mean 0.99999356. [Results](infrastructure/lumi_paecter_precision.json) and [figure](infrastructure/lumi_paecter_precision.svg). Synthetic text only; real-data eligibility and retrieval evaluation remain pending.

Product strategy formalized: Search, Intelligence and Protection are core product pillars; Vision is a dedicated cross-cutting research module. Shared graph, agents, evidence and data infrastructure support all pillars. [Product strategy and comparative evaluation gates](PRODUCT_STRATEGY.md). Implementation pending; superiority requires matched independent evaluation.

First automated new partition 001_B completed and backed up (1,509,622 records; 108 repeated identifiers; 984.99 s normalization). Total completed 3,780,088 source records. 001_C in progress, batch not yet complete. [Report](epo/docdb_batch_001_B.json). English abstract index builder and bounded EP drawing inventory prepared; execution pending.

DOCDB 001_C completed and backed up; 001_D normalized but zero-citation count caused validator KeyError. Corrected zero-count handling and existing-output validation before backup, added repair-only mode. 770,249 English abstract vectors built; EP image candidate inventory completed. Query script prepared. [Results](epo/docdb_batch_progress_3692817.json). Retest pending.

Large DOCDB exact search passed on 770,249 vectors (job 3694483), sampled normalization and row mapping checks passed. Three warm queries averaged 0.241 s encoding plus search. Qualitative results show application/grant duplication and partial technical feature matches. [Results](epo/docdb_search_3694483.json). Added optional source-family grouping and warm-up; execution pending. No new vectors required.

Large DOCDB abstract index backed up to Allas, 3.152 GiB, three matching files, zero differences via download verification. [Backup report](epo/docdb_index_backup.json). IVF FP16 scalar quantization benchmark prepared against existing exact index; synthetic vector mixtures test ANN fidelity, not relevance. Execution pending.

Vision Qwen2.5-VL-7B pinned snapshot downloaded (15 files; reported Apache 2.0). Local image-to-text-to-DOCDB retrieval baseline prepared with invented diagram, saved image/description/results, optional family grouping. Execution pending; no direct visual similarity or relevance claims.

Vision V1 end-to-end pilot passed (job 3695116): 225 generated tokens in 26.82 s, five distinct DOCDB families retrieved from 770,249 vectors. Four component labels identified but exact feedback connection misinterpreted. [Results](vision/pilot_001.json). Bounded XML/image-reference audit prepared for actual patent drawings; execution pending.

EP XML drawing audit snippet confirms img/file within figure/drawings, distinct abstract/maths/search-report contexts, and root id differs from publication number. Bounded provenance-preserving drawing extraction prepared; execution and text joins pending. [Audit](vision/ep_drawing_reference_audit.json).

EP drawing extraction pilot completed: 58 XML-linked drawings from nine publications across 200 sampled archives; no reported errors. [Results](vision/ep_drawing_extraction_pilot.json). DINOv2 direct visual index and transformed-instance recovery pilot prepared, including publication join and image hash checks. Execution pending; no independent relevance evaluation.

DINOv2 pilot passed: 58 vectors, 768 dimensions, nine publication IDs joined; half-resolution Hit@1 1.0, rotation 10 degrees Hit@1 0.862069; both Hit@5 1.0. [Results](vision/direct_visual_pilot.json). Added extraction offset, streaming image batches, bounded transformation tests and publication-grouped arbitrary-image query CLI. Expanded corpus and query execution pending.

Cross-publication visual query passed (job 3696065): source publication excluded, five distinct publications retrieved, 0.43776 s encoding and 0.00214 s search. [Results](vision/cross_publication_search.json). Local text/metadata inspection helper added; family membership and relevance remain unverified.

Next bounded acquisition batch reported five new partitions completed; final 003_A validated and backed up (1,814,650 records, 1,457,550 English abstract entries, 1,920,701 citations). [Report](epo/docdb_batch_final_003_A.json). Added read-only local manifest inventory; aggregate counts pending. Next: separate PaECTER shard for 003_A and multi-shard retrieval.

10-million source-record milestone exceeded: 11 DOCDB partitions, 14,414,568 source occurrences, 7,263,600 records with abstracts, 6,131,958 English abstract entries, 5,867,010 citations, 5,638,472,306 normalized bytes. [Inventory](epo/docdb_inventory_20261203.json). Global unique publications and independent backup audit not established. Added compatible exact multi-shard search with global family grouping and bounded adaptive candidate depth; execution pending.

Global coverage program defined: complete DOCDB, legal events, full-text sources, patent-specific training and blinded competitive evaluation. [Plan](GLOBAL_COVERAGE_PLAN.md). Added opt-in raw archive backup and remote byte verification; no deletion. Storage and licensing gates remain.
