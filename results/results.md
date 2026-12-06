# PCB-RAG Evaluation Results

**Run Date:** 2026-12-06 17:22:49

## 1. Parser Recall
| Boards | Mean Precision | Mean Recall | Mean F1 |
|---:|---:|---:|---:|
| 20 | 0.995 | 0.9822 | 0.9884 |

## 2. Retrieval Hit@3
| Evaluated Parts | Skipped Parts | Hit@1 | Hit@3 | Misses |
|---:|---:|---:|---:|---|
| 14 | 1 | 1.0 | 1.0 | None |

## 3. Seeded-Fault Test
| Detection Rate | Narrow Trace (VIN_5V) | Missing Decoupling | Missing Flyback | Clean False Alarms |
|---:|---|---|---|---:|
| 0.6667 | True | True | False | 2 |

## 4. End-to-End RAG ON vs OFF
| Mode | Valid / Invalid | Avg Inline `[S#]` | Avg `not determined` | Avg `INFERENCE` | Avg Latency (s) | Numeric Support | Unsupported Rate |
|---|---|---:|---:|---:|---:|---:|---:|
| RAG ON | 3 / 0 | 6.0 | 5.67 | 4.67 | 8.06 | 0.6364 | 0.3636 |
| RAG OFF | 3 / 0 | 0.0 | 8.0 | 3.67 | 3.3 | N/A | N/A |

## 5. YOLO Validation
| Status | mAP50 | mAP50-95 |
|---|---:|---:|
| ok | 0.6008 | 0.3848 |

## Limitations
- Skipped KB parts without matching PDF in `/content/drive/MyDrive/PCB-RAG/kb`: LM358
