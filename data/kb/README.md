# Knowledge-base datasheets

The 15 manufacturer datasheets indexed by the system are **not committed** (they belong to their manufacturers). Download them from each manufacturer's website (the source URL of every part is in `../kb_components.json`) or from the shared Drive folder, and place them in this folder (`PCB_RAG_KB_DIR`).

| Part | Type | Expected file name |
|---|---|---|
| AMS1117 | Linear regulator | `AMS1117 pdf.pdf` |
| L7805 | Linear regulator (the file is the TI LM340/LM7805 datasheet) | `lm7805.pdf` |
| LM2596 | Buck regulator | `lm2596.pdf` |
| TPS5430 | Buck converter | `tps5430.pdf` |
| L293D | Motor driver | `DS_l293d.pdf` |
| L298N | Dual H-bridge driver | `DS_l298.pdf` |
| ULN2003A | Darlington array | `uln2003a.pdf` |
| TB6612FNG | Motor driver | `TB6612FNG.pdf` |
| 2N7002 | N-channel MOSFET | `2N7002.pdf` |
| AO3401A | P-channel MOSFET | `AO3401A.pdf` |
| IRF540N | N-channel power MOSFET | `IRF540N.pdf` |
| IR2110 | Half-bridge gate driver | `infineon-ir2110.pdf` |
| 1N5822 | Schottky diode | `1N5822.pdf` |
| 1N4007 | Rectifier diode | `1n4007.pdf` |
| LM358 | Dual op-amp | `LM358-D.PDF` |

Build the index after placing the files:

```python
import kb_build
from pathlib import Path
BASE = Path("/content/drive/MyDrive/PCB-RAG")
kb_build.build_knowledge_base(kb_dir=BASE / "kb", chroma_dir=BASE / "chroma_db", reset=True)
```

Expected result: 15 files indexed, 789 chunks.
