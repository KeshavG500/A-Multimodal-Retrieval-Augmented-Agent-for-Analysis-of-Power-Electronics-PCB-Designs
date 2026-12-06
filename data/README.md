# Data

Large or copyrighted files are not stored in this repository. Download them from the shared Drive folder (link in the main README) and place them as shown.

```
PCB-RAG/                       # your Drive folder, also PCB_RAG_BASE_DIR
├── kb/                        # the 15 datasheet PDFs (see kb/README.md)
├── chroma_db/                 # built by kb_build.build_knowledge_base(...)
├── data/
│   ├── subset.json            # 80 boards from the Open Schematics dataset
│   ├── kb_components.json     # 15 part records (committed here)
│   └── pcb_components/        # YOLO dataset (images + labels + data.yaml)
└── models/best.pt             # fine-tuned YOLO11n weights (also committed here)
```

| File | Source |
|---|---|
| `subset.json` | Hugging Face dataset `bshada/open-schematics` (first 80 boards with schematic and PCB text) |
| `pcb_components/` | Roboflow Universe PCB component dataset, 21 classes (add the dataset URL and licence) |
| `kb_components.json` | Hand-curated from the manufacturer datasheets: part number, category, key specs, absolute maximum ratings, package, typical applications, source URL |

## `kb_components.json` fields

`part_number`, `category`, `manufacturer`, `key_specs`, `absolute_max`, `package`, `typical_applications`, `source_url`.
