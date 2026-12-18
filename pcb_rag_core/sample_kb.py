"""Starter KB. Replace with CSV BOM / PDF datasheet ingestion (docs/06_RAG_Design.md).

WARNING: the IPC-A-610 texts below are short starter excerpts for development/demo
only. Validate every section number and criterion against the shop's licensed
IPC-A-610 edition before any production sign-off (see docs/01 §8, docs/09 risks).
"""

SAMPLE_DOCS = [
    {"id": "BOM-SNV2-U4",
     "text": "Designator U4: AMS1117-3.3 LDO Voltage Regulator (SOT-223). Pin 1: GND, Pin 2: VOUT (3.3V rail), Pin 3: VIN (5V USB). Shorting Pin 1 and Pin 2 shorts the 3.3V rail to ground.",
     "metadata": {"doc_type": "bom", "board_id": "SENSOR-NODE-V2", "defect_type": "any", "designator": "U4"}},
    {"id": "BOM-SNV2-R12",
     "text": "Designator R12: 10k pull-up resistor (0603) on I2C SDA line. Missing R12 leaves SDA floating; I2C bus will fail to enumerate sensors.",
     "metadata": {"doc_type": "bom", "board_id": "SENSOR-NODE-V2", "defect_type": "any", "designator": "R12"}},
    {"id": "BOM-SNV2-C22",
     "text": "Designator C22: 100nF decoupling capacitor (0603) at MCU power pin. Missing C22 risks MCU brown-out / EMI failures under load.",
     "metadata": {"doc_type": "bom", "board_id": "SENSOR-NODE-V2", "defect_type": "any", "designator": "C22"}},
    {"id": "IPC-610-BRIDGE",
     "text": "IPC-A-610 Section 5.2.4 (Solder Bridging): Any unintended solder connection across adjacent conductors or pins that violates minimum electrical clearance is a defect (REJECT / REWORK REQUIRED, Class 1/2/3).",
     "metadata": {"doc_type": "ipc_rule", "board_id": "ALL", "defect_type": "solder_bridge", "designator": "ALL"}},
    {"id": "IPC-610-MISSING",
     "text": "IPC-A-610 Section 8.2 (Missing/Unmounted Components): A required component absent from its pads is a defect (REWORK REQUIRED / REJECT) when the circuit function depends on it.",
     "metadata": {"doc_type": "ipc_rule", "board_id": "ALL", "defect_type": "missing_component", "designator": "ALL"}},
    {"id": "IPC-610-SCRATCH",
     "text": "IPC-A-610 Section 6.2 (Conductor Damage / Scratches): A scratch exposing or severing copper conductor, or reducing clearance to minimum, is a defect (REJECT). Superficial solder-mask-only marks with no conductor damage may be ACCEPTABLE_WITH_MONITORING.",
     "metadata": {"doc_type": "ipc_rule", "board_id": "ALL", "defect_type": "hairline_scratch", "designator": "ALL"}},
    {"id": "LOG-SNV2-019",
     "text": "Recurring solder bridges between Pin 1 and Pin 2 of U4 on SENSOR-NODE-V2 traced to solder paste buildup on stencil aperture. Rework: apply no-clean tacky flux, wick excess with 2.0mm copper braid at 330C, clean with IPA, verify >10k ohm between 3.3V and GND before powering.",
     "metadata": {"doc_type": "repair_log", "board_id": "SENSOR-NODE-V2", "defect_type": "solder_bridge", "designator": "U4"}},
    {"id": "LOG-SNV2-027",
     "text": "Missing R12 on SENSOR-NODE-V2 after placement: feeder reel empty mid-run. Rework: place 10k 0603, reflow, verify pull-up continuity on SDA, run I2C enumeration test. Line alert: check feeder before batch start.",
     "metadata": {"doc_type": "repair_log", "board_id": "SENSOR-NODE-V2", "defect_type": "missing_component", "designator": "R12"}},
    {"id": "CORR-SNV2-001",
     "text": "Inspector-learned correction rule: edge-of-board hairline marks on SENSOR-NODE-V2 with no copper exposure have repeatedly passed after conformal coat. Apply only within the IPC-610-SCRATCH superficial branch — any conductor exposure still rejects.",
     "metadata": {"doc_type": "correction", "board_id": "SENSOR-NODE-V2", "defect_type": "hairline_scratch", "designator": "ANY"}},
    {"id": "LOG-SNV2-031",
     "text": "Hairline scratches on SENSOR-NODE-V2 sensor zone traced to unprotected board handling / metal tweezers. Rework: inspect under magnification; if copper severed, reject/scrap per IPC-610 6.2; else clean, conformal-coat area, add handling gloves + tray fixtures.",
     "metadata": {"doc_type": "repair_log", "board_id": "SENSOR-NODE-V2", "defect_type": "hairline_scratch", "designator": "ANY"}},
]
