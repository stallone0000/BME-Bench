#!/usr/bin/env python3
"""Subagent 4 — Wave 2 Gap-Fill Harvester (GitHub Search + Crossref + Unpaywall + arXiv HTML).

100% focused on the 4 lagging IEEE EMBC 2025 themes:
  - T06_CPS  (Cardiopulmonary Systems & Physiology-based Engineering)
  - T09_BRB  (Robotics, Biomechanics, Assistive & Augmentative Technologies)
  - T10_TDST (Therapeutic & Diagnostic Technologies)
  - T08_BSWS (Wearable Biomedical Sensors, Ubiquitous Computing, and HMI)

Zero OpenAlex calls (quota exhausted) and zero export.arxiv.org API calls (reserved for Subagent 2).
Uses:
  - Paced GitHub Repository Search API (with pagination & X-RateLimit-Remaining/Reset)
  - Raw GitHub README inspection (no API quota)
  - Crossref Polite API (DOI & exact-title -> authoritative 2025/2026 venue + year + DOI)
  - Unpaywall API (DOI -> oa_locations[].url_for_pdf across arXiv, IOP, ResearchSquare, institutional repos)
  - bioRxiv / medRxiv published-DOI API
  - Direct https://arxiv.org/abs/<id> HTML metadata + direct IOPscience / PMLR / CVF / repo-local PDFs
  - core.verify_and_store_seed(cand, "wave2_gapfill_gh", ...)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import html
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, "/data/shared/benchmarks/bme-bench/scripts")
import bme_harvest_core as core

LOG_PATH = core.LOGS_DIR / "worker_wave2_gapfill_gh.log"
SUMMARY_PATH = core.LOGS_DIR / "worker_wave2_gapfill_gh_summary.json"
POLITE_EMAIL = "bmebench@example.org"
CR_HEADERS = {"User-Agent": f"BME-Bench-Wave2/1.0 (mailto:{POLITE_EMAIL})"}

# ---------------------------------------------------------------------------
# 1. 88 Laser-Targeted Wave-2 GitHub Search Queries for the 4 Lagging Themes
#    Tuple format: (hint_theme, query_core, per_page, page_num)
#    Rules: NO parentheses, NO broken mixed AND+OR; fork:false archived:false size:5..250000 appended.
# ---------------------------------------------------------------------------
WAVE2_QUERIES: list[tuple[str, str, int, int]] = [
    # ==================== T06_CPS (25 queries) ====================
    ("T06_CPS", 'hemodynamics 2025 in:readme,description pushed:>=2025-01-01', 100, 2),
    ("T06_CPS", 'hemodynamics 2026 in:readme,description pushed:>=2025-10-01', 100, 1),
    ("T06_CPS", '"blood flow" simulation 2025 in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T06_CPS", '"wall shear stress" 2025 in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T06_CPS", 'aneurysm CFD 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", 'aorta CFD 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", 'coronary hemodynamic 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", 'SimVascular 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", 'openCARP 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", '"cardiac digital twin" 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", 'cardiac mechanics 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", '"atrial fibrillation" simulation 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", 'ventricular arrhythmia 2025 arxiv in:readme,description created:>=2024-06-01', 80, 1),
    ("T06_CPS", 'ECGI electrophysiology 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", 'echocardiography "MICCAI 2025" in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", 'cardiac "MICCAI 2025" in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T06_CPS", 'cardiac "MICCAI 2026" in:readme,description pushed:>=2025-10-01', 80, 1),
    ("T06_CPS", 'vascular "MICCAI 2025" in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", 'aorta "MICCAI 2025" in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", 'cardiovascular "CMAME" 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", '"Annals of Biomedical Engineering" 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", '"respiratory mechanics" 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", 'pulmonary airflow 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", 'spirometry 2025 arxiv in:readme,description created:>=2024-06-01', 80, 1),
    ("T06_CPS", 'cardiovascular "IEEE TBME" 2025 in:readme,description pushed:>=2025-01-01', 80, 1),

    # ==================== T09_BRB (26 queries) ====================
    ("T09_BRB", '"ICRA 2025" surgery in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T09_BRB", '"ICRA 2025" needle in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T09_BRB", '"ICRA 2025" endoscopy in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T09_BRB", '"ICRA 2025" laparoscopy in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T09_BRB", '"ICRA 2025" suturing in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T09_BRB", '"ICRA 2025" rehabilitation in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T09_BRB", '"ICRA 2025" prosthesis in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T09_BRB", '"ICRA 2025" medical in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T09_BRB", '"ICRA 2026" medical in:readme,description pushed:>=2025-10-01', 80, 1),
    ("T09_BRB", '"ICRA 2026" exoskeleton in:readme,description pushed:>=2025-10-01', 80, 1),
    ("T09_BRB", '"IROS 2025" surgery in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T09_BRB", '"IROS 2025" rehabilitation in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T09_BRB", '"IROS 2025" medical in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T09_BRB", '"IROS 2026" surgical in:readme,description pushed:>=2025-10-01', 80, 1),
    ("T09_BRB", '"RSS 2025" surgical in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T09_BRB", '"CoRL 2025" surgical in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T09_BRB", '"Science Robotics" 2025 in:readme,description pushed:>=2025-01-01', 100, 2),
    ("T09_BRB", '"Science Robotics" 2026 in:readme,description pushed:>=2025-10-01', 100, 1),
    ("T09_BRB", '"IEEE T-RO" 2026 in:readme,description pushed:>=2025-10-01', 80, 1),
    ("T09_BRB", '"IJRR" 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T09_BRB", '"da Vinci" surgical 2025 arxiv in:readme,description created:>=2024-06-01', 80, 1),
    ("T09_BRB", '"concentric tube" 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T09_BRB", '"needle steering" 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T09_BRB", 'OpenSim 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T09_BRB", '"soft tissue" biomechanics 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T09_BRB", 'prosthesis control 2025 arxiv in:readme,description created:>=2024-06-01', 80, 1),

    # ==================== T10_TDST (20 queries) ====================
    ("T10_TDST", '"Medical Physics" 2025 in:readme,description pushed:>=2025-01-01', 100, 2),
    ("T10_TDST", '"Medical Physics" 2025 in:readme,description pushed:>=2025-01-01', 100, 3),
    ("T10_TDST", '"Medical Physics" 2026 in:readme,description pushed:>=2025-10-01', 100, 2),
    ("T10_TDST", '"Physics in Medicine" 2025 in:readme,description pushed:>=2025-01-01', 100, 2),
    ("T10_TDST", '"Physics in Medicine" 2026 in:readme,description pushed:>=2025-10-01', 100, 2),
    ("T10_TDST", 'radiotherapy 2026 arxiv in:readme,description pushed:>=2025-06-01', 100, 1),
    ("T10_TDST", '"treatment planning" radiotherapy 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T10_TDST", '"dose optimization" radiotherapy 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T10_TDST", 'VMAT radiotherapy 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T10_TDST", 'brachytherapy 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T10_TDST", '"fluence map" 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T10_TDST", '"artificial pancreas" 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T10_TDST", '"type 1 diabetes" glucose 2025 arxiv in:readme,description created:>=2024-06-01', 80, 1),
    ("T10_TDST", '"insulin delivery" 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T10_TDST", 'anesthesia propofol 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T10_TDST", 'HIFU ultrasound 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T10_TDST", '"focused ultrasound" 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T10_TDST", '"thermal ablation" 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T10_TDST", '"Nature Biomedical Engineering" 2025 in:readme,description pushed:>=2025-01-01', 100, 2),
    ("T10_TDST", '"Science Translational Medicine" 2025 in:readme,description pushed:>=2025-01-01', 100, 1),

    # ==================== T08_BSWS (17 queries) ====================
    ("T08_BSWS", '"IMWUT" 2025 in:readme,description pushed:>=2025-01-01', 100, 2),
    ("T08_BSWS", '"MobiCom 2026" in:readme,description pushed:>=2025-10-01', 80, 1),
    ("T08_BSWS", '"SenSys 2026" in:readme,description pushed:>=2025-10-01', 80, 1),
    ("T08_BSWS", '"UbiComp 2026" in:readme,description pushed:>=2025-10-01', 80, 1),
    ("T08_BSWS", '"IEEE TMC" 2025 in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T08_BSWS", '"Transactions on Mobile Computing" 2025 in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T08_BSWS", '"Transactions on Mobile Computing" 2026 in:readme,description pushed:>=2025-10-01', 80, 1),
    ("T08_BSWS", 'earable 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T08_BSWS", 'smartwatch health 2025 arxiv in:readme,description created:>=2024-06-01', 80, 1),
    ("T08_BSWS", '"cuffless" "blood pressure" 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T08_BSWS", '"sleep staging" 2025 arxiv in:readme,description created:>=2024-06-01', 80, 1),
    ("T08_BSWS", 'mmWave vital 2025 arxiv in:readme,description created:>=2024-06-01', 80, 1),
    ("T08_BSWS", 'acoustic breathing 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T08_BSWS", 'wearable sensor health 2025 arxiv in:readme,description created:>=2024-06-01', 80, 1),
    ("T08_BSWS", 'wearable PPG 2026 arxiv in:readme,description pushed:>=2025-06-01', 80, 1),
    ("T08_BSWS", 'sEMG gesture 2025 arxiv in:readme,description created:>=2024-06-01', 80, 1),
    ("T08_BSWS", '"rPPG" 2026 arxiv in:readme,description pushed:>=2025-06-01', 80, 1),
]

# Wave-2B: Direct DOI-Prefix + Space-free Tag + Project-Page/CITATION.cff Powered Gap-Fill (60 queries)
WAVE2B_QUERIES: list[tuple[str, str, int, int]] = [
    # --- A. Direct DOI-Prefix Queries (18 queries — guaranteed journal DOIs!) ---
    ("T10_TDST", '"10.1088/1361-6560" in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T10_TDST", '"10.1088/1361-6560" in:readme,description pushed:>=2025-01-01', 100, 2),
    ("T10_TDST", '"10.1002/mp." in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T10_TDST", '"10.1002/mp." in:readme,description pushed:>=2025-01-01', 100, 2),
    ("T06_CPS", '"10.1007/s10439" in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T09_BRB", '"10.1007/s10237" in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T09_BRB", '"10.1016/j.jbiomech" in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T06_CPS", '"10.1016/j.cma" in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T09_BRB", '"10.1126/scirobotics" in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T09_BRB", '"10.1109/TRO" in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T09_BRB", '"10.1109/TMRB" in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T09_BRB", '"10.1177/02783649" in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T08_BSWS", '"10.1109/TMC" in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T01_BSP", '"10.1109/TBME" in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T07_NRE", '"10.1109/TNSRE" in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T07_NRE", '"10.1088/1741-2552" in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T10_TDST", '"10.1038/s41551" in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T10_TDST", '"10.1126/scitranslmed" in:readme,description pushed:>=2025-01-01', 100, 1),

    # --- B. T09_BRB Robotics & Biomechanics (space-free tags + project-page powered) ---
    ("T09_BRB", '"ICRA2025" surgical in:readme,description', 80, 1),
    ("T09_BRB", '"ICRA25" surgical in:readme,description', 80, 1),
    ("T09_BRB", '"IROS2025" surgical in:readme,description', 80, 1),
    ("T09_BRB", '"ICRA 2025" robot surgical in:readme,description', 80, 1),
    ("T09_BRB", '"ICRA 2025" prosthetic in:readme,description', 80, 1),
    ("T09_BRB", '"ICRA 2025" wearable in:readme,description', 80, 1),
    ("T09_BRB", '"ICRA 2025" gait in:readme,description', 80, 1),
    ("T09_BRB", '"IROS 2025" prosthetic in:readme,description', 80, 1),
    ("T09_BRB", '"IROS 2025" catheter in:readme,description', 80, 1),
    ("T09_BRB", '"exoskeleton" "TNSRE" in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T09_BRB", '"prosthesis" "TNSRE" in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T09_BRB", '"soft tissue" "MICCAI 2025" in:readme,description', 80, 1),

    # --- C. T06_CPS Cardiopulmonary CFD / Cardiac EP / Physiology Modeling ---
    ("T06_CPS", 'hemodynamics arxiv in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T06_CPS", '"blood flow" arxiv in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T06_CPS", 'cardiac CFD arxiv in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", 'electrophysiology cardiac arxiv in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", 'arrhythmia simulation arxiv in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", 'aorta hemodynamic arxiv in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", '"fractional flow reserve" in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", 'cardiac FEM in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", 'vascular CFD in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", 'pulmonary simulation in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", 'ventilator lung in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T06_CPS", 'myocardium simulation in:readme,description pushed:>=2025-01-01', 80, 1),

    # --- D. T08_BSWS Wearables, Contactless Vital Signs, IMWUT/MobiCom/SenSys ---
    ("T08_BSWS", '"IMWUT" PPG in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T08_BSWS", '"IMWUT" health in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T08_BSWS", '"IMWUT" wearable in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T08_BSWS", '"IMWUT" IMU in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T08_BSWS", '"MobiCom" vital in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T08_BSWS", '"MobiCom" health in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T08_BSWS", '"SenSys" wearable in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T08_BSWS", '"MobiSys" health in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T08_BSWS", 'contactless "heart rate" 2025 arxiv in:readme,description created:>=2024-06-01', 80, 1),
    ("T08_BSWS", 'mmWave respiration 2025 in:readme,description pushed:>=2025-01-01', 80, 1),

    # --- E. T10_TDST Radiotherapy, Closed-Loop Therapy, Ablation, PK/PD ---
    ("T10_TDST", 'radiotherapy dose 2025 in:readme,description pushed:>=2025-01-01', 100, 1),
    ("T10_TDST", 'radiotherapy dose 2026 in:readme,description pushed:>=2025-10-01', 100, 1),
    ("T10_TDST", '"dose optimization" 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T10_TDST", '"closed-loop" glucose in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T10_TDST", 'insulin MPC in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T10_TDST", 'pharmacokinetic 2025 in:readme,description pushed:>=2025-01-01', 80, 1),
    ("T10_TDST", 'brachytherapy 2026 in:readme,description pushed:>=2025-10-01', 80, 1),
    ("T10_TDST", '"focused ultrasound" simulation in:readme,description pushed:>=2025-01-01', 80, 1),
]

# ---------------------------------------------------------------------------
# 2. Full Canonical Venue Registry (incl. AAAI, ACM MM, IEEE TPAMI, IEEE TIP, IEEE TMC)
# ---------------------------------------------------------------------------
EXACT_VENUE_MAP: dict[str, str] = {
    "nature": "Nature",
    "science": "Science",
    "cell": "Cell",
    "nature biomedical engineering": "Nature Biomedical Engineering",
    "nat biomed eng": "Nature Biomedical Engineering",
    "nature methods": "Nature Methods",
    "nat methods": "Nature Methods",
    "nature biotechnology": "Nature Biotechnology",
    "nat biotechnol": "Nature Biotechnology",
    "nature machine intelligence": "Nature Machine Intelligence",
    "nat mach intell": "Nature Machine Intelligence",
    "nature computational science": "Nature Computational Science",
    "nat comput sci": "Nature Computational Science",
    "nature photonics": "Nature Photonics",
    "nat photonics": "Nature Photonics",
    "nature medicine": "Nature Medicine",
    "nat med": "Nature Medicine",
    "science robotics": "Science Robotics",
    "sci robot": "Science Robotics",
    "science translational medicine": "Science Translational Medicine",
    "sci transl med": "Science Translational Medicine",
    "nature communications": "Nature Communications",
    "nat commun": "Nature Communications",
    "science advances": "Science Advances",
    "sci adv": "Science Advances",
    "proceedings of the national academy of sciences": "PNAS",
    "proceedings of the national academy of sciences of the united states of america": "PNAS",
    "pnas": "PNAS",
    "ieee transactions on medical imaging": "IEEE TMI",
    "ieee tmi": "IEEE TMI",
    "medical image analysis": "Medical Image Analysis",
    "magnetic resonance in medicine": "Magnetic Resonance in Medicine",
    "miccai": "MICCAI",
    "ipmi": "IPMI",
    "midl": "MIDL",
    "isbi": "ISBI",
    "optica": "Optica",
    "light science applications": "Light: Science & Applications",
    "light: science & applications": "Light: Science & Applications",
    "light science & applications": "Light: Science & Applications",
    "biomedical optics express": "Biomedical Optics Express",
    "ieee transactions on biomedical engineering": "IEEE TBME",
    "ieee tbme": "IEEE TBME",
    "ieee transactions on neural systems and rehabilitation engineering": "IEEE TNSRE",
    "ieee tnsre": "IEEE TNSRE",
    "ieee journal of biomedical and health informatics": "IEEE JBHI",
    "ieee jbhi": "IEEE JBHI",
    "journal of neural engineering": "Journal of Neural Engineering",
    "journal of the american medical informatics association": "JAMIA",
    "jamia": "JAMIA",
    "npj digital medicine": "npj Digital Medicine",
    "computer methods in applied mechanics and engineering": "CMAME",
    "cmame": "CMAME",
    "biomechanics and modeling in mechanobiology": "Biomechanics and Modeling in Mechanobiology",
    "journal of biomechanics": "Journal of Biomechanics",
    "medical physics": "Medical Physics",
    "physics in medicine and biology": "Physics in Medicine & Biology",
    "physics in medicine & biology": "Physics in Medicine & Biology",
    "annals of biomedical engineering": "Annals of Biomedical Engineering",
    "ieee transactions on robotics": "IEEE T-RO",
    "the international journal of robotics research": "IJRR",
    "international journal of robotics research": "IJRR",
    "ieee transactions on medical robotics and bionics": "IEEE TMRB",
    "robotics science and systems": "RSS",
    "bioinformatics": "Bioinformatics",
    "genome research": "Genome Research",
    "cell systems": "Cell Systems",
    "nucleic acids research": "Nucleic Acids Research",
    "ieee acm transactions on computational biology and bioinformatics": "IEEE/ACM TCBB",
    "ieee/acm transactions on computational biology and bioinformatics": "IEEE/ACM TCBB",
    "proceedings of the acm on interactive mobile wearable and ubiquitous technologies": "UbiComp/IMWUT",
    "proceedings of the acm on interactive, mobile, wearable and ubiquitous technologies": "UbiComp/IMWUT",
    "advances in neural information processing systems": "NeurIPS",
    "international conference on machine learning": "ICML",
    "international conference on learning representations": "ICLR",
    "ieee cvf conference on computer vision and pattern recognition": "CVPR",
    "ieee/cvf conference on computer vision and pattern recognition": "CVPR",
    "ieee cvf international conference on computer vision": "ICCV",
    "ieee/cvf international conference on computer vision": "ICCV",
    "proceedings of the aaai conference on artificial intelligence": "AAAI",
    "aaai conference on artificial intelligence": "AAAI",
    "aaai": "AAAI",
    "acm international conference on multimedia": "ACM MM",
    "acm mm": "ACM MM",
    "acm transactions on graphics": "SIGGRAPH",
    "ieee transactions on pattern analysis and machine intelligence": "IEEE TPAMI",
    "ieee tpami": "IEEE TPAMI",
    "ieee transactions on image processing": "IEEE TIP",
    "ieee tip": "IEEE TIP",
    "ieee transactions on mobile computing": "IEEE TMC",
    "ieee tmc": "IEEE TMC",
}

SUBSTRING_VENUE_MAP: list[tuple[re.Pattern, str]] = [
    (re.compile(r"medical image computing and computer[- ]assisted intervention|\bmiccai\b", re.I), "MICCAI"),
    (re.compile(r"information processing in medical imaging|\bipmi\b", re.I), "IPMI"),
    (re.compile(r"medical imaging with deep learning|\bmidl\b", re.I), "MIDL"),
    (re.compile(r"international symposium on biomedical imaging|\bisbi\b", re.I), "ISBI"),
    (re.compile(r"international conference on robotics and automation|\bicra\b", re.I), "ICRA"),
    (re.compile(r"intelligent robots and systems|\biros\b", re.I), "IROS"),
    (re.compile(r"conference on robot learning|\bcorl\b", re.I), "CoRL"),
    (re.compile(r"robotics:\s*science and systems", re.I), "RSS"),
    (re.compile(r"intelligent systems for molecular biology|\bismb\b", re.I), "ISMB"),
    (re.compile(r"research in computational molecular biology|\brecomb\b", re.I), "RECOMB"),
    (re.compile(r"neural information processing systems|\bneurips\b", re.I), "NeurIPS"),
    (re.compile(r"international conference on machine learning|\bicml\b", re.I), "ICML"),
    (re.compile(r"international conference on learning representations|\biclr\b", re.I), "ICLR"),
    (re.compile(r"computer vision and pattern recognition|\bcvpr\b", re.I), "CVPR"),
    (re.compile(r"international conference on computer vision|\biccv\b", re.I), "ICCV"),
    (re.compile(r"aaai conference on artificial intelligence|\baaai\b", re.I), "AAAI"),
    (re.compile(r"acm international conference on multimedia|\bacm\s*mm\b", re.I), "ACM MM"),
    (re.compile(r"\bsiggraph\b", re.I), "SIGGRAPH"),
    (re.compile(r"transactions on pattern analysis and machine intelligence|\btpami\b", re.I), "IEEE TPAMI"),
    (re.compile(r"ieee transactions on image processing", re.I), "IEEE TIP"),
    (re.compile(r"ieee transactions on mobile computing", re.I), "IEEE TMC"),
    (re.compile(r"mobile computing and networking|\bmobicom\b", re.I), "MobiCom"),
    (re.compile(r"mobile systems, applications, and services|\bmobisys\b", re.I), "MobiSys"),
    (re.compile(r"embedded networked sensor systems|\bsensys\b", re.I), "SenSys"),
    (re.compile(r"interactive,\s*mobile,\s*wearable and ubiquitous|\bimwut\b|\bubicomp\b", re.I), "UbiComp/IMWUT"),
    (re.compile(r"\basplos\b", re.I), "ASPLOS"),
    (re.compile(r"\bppopp\b", re.I), "PPoPP"),
    (re.compile(r"\bosdi\b", re.I), "OSDI"),
    (re.compile(r"\bsosp\b", re.I), "SOSP"),
]

DOI_PREFIX_TO_VENUE: list[tuple[str, str]] = [
    ("10.1038/s41551", "Nature Biomedical Engineering"),
    ("10.1038/s41592", "Nature Methods"),
    ("10.1038/s41587", "Nature Biotechnology"),
    ("10.1038/s42256", "Nature Machine Intelligence"),
    ("10.1038/s43588", "Nature Computational Science"),
    ("10.1038/s41566", "Nature Photonics"),
    ("10.1038/s41591", "Nature Medicine"),
    ("10.1038/s41467", "Nature Communications"),
    ("10.1038/s41746", "npj Digital Medicine"),
    ("10.1038/s41377", "Light: Science & Applications"),
    ("10.1038/s41586", "Nature"),
    ("10.1126/scirobotics", "Science Robotics"),
    ("10.1126/scitranslmed", "Science Translational Medicine"),
    ("10.1126/sciadv", "Science Advances"),
    ("10.1126/science.", "Science"),
    ("10.1073/pnas.", "PNAS"),
    ("10.1109/tmi.", "IEEE TMI"),
    ("10.1109/tbme.", "IEEE TBME"),
    ("10.1109/tnsre.", "IEEE TNSRE"),
    ("10.1109/jbhi.", "IEEE JBHI"),
    ("10.1109/tro.", "IEEE T-RO"),
    ("10.1109/tmrb.", "IEEE TMRB"),
    ("10.1109/tcbb.", "IEEE/ACM TCBB"),
    ("10.1109/tpami.", "IEEE TPAMI"),
    ("10.1109/tip.", "IEEE TIP"),
    ("10.1109/tmc.", "IEEE TMC"),
    ("10.1016/j.media.", "Medical Image Analysis"),
    ("10.1016/j.cma.", "CMAME"),
    ("10.1016/j.jbiomech.", "Journal of Biomechanics"),
    ("10.1016/j.cels.", "Cell Systems"),
    ("10.1016/j.cell.", "Cell"),
    ("10.1002/mrm.", "Magnetic Resonance in Medicine"),
    ("10.1002/mp.", "Medical Physics"),
    ("10.1088/1741-2552", "Journal of Neural Engineering"),
    ("10.1088/1361-6560", "Physics in Medicine & Biology"),
    ("10.1007/s10439", "Annals of Biomedical Engineering"),
    ("10.1007/s10237", "Biomechanics and Modeling in Mechanobiology"),
    ("10.1364/boe.", "Biomedical Optics Express"),
    ("10.1364/optica.", "Optica"),
    ("10.1093/bioinformatics/", "Bioinformatics"),
    ("10.1093/jamia/", "JAMIA"),
    ("10.1093/nar/", "Nucleic Acids Research"),
    ("10.1101/gr.", "Genome Research"),
    ("10.1177/02783649", "IJRR"),
    ("10.1609/aaai.", "AAAI"),
]

UNAMBIGUOUS_VENUE_PATTERNS: list[tuple[str, str]] = [
    ("Nature Biomedical Engineering", r"(?:Nature\s+Biomedical\s+Engineering|Nat\.?\s+Biomed\.?\s+Eng\.?)"),
    ("Nature Methods", r"(?:Nature\s+Methods|Nat\.?\s+Methods)"),
    ("Nature Biotechnology", r"(?:Nature\s+Biotechnology|Nat\.?\s+Biotechnol\.?)"),
    ("Nature Machine Intelligence", r"(?:Nature\s+Machine\s+Intelligence|Nat\.?\s+Mach\.?\s+Intell\.?)"),
    ("Nature Computational Science", r"(?:Nature\s+Computational\s+Science|Nat\.?\s+Comput\.?\s+Sci\.?)"),
    ("Nature Photonics", r"(?:Nature\s+Photonics|Nat\.?\s+Photonics)"),
    ("Nature Medicine", r"(?:Nature\s+Medicine|Nat\.?\s+Med\.?)"),
    ("Nature Communications", r"(?:Nature\s+Communications|Nat\.?\s+Commun\.?)"),
    ("Science Robotics", r"(?:Science\s+Robotics|Sci\.?\s+Robot\.?)"),
    ("Science Translational Medicine", r"(?:Science\s+Translational\s+Medicine|Sci\.?\s+Transl\.?\s+Med\.?)"),
    ("Science Advances", r"(?:Science\s+Advances|Sci\.?\s+Adv\.?)"),
    ("PNAS", r"(?:\bPNAS\b|Proceedings\s+of\s+the\s+National\s+Academy\s+of\s+Sciences)"),
    ("IEEE TMI", r"(?:IEEE\s+Transactions\s+on\s+Medical\s+Imaging|IEEE\s+Trans\.?\s+Med\.?\s+Imaging|IEEE\s+TMI|\bTMI\b)"),
    ("IEEE TBME", r"(?:IEEE\s+Transactions\s+on\s+Biomedical\s+Engineering|IEEE\s+Trans\.?\s+Biomed\.?\s+Eng\.?|IEEE\s+TBME|\bTBME\b)"),
    ("IEEE TNSRE", r"(?:IEEE\s+Transactions\s+on\s+Neural\s+Systems\s+and\s+Rehabilitation\s+Engineering|IEEE\s+TNSRE|\bTNSRE\b)"),
    ("IEEE JBHI", r"(?:IEEE\s+Journal\s+of\s+Biomedical\s+and\s+Health\s+Informatics|IEEE\s+JBHI|\bJBHI\b)"),
    ("IEEE TMRB", r"(?:IEEE\s+Transactions\s+on\s+Medical\s+Robotics\s+and\s+Bionics|IEEE\s+TMRB|\bTMRB\b)"),
    ("IEEE T-RO", r"(?:IEEE\s+Transactions\s+on\s+Robotics|IEEE\s+T-RO|\bT-RO\b)"),
    ("IEEE TPAMI", r"(?:IEEE\s+Transactions\s+on\s+Pattern\s+Analysis\s+and\s+Machine\s+Intelligence|IEEE\s+TPAMI|\bTPAMI\b)"),
    ("IEEE TIP", r"(?:IEEE\s+Transactions\s+on\s+Image\s+Processing|IEEE\s+TIP)"),
    ("IEEE TMC", r"(?:IEEE\s+Transactions\s+on\s+Mobile\s+Computing|IEEE\s+TMC)"),
    ("IEEE/ACM TCBB", r"(?:Transactions\s+on\s+Computational\s+Biology\s+and\s+Bioinformatics|\bTCBB\b)"),
    ("Medical Image Analysis", r"(?:Medical\s+Image\s+Analysis|Med\.?\s+Image\s+Anal\.?)"),
    ("Magnetic Resonance in Medicine", r"(?:Magnetic\s+Resonance\s+in\s+Medicine|Magn\.?\s+Reson\.?\s+Med\.?)"),
    ("MICCAI", r"(?:\bMICCAI\b|Medical\s+Image\s+Computing\s+and\s+Computer[- ]Assisted\s+Intervention)"),
    ("IPMI", r"(?:\bIPMI\b|Information\s+Processing\s+in\s+Medical\s+Imaging)"),
    ("MIDL", r"(?:\bMIDL\b|Medical\s+Imaging\s+with\s+Deep\s+Learning)"),
    ("ISBI", r"(?:\bISBI\b|International\s+Symposium\s+on\s+Biomedical\s+Imaging)"),
    ("Light: Science & Applications", r"(?:Light:\s*Science\s*&\s*Applications|Light\s+Sci\.?\s+Appl\.?)"),
    ("Biomedical Optics Express", r"(?:Biomedical\s+Optics\s+Express|Biomed\.?\s+Opt\.?\s+Express)"),
    ("Journal of Neural Engineering", r"(?:Journal\s+of\s+Neural\s+Engineering|J\.?\s+Neural\s+Eng\.?)"),
    ("JAMIA", r"(?:\bJAMIA\b|Journal\s+of\s+the\s+American\s+Medical\s+Informatics\s+Association)"),
    ("npj Digital Medicine", r"(?:npj\s+Digital\s+Medicine|npj\s+Digit\.?\s+Med\.?)"),
    ("CMAME", r"(?:Computer\s+Methods\s+in\s+Applied\s+Mechanics\s+and\s+Engineering|\bCMAME\b)"),
    ("Biomechanics and Modeling in Mechanobiology", r"(?:Biomechanics\s+and\s+Modeling\s+in\s+Mechanobiology)"),
    ("Journal of Biomechanics", r"(?:Journal\s+of\s+Biomechanics)"),
    ("Medical Physics", r"(?:Medical\s+Physics)"),
    ("Physics in Medicine & Biology", r"(?:Physics\s+in\s+Medicine\s*(?:&|and)\s*Biology|Phys\.?\s+Med\.?\s+Biol\.?)"),
    ("Annals of Biomedical Engineering", r"(?:Annals\s+of\s+Biomedical\s+Engineering|Ann\.?\s+Biomed\.?\s+Eng\.?)"),
    ("IJRR", r"(?:\bIJRR\b|International\s+Journal\s+of\s+Robotics\s+Research)"),
    ("RSS", r"(?:Robotics:\s*Science\s+and\s+Systems|\bRSS\b)"),
    ("ICRA", r"(?:\bICRA\b|International\s+Conference\s+on\s+Robotics\s+and\s+Automation)"),
    ("IROS", r"(?:\bIROS\b|Intelligent\s+Robots\s+and\s+Systems)"),
    ("CoRL", r"(?:\bCoRL\b|Conference\s+on\s+Robot\s+Learning)"),
    ("ISMB", r"(?:\bISMB\b|Intelligent\s+Systems\s+for\s+Molecular\s+Biology)"),
    ("RECOMB", r"(?:\bRECOMB\b|Research\s+in\s+Computational\s+Molecular\s+Biology)"),
    ("Genome Research", r"(?:Genome\s+Research)"),
    ("Cell Systems", r"(?:Cell\s+Systems)"),
    ("Nucleic Acids Research", r"(?:Nucleic\s+Acids\s+Research)"),
    ("NeurIPS", r"(?:\bNeurIPS\b|Neural\s+Information\s+Processing\s+Systems)"),
    ("ICML", r"(?:\bICML\b|International\s+Conference\s+on\s+Machine\s+Learning)"),
    ("ICLR", r"(?:\bICLR\b|International\s+Conference\s+on\s+Learning\s+Representations)"),
    ("CVPR", r"(?:\bCVPR\b|Computer\s+Vision\s+and\s+Pattern\s+Recognition)"),
    ("ICCV", r"(?:\bICCV\b|International\s+Conference\s+on\s+Computer\s+Vision)"),
    ("AAAI", r"(?:\bAAAI\b|AAAI\s+Conference\s+on\s+Artificial\s+Intelligence)"),
    ("ACM MM", r"(?:\bACM\s*MM\b|ACM\s+International\s+Conference\s+on\s+Multimedia)"),
    ("SIGGRAPH", r"(?:\bSIGGRAPH\b|ACM\s+Transactions\s+on\s+Graphics)"),
    ("MobiCom", r"(?:\bMobiCom\b)"),
    ("MobiSys", r"(?:\bMobiSys\b)"),
    ("SenSys", r"(?:\bSenSys\b)"),
    ("UbiComp/IMWUT", r"(?:\bIMWUT\b|\bUbiComp\b|Interactive,\s*Mobile,\s*Wearable\s+and\s+Ubiquitous\s+Technologies)"),
    ("ASPLOS", r"(?:\bASPLOS\b)"),
    ("PPoPP", r"(?:\bPPoPP\b)"),
    ("OSDI", r"(?:\bOSDI\b)"),
    ("SOSP", r"(?:\bSOSP\b)"),
]

COMPILED_VENUE_YEAR: list[tuple[str, re.Pattern]] = []
for _vname, _vpat in UNAMBIGUOUS_VENUE_PATTERNS:
    _pat = re.compile(
        rf"(?:(?P<v1>{_vpat})[^\n]{{0,42}}?(?:\b(?P<y1>2025|2026)\b|'(?P<ys1>25|26)\b)|"
        rf"\b(?P<y2>2025|2026)\b[^\n]{{0,32}}?(?P<v2>{_vpat}))",
        re.I,
    )
    COMPILED_VENUE_YEAR.append((_vname, _pat))

EXPLICIT_AMBIGUOUS_VENUE_RE = re.compile(
    r"(?:published|accepted|appearing|appears|forthcoming)\s+(?:in|at|by|to)\s+"
    r"(?:the\s+journal\s+)?(?P<venue>Bioinformatics|Optica|Nature|Science|Cell)\b"
    r"(?!\s+(?:Reviews|Communications|Methods|Biotechnology|Medicine|Photonics|Biomedical|Machine|Computational|Advances|Robotics|Translational|Systems|Reports|Biology|Scientific))"
    r"[^\n]{0,35}?\b(?P<year>2025|2026)\b",
    re.I,
)

NEG_VENUE_CTX_RE = re.compile(
    r"\b(under\s+review|submitted\s+to|in\s+review|under\s+revision|preprint\s+submitted|"
    r"to\s+be\s+submitted|rejected|workshop|challenge|tutorial|hackathon|summer\s+school|"
    r"extended\s+abstract|abstract\s+only|short\s+paper|demo\s+track|doctoral\s+consortium|"
    r"unofficial|reimplementation|re-implementation|reproduction\s+of|baseline|adapted\s+from|"
    r"based\s+on|built\s+(?:on|upon)|inspired\s+by|compared\s+with|previously\s+published|"
    r"leaderboard|grand\s+challenge|satellite\s+event|special\s+session|mini-symposium)\b",
    re.I,
)

JUNK_REPO_RE = re.compile(
    r"(?:^|[\s/_\-.])(awesome|paper[-_ ]?list|papers[-_ ]?list|reading[-_ ]?list|"
    r"paper[-_ ]?reading|reading[-_ ]?group|curated[-_ ]?list|papers[-_ ]?with[-_ ]?code|"
    r"paper[-_ ]?collection|must[-_ ]?read|accepted[-_ ]?papers|survey|literature[-_ ]?review|"
    r"course|homework|assignment|workshop|challenge[-_ ]?202|unofficial|"
    r"project[-_ ]?page|github\.io|publications|homepage|website)(?:$|[\s/_\-.])",
    re.I,
)

JUNK_README_HEAD_RE = re.compile(
    r"(?:a\s+curated\s+list|awesome\s+list|list\s+of\s+(?:[\w\-]+\s+){0,4}papers|"
    r"collection\s+of\s+(?:[\w\-]+\s+){0,4}papers|accepted\s+papers\s+(?:at|in|of|for)|"
    r"reading\s+list\s+for|papers\s+published\s+(?:at|in))",
    re.I,
)

BAD_PDF_HOSTS = (
    "pmc.ncbi.nlm.nih.gov",
    "europepmc.org/backend",
    "academic.oup.com",
    "openreview.net",
    "biorxiv.org/content",
    "medrxiv.org/content",
    "ieeexplore.ieee.org",
    "sciencedirect.com",
    "dl.acm.org",
    "onlinelibrary.wiley.com",
    "nature.com/articles/",
)


# ---------------------------------------------------------------------------
# 3. Paced Clients: Crossref, Unpaywall, bioRxiv/medRxiv, Direct arXiv HTML
# ---------------------------------------------------------------------------
log_lock = threading.Lock()
cr_lock = threading.Lock()
cr_last = [0.0]
uw_lock = threading.Lock()
uw_last = [0.0]
ax_lock = threading.Lock()
ax_last = [0.0]
bx_lock = threading.Lock()
bx_last = [0.0]


def log(msg: str) -> None:
    line = f"[{core.utc_now()}] {msg}"
    with log_lock:
        print(line, flush=True)
        try:
            core.LOGS_DIR.mkdir(parents=True, exist_ok=True)
            with LOG_PATH.open("a") as fp:
                fp.write(line + "\n")
        except Exception:
            pass


def paced_fetch_json(url: str, lock: threading.Lock, last_ref: list[float], min_gap: float, headers: dict[str, str], timeout: int = 16) -> dict | list | None:
    with lock:
        wait = min_gap - (time.time() - last_ref[0])
        if wait > 0:
            time.sleep(wait)
        last_ref[0] = time.time()
    return core.fetch_json(url, headers=headers, timeout=timeout)


def paced_fetch_text(url: str, lock: threading.Lock, last_ref: list[float], min_gap: float, headers: dict[str, str], timeout: int = 16) -> str:
    with lock:
        wait = min_gap - (time.time() - last_ref[0])
        if wait > 0:
            time.sleep(wait)
        last_ref[0] = time.time()
    return core.fetch_text(url, headers=headers, timeout=timeout)


def map_venue_name(raw_name: str) -> str:
    if not raw_name:
        return ""
    s = html.unescape(raw_name).strip()
    if s in core.VENUE_TIERS:
        return s
    if re.search(r"\b(workshop|challenge|review|reviews|reports|letters|abstract|erratum|supplement|corrigendum|art gallery|posters|talks|sketches|courses|emerging technologies)\b", s, re.I):
        return ""
    low = re.sub(r"\s+", " ", s.lower()).strip()
    low_clean = re.sub(r"[^a-z0-9&:\-/\s]+", "", low).strip()
    if low in EXACT_VENUE_MAP:
        return EXACT_VENUE_MAP[low]
    if low_clean in EXACT_VENUE_MAP:
        return EXACT_VENUE_MAP[low_clean]
    low_sp = re.sub(r"[^a-z0-9]+", " ", low).strip()
    if low_sp in EXACT_VENUE_MAP:
        return EXACT_VENUE_MAP[low_sp]
    for pat, canon in SUBSTRING_VENUE_MAP:
        if pat.search(s):
            return canon
    return ""


def map_doi_to_venue(doi: str) -> str:
    d = (doi or "").strip().lower()
    for pref, canon in DOI_PREFIX_TO_VENUE:
        if d.startswith(pref):
            return canon
    return ""


def crossref_extract_year(item: dict[str, Any]) -> int:
    """Extract canonical publication year from Crossref work item."""
    for key in ("published-print", "published", "published-online", "issued"):
        dp = (item.get(key) or {}).get("date-parts")
        if dp and dp[0] and dp[0][0]:
            try:
                y = int(dp[0][0])
                if 1950 <= y <= 2030:
                    return y
            except Exception:
                pass
    return 0


def crossref_by_doi(doi: str) -> dict[str, Any] | None:
    d = doi.strip().lower()
    url = f"https://api.crossref.org/works/{urllib.parse.quote(d, safe='/')}"
    for attempt in range(2):
        res = paced_fetch_json(url, cr_lock, cr_last, 0.35, CR_HEADERS, timeout=16)
        if isinstance(res, dict) and isinstance(res.get("message"), dict):
            return res["message"]
        if attempt == 0:
            time.sleep(1.5)
    return None


def crossref_by_title(title: str) -> list[dict[str, Any]]:
    q = re.sub(r"\s+", " ", title).strip()[:200]
    if len(q) < 15:
        return []
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode({"query.title": q, "rows": 4})
    res = paced_fetch_json(url, cr_lock, cr_last, 0.35, CR_HEADERS, timeout=16)
    if not isinstance(res, dict):
        return []
    items = (res.get("message") or {}).get("items") or []
    nt = core.norm_title(title)
    tw = core.distinctive_title_words(title)
    matched: list[dict[str, Any]] = []
    for it in items:
        tl = it.get("title") or []
        wt = html.unescape(tl[0]).strip() if tl else ""
        nwt = core.norm_title(wt)
        if not nwt:
            continue
        if nwt == nt or (len(nt) >= 24 and (nt in nwt or nwt in nt)):
            matched.append(it)
            continue
        ww = core.distinctive_title_words(wt)
        if tw and ww:
            jacc = len(tw & ww) / max(1, len(tw | ww))
            if jacc >= 0.78 and len(tw & ww) >= 3:
                matched.append(it)
    return matched


def unpaywall_by_doi(doi: str) -> dict[str, Any] | None:
    d = doi.strip().lower()
    url = f"https://api.unpaywall.org/v2/{urllib.parse.quote(d, safe='/')}?email={urllib.parse.quote(POLITE_EMAIL)}"
    res = paced_fetch_json(url, uw_lock, uw_last, 0.12, CR_HEADERS, timeout=16)
    return res if isinstance(res, dict) and res.get("doi") else None


def extract_unpaywall_pdfs(uw: dict[str, Any]) -> list[str]:
    urls: list[str] = []
    locs = [uw.get("best_oa_location")] + (uw.get("oa_locations") or [])
    for loc in locs:
        if not isinstance(loc, dict):
            continue
        for k in ("url_for_pdf", "url"):
            u = loc.get(k) or ""
            if not u:
                continue
            m = re.search(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5})", u)
            if m:
                au = f"https://arxiv.org/pdf/{m.group(1)}.pdf"
                if au not in urls:
                    urls.append(au)
                continue
            if k == "url_for_pdf" and u not in urls:
                urls.append(u)
    return urls


def biorxiv_published_info(server: str, doi: str) -> dict[str, Any]:
    url = f"https://api.biorxiv.org/pubs/{server}/{doi}"
    res = paced_fetch_json(url, bx_lock, bx_last, 0.25, {"User-Agent": core.UA}, timeout=16)
    if isinstance(res, dict):
        col = res.get("collection") or []
        if col and isinstance(col[0], dict):
            return col[0]
    return {}


def fetch_arxiv_abs_meta(aid: str) -> dict[str, Any]:
    url = f"https://arxiv.org/abs/{aid}"
    body = paced_fetch_text(url, ax_lock, ax_last, 0.35, {"User-Agent": core.UA}, timeout=16)
    if not body:
        return {}
    meta: dict[str, Any] = {"arxiv_id": aid, "pdf_url": f"https://arxiv.org/pdf/{aid}.pdf"}
    m = re.search(r'<meta\s+name="citation_title"\s+content="([^"]+)"', body)
    if m:
        meta["title"] = html.unescape(m.group(1)).strip()
    m = re.search(r'<meta\s+name="citation_date"\s+content="([^"]+)"', body)
    if m:
        meta["date"] = m.group(1).strip()
        ym = re.match(r"(\d{4})", meta["date"])
        if ym:
            meta["arxiv_year"] = int(ym.group(1))
    m = re.search(r'<td\s+class="tablecell\s+comments[^"]*">(.*?)</td>', body, re.S)
    if m:
        meta["comments"] = html.unescape(re.sub(r"<[^>]+>", " ", m.group(1))).strip()
    m = re.search(r'<td\s+class="tablecell\s+jref[^"]*">(.*?)</td>', body, re.S)
    if m:
        meta["jref"] = html.unescape(re.sub(r"<[^>]+>", " ", m.group(1))).strip()
    m = re.search(r'<td\s+class="tablecell\s+arxivid[^"]*">.*?doi\.org/(10\.[^"\s<]+)', body, re.S)
    if not m:
        m = re.search(r'<meta\s+name="citation_doi"\s+content="([^"]+)"', body)
    if m:
        d = html.unescape(m.group(1)).strip().lower()
        if not d.startswith("10.48550/"):
            meta["doi"] = d
    m = re.search(r'<blockquote\s+class="abstract[^"]*">(.*?)</blockquote>', body, re.S)
    if m:
        ab = html.unescape(re.sub(r"<[^>]+>", " ", m.group(1)))
        ab = re.sub(r"^\s*Abstract:\s*", "", ab, flags=re.I)
        meta["abstract"] = re.sub(r"\s+", " ", ab).strip()[:1600]
    return meta


def github_search_repos(query_core: str, per_page: int, page_num: int, gh_token: str, last_search: list[float]) -> list[dict]:
    full_q = f"{query_core} fork:false archived:false size:5..250000"
    url = "https://api.github.com/search/repositories?" + urllib.parse.urlencode({
        "q": full_q,
        "per_page": min(per_page, 100),
        "page": page_num,
    })
    headers = dict(core.GH_HEADERS)
    if gh_token:
        headers["Authorization"] = f"Bearer {gh_token}"

    min_gap = 2.2 if gh_token else 6.8
    for attempt in range(5):
        elapsed = time.time() - last_search[0]
        if elapsed < min_gap:
            time.sleep(min_gap - elapsed)
        last_search[0] = time.time()
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=22) as r:
                rem = r.headers.get("X-RateLimit-Remaining")
                reset = r.headers.get("X-RateLimit-Reset")
                data = json.loads(r.read().decode("utf-8", errors="ignore"))
                items = data.get("items") or []
                total = data.get("total_count", 0)
                log(f"GH search ok: total={total} got={len(items)} p={page_num} rem={rem} | q={query_core}")
                if rem is not None and int(rem) <= 1 and reset:
                    sleep_s = max(2.0, min(72.0, int(reset) - time.time() + 2.0))
                    log(f"GH rate limit low (rem={rem}), pausing {sleep_s:.1f}s")
                    time.sleep(sleep_s)
                return items
        except urllib.error.HTTPError as e:
            if e.code in (403, 429):
                reset = e.headers.get("X-RateLimit-Reset") if e.headers else None
                retry_after = e.headers.get("Retry-After") if e.headers else None
                if retry_after and retry_after.isdigit():
                    sleep_s = min(75.0, float(retry_after) + 2.0)
                elif reset and reset.isdigit():
                    sleep_s = max(8.0, min(75.0, int(reset) - time.time() + 2.5))
                else:
                    sleep_s = 20.0 * (attempt + 1)
                log(f"GH search HTTP {e.code} (attempt {attempt+1}), sleeping {sleep_s:.1f}s | q={query_core}")
                time.sleep(sleep_s)
                continue
            log(f"GH search HTTP {e.code} fatal | q={query_core}")
            return []
        except Exception as e:
            log(f"GH search err ({e}) attempt {attempt+1} | q={query_core}")
            time.sleep(5.0)
    return []


def fetch_raw_readme(full_name: str, default_branch: str) -> str:
    branches = [default_branch] if default_branch else ["main", "master"]
    for br in branches:
        for fname in ("README.md", "readme.md", "Readme.md", "README.rst"):
            url = f"https://raw.githubusercontent.com/{full_name}/{br}/{fname}"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": core.UA})
                with urllib.request.urlopen(req, timeout=10) as r:
                    data = r.read(160_000)
                    if data:
                        return data.decode("utf-8", errors="ignore")
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    continue
                return ""
            except Exception:
                return ""
    return ""


def fetch_citation_cff(full_name: str, default_branch: str) -> str:
    br = default_branch or "main"
    url = f"https://raw.githubusercontent.com/{full_name}/{br}/CITATION.cff"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": core.UA})
        with urllib.request.urlopen(req, timeout=7) as r:
            data = r.read(32_000)
            return data.decode("utf-8", errors="ignore") if data else ""
    except Exception:
        return ""


def scrape_project_page(page_url: str) -> dict[str, list[str]]:
    """Fetch a github.io / project webpage to recover arXiv IDs, DOIs, and direct PDF links."""
    out: dict[str, list[str]] = {"arxiv_ids": [], "dois": [], "pdf_urls": []}
    if not page_url or not page_url.startswith("http"):
        return out
    low_u = page_url.lower()
    if any(b in low_u for b in ("github.com/", "arxiv.org/", "doi.org/", "youtube.com/", "youtu.be/", "twitter.com/", "x.com/", "huggingface.co/", "pypi.org/", "linkedin.com/", "zenodo.org/", "ieee.org/", "springer.com/", "nature.com/", "sciencedirect.com/")):
        return out
    try:
        req = urllib.request.Request(page_url, headers={"User-Agent": core.UA})
        with urllib.request.urlopen(req, timeout=8) as r:
            ct = (r.headers.get("Content-Type") or "").lower()
            if "pdf" in ct:
                out["pdf_urls"].append(page_url)
                return out
            body = r.read(140_000).decode("utf-8", errors="ignore")
    except Exception:
        return out

    seen_ax: set[str] = set()
    for m in re.finditer(r"arxiv\.org/(?:abs|pdf|html)/([0-9]{4}\.[0-9]{4,5})", body, re.I):
        aid = m.group(1)
        if aid not in seen_ax:
            seen_ax.add(aid)
            out["arxiv_ids"].append(aid)
    seen_d: set[str] = set()
    for m in re.finditer(r"doi\.org/(10\.\d{4,9}/[^\s\"'<>)\]]+)", body, re.I):
        d = urllib.parse.unquote(m.group(1)).strip().rstrip(".,;:)]}'\"/").lower()
        if d.startswith("10.48550/arxiv."):
            aid = d.split("arxiv.", 1)[1].split("v")[0]
            if re.match(r"^[0-9]{4}\.[0-9]{4,5}$", aid) and aid not in seen_ax:
                seen_ax.add(aid)
                out["arxiv_ids"].append(aid)
            continue
        if not any(d.startswith(p) for p in ("10.5281/", "10.6084/", "10.1101/20")) and d not in seen_d:
            seen_d.add(d)
            out["dois"].append(d)
    seen_p: set[str] = set()
    for m in re.finditer(r'href=["\']([^"\'#]+\.pdf(?:\?[^"\']*)?)["\']', body, re.I):
        pu = urllib.parse.urljoin(page_url, m.group(1).strip())
        if pu.startswith("http") and pu not in seen_p:
            seen_p.add(pu)
            out["pdf_urls"].append(pu)
    return out


# ---------------------------------------------------------------------------
# 4. Parsing, Venue+Year Extraction, and PDF Selection
# ---------------------------------------------------------------------------
def strip_readme_tail(readme: str) -> str:
    m = re.search(
        r"\n#{1,3}\s+(?:acknowledg?ments?|references|related\s+work|baselines?|license|third[- ]party|credits)\b",
        readme[400:],
        re.I,
    )
    return readme[: 400 + m.start()] if m else readme


def extract_bibtex_blocks(readme: str) -> list[dict[str, str]]:
    blocks: list[dict[str, str]] = []
    for m in re.finditer(r"@(article|inproceedings|conference|misc)\s*\{([^@]{40,2200})\}", readme, re.I | re.S):
        entry = m.group(2)
        rec: dict[str, str] = {"kind": m.group(1).lower(), "raw": m.group(0)}
        for field in ("title", "booktitle", "journal", "year", "doi", "eprint", "url"):
            fm = re.search(rf"\b{field}\s*=\s*(?:\{{\{{(.+?)\}}\}}|\{{([^}}]+)\}}|\"([^\"]+)\"|(\d{{4}}))", entry, re.I | re.S)
            if fm:
                val = next((g for g in fm.groups() if g is not None), "")
                val = re.sub(r"[{}]+", "", val)
                val = re.sub(r"\s+", " ", val).strip()
                rec[field] = val
        blocks.append(rec)
    return blocks


def extract_venue_year_from_text(text: str) -> tuple[str, int, str]:
    if not text:
        return "", 0, ""
    text = re.sub(r"https?://\S+", " ", text)
    for vname, pat in COMPILED_VENUE_YEAR:
        for m in pat.finditer(text):
            s, e = m.start(), m.end()
            ctx = text[max(0, s - 110) : min(len(text), e + 80)]
            if NEG_VENUE_CTX_RE.search(ctx):
                continue
            y_str = m.group("y1") or m.group("y2") or ""
            ys = m.group("ys1") or ""
            if not y_str and ys:
                y_str = "20" + ys
            if y_str not in ("2025", "2026"):
                continue
            near = text[max(0, s - 12) : min(len(text), e + 12)]
            if re.search(r"(?:MICCAI|MIDL|IPMI|ISBI|ICRA|IROS|NeurIPS|ICML|ICLR|CVPR|ICCV|AAAI|TMI|TBME|TNSRE|JBHI|TMC|T-RO)\s*['\-]?(?:20)?(19|20|21|22|23|24)\b", near, re.I):
                continue
            return vname, int(y_str), m.group(0)[:80]
    for m in EXPLICIT_AMBIGUOUS_VENUE_RE.finditer(text):
        ctx = text[max(0, m.start() - 80) : min(len(text), m.end() + 60)]
        if NEG_VENUE_CTX_RE.search(ctx):
            continue
        v = map_venue_name(m.group("venue"))
        y = int(m.group("year"))
        if v and y in (2025, 2026):
            return v, y, m.group(0)[:80]
    return "", 0, ""


def extract_venue_year_from_bibtex(blocks: list[dict[str, str]], repo_name: str, desc: str) -> tuple[str, int, str, str]:
    repo_clean = re.sub(r"[^a-z0-9]", "", repo_name.lower())
    desc_words = core.distinctive_title_words(desc)
    for b in blocks[:3]:
        y_str = (b.get("year") or "").strip()
        if y_str not in ("2025", "2026"):
            continue
        btitle = b.get("title") or ""
        bvenue_raw = b.get("journal") or b.get("booktitle") or ""
        if not bvenue_raw or NEG_VENUE_CTX_RE.search(bvenue_raw):
            continue
        v = map_venue_name(bvenue_raw)
        if not v:
            v, _, _ = extract_venue_year_from_text(f"{bvenue_raw} {y_str}")
        if not v:
            continue
        if len(blocks) > 1 and btitle:
            bt_clean = re.sub(r"[^a-z0-9]", "", btitle.lower())
            bt_words = core.distinctive_title_words(btitle)
            if not (
                (len(repo_clean) >= 4 and repo_clean in bt_clean)
                or len(bt_words & desc_words) >= 1
                or b is blocks[0]
            ):
                continue
        return v, int(y_str), btitle, (b.get("doi") or "").strip().lower()
    return "", 0, "", ""


def extract_identifiers(readme: str, desc: str, homepage: str, full_name: str, default_branch: str) -> dict[str, Any]:
    main_readme = strip_readme_tail(readme)
    top_blob = f"{desc}\n{homepage}\n{main_readme[:9000]}"

    arxiv_ids: list[str] = []
    seen_ax: set[str] = set()
    for m in re.finditer(r"(?:arxiv\.org/(?:abs|pdf|html)/|arXiv[:\s]+)([0-9]{4}\.[0-9]{4,5})(?:v\d+)?", top_blob, re.I):
        aid = m.group(1)
        if aid in seen_ax:
            continue
        before = top_blob[max(0, m.start() - 150) : m.start()].lower()
        if re.search(r"\b(baseline|based on|adapted from|built on|built upon|inspired by|code from|borrowed from|backbone|pretrained on)\b", before):
            continue
        seen_ax.add(aid)
        arxiv_ids.append(aid)

    bx_dois: list[tuple[str, str]] = []
    seen_bx: set[str] = set()
    for m in re.finditer(r"(biorxiv|medrxiv)\.org/content/(10\.1101/[0-9]{4}\.[0-9]{2}\.[0-9]{2}\.[0-9]{5,7})", top_blob, re.I):
        srv = m.group(1).lower()
        doi = m.group(2).rstrip(".")
        if doi not in seen_bx:
            seen_bx.add(doi)
            bx_dois.append((srv, doi))

    dois: list[str] = []
    seen_doi: set[str] = set()

    def add_doi(raw_d: str) -> None:
        d = urllib.parse.unquote(raw_d).strip().rstrip(".,;:)]}'\"/\\")
        d = re.sub(r"(?:/pdf|/full|/abstract|/epdf|\.pdf)$", "", d, flags=re.I)
        dlow = d.lower()
        if not dlow.startswith("10.") or "/" not in dlow:
            return
        if any(dlow.startswith(p) for p in ("10.5281/", "10.6084/", "10.5061/", "10.17605/", "10.1101/20", "10.48550/")):
            if dlow.startswith("10.48550/arxiv."):
                aid = dlow.split("arxiv.", 1)[1].split("v")[0]
                if re.match(r"^[0-9]{4}\.[0-9]{4,5}$", aid) and aid not in seen_ax:
                    seen_ax.add(aid)
                    arxiv_ids.append(aid)
            return
        if dlow not in seen_doi:
            seen_doi.add(dlow)
            dois.append(dlow)

    for m in re.finditer(r"(?:doi\.org/|doi[:\s=]+)(10\.\d{4,9}/[^\s\)\]\}\"'<>]+)", top_blob, re.I):
        before = top_blob[max(0, m.start() - 120) : m.start()].lower()
        if re.search(r"\b(baseline|based on|adapted from|built upon)\b", before):
            continue
        add_doi(m.group(1))
    for m in re.finditer(r"nature\.com/articles/([a-z0-9\-]{8,40})", top_blob, re.I):
        add_doi(f"10.1038/{m.group(1)}")
    for m in re.finditer(r"science\.org/doi/(?:abs/|full/|pdf/)?(10\.1126/[^\s\)\]\}\"'<>]+)", top_blob, re.I):
        add_doi(m.group(1))
    for m in re.finditer(r"iopscience\.iop\.org/article/(10\.1088/[^\s\)\]\}\"'<>/]+/[^\s\)\]\}\"'<>/]+)", top_blob, re.I):
        add_doi(m.group(1))
    for m in re.finditer(r"link\.springer\.com/article/(10\.1007/[^\s\)\]\}\"'<>]+)", top_blob, re.I):
        add_doi(m.group(1))
    for m in re.finditer(r"onlinelibrary\.wiley\.com/doi/(?:abs/|full/|epdf/)?(10\.1002/[^\s\)\]\}\"'<>]+)", top_blob, re.I):
        add_doi(m.group(1))
    for m in re.finditer(r"dl\.acm\.org/doi/(?:abs/|pdf/)?(10\.1145/[^\s\)\]\}\"'<>]+)", top_blob, re.I):
        add_doi(m.group(1))

    pdf_urls: list[str] = []
    seen_pdf: set[str] = set()

    def add_pdf(u: str) -> None:
        if u and u not in seen_pdf:
            seen_pdf.add(u)
            pdf_urls.append(u)

    for m in re.finditer(r"https?://[^\s\)\]\}\"'<>]+\.pdf(?:\?[^\s\)\]\}\"'<>]*)?", top_blob, re.I):
        u = m.group(0).rstrip(".,;:)]}'\"")
        gm = re.match(r"https?://github\.com/([^/]+/[^/]+)/blob/(.+\.pdf)$", u, re.I)
        if gm:
            u = f"https://raw.githubusercontent.com/{gm.group(1)}/{gm.group(2)}"
        add_pdf(u)

    # Repo-relative PDF links
    br = default_branch or "main"
    for m in re.finditer(r"\]\((?:\./)?([A-Za-z0-9_.\-/]+\.pdf)\)", main_readme[:7000], re.I):
        rel = m.group(1).lstrip("/")
        if not rel.startswith("http"):
            add_pdf(f"https://raw.githubusercontent.com/{full_name}/{br}/{rel}")

    # Direct PMLR / CVF HTML -> PDF rewrites
    for m in re.finditer(r"https?://proceedings\.mlr\.press/(v\d+)/([A-Za-z0-9_\-]+)\.html", top_blob, re.I):
        add_pdf(f"https://proceedings.mlr.press/{m.group(1)}/{m.group(2)}/{m.group(2)}.pdf")
    for m in re.finditer(r"https?://openaccess\.thecvf\.com/(content/[^/]+)/html/([^/\s]+)_paper\.html", top_blob, re.I):
        add_pdf(f"https://openaccess.thecvf.com/{m.group(1)}/papers/{m.group(2)}_paper.pdf")

    heading_title = ""
    for ln in main_readme.splitlines()[:25]:
        s = ln.strip()
        if s.startswith("#"):
            t = re.sub(r"^#+\s*", "", s)
            t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)
            t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)
            t = re.sub(r"<[^>]+>", "", t)
            t = re.sub(r"^\[[^\]]{2,35}\]\s*", "", t)
            t = re.sub(r"\s+", " ", t).strip(" :-–—|*")
            if len(t) >= 16 and not re.match(r"^(table of contents|overview|introduction|installation|abstract)$", t, re.I):
                heading_title = t
                break

    return {
        "arxiv_ids": arxiv_ids[:4],
        "arxiv_total": len(arxiv_ids),
        "bx_dois": bx_dois[:3],
        "dois": dois[:4],
        "doi_total": len(dois),
        "pdf_urls": pdf_urls[:6],
        "heading_title": heading_title,
        "main_readme": main_readme,
    }


def rank_pdf_urls(urls: list[str]) -> list[str]:
    dedup: list[str] = []
    seen: set[str] = set()
    for u in urls:
        nu = core.normalize_pdf_url(u)
        if not nu or not nu.startswith("http") or nu in seen:
            continue
        low = nu.lower()
        if any(bad in low for bad in BAD_PDF_HOSTS):
            continue
        if re.search(r"(supplement|appendix|poster|slides|presentation|brochure|flyer|curriculum|resume|readme)", low):
            continue
        seen.add(nu)
        dedup.append(nu)

    def prio(u: str) -> int:
        low = u.lower()
        if "arxiv.org/pdf/" in low:
            return 0
        if "iopscience.iop.org/" in low:
            return 1
        if "researchsquare.com/" in low:
            return 2
        if "proceedings.mlr.press/" in low or "papers.miccai.org/" in low or "openaccess.thecvf.com/" in low:
            return 3
        if "raw.githubusercontent.com/" in low or "zenodo.org/" in low or "hal.science/" in low:
            return 4
        if "link.springer.com/content/pdf/" in low:
            return 5
        return 6

    dedup.sort(key=prio)
    return dedup


def pick_working_pdf_url(urls: list[str]) -> str:
    ranked = rank_pdf_urls(urls)
    for u in ranked[:5]:
        if "arxiv.org/pdf/" in u.lower():
            return u
        try:
            req = urllib.request.Request(
                u,
                headers={"User-Agent": core.UA, "Accept": "application/pdf,*/*", "Range": "bytes=0-1023"},
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                head = r.read(128)
                if b"%PDF-" in head:
                    return u
        except Exception:
            continue
    return ""


def title_matches_repo(title: str, repo_name: str, desc: str, readme_head: str) -> bool:
    if not title:
        return False
    blob = f"{repo_name} {desc} {readme_head[:3500]}".lower()
    blob_clean = re.sub(r"[^a-z0-9]+", " ", blob)
    nt = core.norm_title(title)
    if len(nt) >= 18 and nt[:30] in blob_clean:
        return True
    ac = core.extract_acronym(title)
    repo_clean = re.sub(r"[^a-z0-9]", "", repo_name.lower())
    if ac and len(ac) >= 3 and (ac in repo_clean or re.search(rf"\b{re.escape(ac)}\b", blob)):
        return True
    dw = core.distinctive_title_words(title)
    hits = sum(1 for w in dw if re.search(rf"\b{re.escape(w)}\b", blob_clean))
    return hits >= 3 or (hits >= 2 and hits / max(1, len(dw)) >= 0.4)


def refine_hint_theme(default_theme: str, title: str, abstract: str, desc: str) -> str:
    blob = f"{title} {desc} {abstract[:700]}".lower()
    if re.search(r"\b(radiotherap|imrt|vmat|proton therapy|brachytherap|fluence map|dosimetr|dose prediction|dose optimization|treatment planning|artificial pancreas|insulin|closed-loop glucose|type 1 diabetes|anesthesia|propofol|vasopressor|hifu|focused ultrasound|thermal ablation|rf ablation)\b", blob):
        return "T10_TDST"
    if re.search(r"\b(hemodynamic|blood flow|wall shear stress|aortic|aorta|coronary|aneurysm|ffr\b|simvascular|opencarp|cardiac electrophysiology|cardiac digital twin|cardiac mechanics|myocardi|arrhythmia|atrial fibrillation|ecgi|ventilator|pulmonary mechanics|respiratory mechanics|spirometr|cardiovascular cfd)\b", blob):
        return "T06_CPS"
    if re.search(r"\b(surgical robot|dvrk|da vinci|continuum robot|concentric tube|catheter|needle steering|suturing|exoskeleton|prosthes|orthotic|opensim|musculoskeletal|biomechanic|soft tissue fem|laparoscop|endoscop|rehabilitation robot)\b", blob):
        return "T09_BRB"
    if re.search(r"\b(wearable|smartwatch|earable|rppg|cuffless blood pressure|sleep staging|mmwave|contactless vital|ubiquitous|myoelectric|semg|gait imu|imu gait|mobile health|mhealth|ppg sensing)\b", blob):
        return "T08_BSWS"
    if re.search(r"\b(brain-computer interface|\bbci\b|spike sorting|neuropixels|deep brain stimulat|\bdbs\b|\btms\b|neuromodulat|intracortical|ecog|motor imagery)\b", blob):
        return "T07_NRE"
    if re.search(r"\b(k-space|mri reconstruction|ct reconstruction|sparse-view|low-dose ct|cbct|beamforming|photoacoustic|optoacoustic|super-resolution microscopy|deconvolution|optical coherence tomography|pet reconstruction)\b", blob):
        return "T02_BIIP_TECH"
    if re.search(r"\b(spatial transcriptom|single-cell|scrna|protein design|antibody|rna design|genomic|variant call|basecall|nanopore|multi-omics|metagenom)\b", blob):
        return "T05_CSB"
    if re.search(r"\b(electronic health record|\behr\b|\bicu\b|sepsis|clinical decision|fhir\b|dicom|federated learning|clinical trial|clinical nlp)\b", blob):
        return "T11_BHI"
    if re.search(r"\b(\becg\b|\bekg\b|\beeg\b|\bemg\b|\bppg\b|biosignal|physiological signal)\b", blob):
        return "T01_BSP"
    return default_theme


# ---------------------------------------------------------------------------
# 5. Single-Repo Candidate Processor (Zero OpenAlex, Zero export.arxiv.org!)
# ---------------------------------------------------------------------------
class Stats:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.c: Counter[str] = Counter()
        self.by_venue: Counter[str] = Counter()
        self.by_theme: Counter[str] = Counter()
        self.by_year: Counter[str] = Counter()
        self.seeds: list[dict[str, Any]] = []

    def inc(self, key: str, n: int = 1) -> None:
        with self.lock:
            self.c[key] += n

    def record_seed(self, rec: dict[str, Any]) -> None:
        with self.lock:
            self.c["verified_seeds"] += 1
            self.by_venue[rec["venue"]] += 1
            self.by_theme[rec.get("hint_theme") or "UNSPECIFIED"] += 1
            self.by_year[str(rec["pub_year"])] += 1
            self.seeds.append({
                "slug": rec["slug"],
                "title": rec["title"],
                "venue": rec["venue"],
                "venue_tier": rec["venue_tier"],
                "pub_year": rec["pub_year"],
                "hint_theme": rec.get("hint_theme", ""),
                "repo_url": rec["repo_url"],
                "paper_url": rec["paper_url"],
                "pdf_pages": rec["pdf_pages"],
                "n_code_files": rec["n_code_files"],
            })


def resolve_doi_via_unpaywall_crossref(cand_doi: str) -> tuple[str, int, str, list[str], str]:
    """Resolve DOI via Unpaywall + Crossref. Returns (venue, year, title, pdf_urls, proof)."""
    d = cand_doi.strip().lower()
    pdfs: list[str] = []
    if d.startswith("10.1088/"):
        pdfs.append(f"https://iopscience.iop.org/article/{d}/pdf")

    venue = ""
    year = 0
    title = ""
    proof = ""

    # 1. Unpaywall (fast, gives year + journal + OA PDFs!)
    uw = unpaywall_by_doi(d)
    if uw:
        title = html.unescape(uw.get("title") or "").strip()
        year = int(uw.get("year") or 0)
        jname = uw.get("journal_name") or ""
        venue = map_venue_name(jname) or map_doi_to_venue(d)
        pdfs.extend(extract_unpaywall_pdfs(uw))
        if venue and year:
            proof = f"unpaywall_doi:{jname or d}"

    # 2. Crossref fallback if Unpaywall lacked venue or year
    if not venue or not year:
        cr = crossref_by_doi(d)
        if cr:
            if not title:
                tl = cr.get("title") or []
                title = html.unescape(tl[0]).strip() if tl else ""
            cy = crossref_extract_year(cr)
            if cy:
                year = cy
            ct = cr.get("container-title") or []
            cname = ct[0] if ct else ""
            cv = map_venue_name(cname) or map_doi_to_venue(d)
            if cv:
                venue = cv
                proof = f"crossref_doi:{cname or d}"
            for lk in cr.get("link") or []:
                if isinstance(lk, dict) and "pdf" in (lk.get("content-type") or "").lower() and lk.get("URL"):
                    pdfs.append(lk["URL"])

    return venue, year, title, pdfs, proof


def process_repo_item(
    item: dict[str, Any],
    hint_theme: str,
    stats: Stats,
    dedup_lock: threading.Lock,
    local_seen_repos: set[str],
    local_seen_titles: set[str],
    inflight_slugs: set[str],
    dry_run: bool = False,
) -> None:
    full_name = item.get("full_name") or ""
    if "/" not in full_name:
        return
    owner, repo_name = full_name.split("/", 1)
    repo_url = core.norm_repo(f"https://github.com/{full_name}")
    if not repo_url:
        return

    if owner.lower() == repo_name.lower():
        stats.inc("skip_profile_repo")
        return
    if owner.lower() in core.BLOCKED_OWNERS or full_name.lower() in core.BLOCKED_REPOS:
        stats.inc("skip_blocked")
        return
    if item.get("fork") or item.get("archived"):
        stats.inc("skip_fork_or_archived")
        return
    size_kb = int(item.get("size") or 0)
    if size_kb < 5 or size_kb > 250_000:
        stats.inc("skip_size")
        return
    desc = str(item.get("description") or "").strip()
    homepage = str(item.get("homepage") or "").strip()
    if JUNK_REPO_RE.search(repo_name) or JUNK_REPO_RE.search(desc):
        stats.inc("skip_junk_name")
        return

    with dedup_lock:
        if repo_url in local_seen_repos:
            stats.inc("skip_already_seen_repo")
            return

    stats.inc("repos_readme_fetched")
    readme = fetch_raw_readme(full_name, item.get("default_branch") or "main")
    if not readme or len(readme.strip()) < 60:
        stats.inc("skip_no_readme")
        return

    if JUNK_README_HEAD_RE.search(readme[:1200]):
        stats.inc("skip_junk_readme")
        return

    ids = extract_identifiers(readme, desc, homepage, full_name, item.get("default_branch") or "main")
    main_readme = ids["main_readme"]
    if ids["arxiv_total"] >= 4 or ids["doi_total"] >= 5:
        stats.inc("skip_multipaper_hub")
        return

    # Recover DOIs/arXiv/PDFs from CITATION.cff and project page (*.github.io / homepage) when README lacks them!
    if not ids["arxiv_ids"] and not ids["dois"]:
        cff = fetch_citation_cff(full_name, item.get("default_branch") or "main")
        if cff:
            stats.inc("citation_cff_hit")
            cff_ids = extract_identifiers(cff, "", "", full_name, item.get("default_branch") or "main")
            ids["dois"].extend(d for d in cff_ids["dois"] if d not in ids["dois"])
            ids["arxiv_ids"].extend(a for a in cff_ids["arxiv_ids"] if a not in ids["arxiv_ids"])
            ids["pdf_urls"].extend(p for p in cff_ids["pdf_urls"] if p not in ids["pdf_urls"])
            if not ids["heading_title"]:
                tm = re.search(r'^title:\s*["\']?(.+?)["\']?\s*$', cff, re.M)
                if tm:
                    ids["heading_title"] = tm.group(1).strip()

    if not ids["arxiv_ids"] and not ids["pdf_urls"]:
        proj_urls: list[str] = []
        if homepage and homepage.startswith("http"):
            proj_urls.append(homepage)
        for pm in re.finditer(r"https?://[A-Za-z0-9_\-]+\.github\.io/[^\s\)\]\}\"'<>]*", main_readme[:5000], re.I):
            u = pm.group(0).rstrip(".,;:)]}'\"")
            if u not in proj_urls:
                proj_urls.append(u)
        for pu in proj_urls[:1]:
            pg = scrape_project_page(pu)
            if pg["arxiv_ids"] or pg["dois"] or pg["pdf_urls"]:
                stats.inc("project_page_recovered")
                ids["arxiv_ids"].extend(a for a in pg["arxiv_ids"][:2] if a not in ids["arxiv_ids"])
                ids["dois"].extend(d for d in pg["dois"][:2] if d not in ids["dois"])
                ids["pdf_urls"].extend(p for p in pg["pdf_urls"][:3] if p not in ids["pdf_urls"])

    bibtex_blocks = extract_bibtex_blocks(readme)

    venue = ""
    pub_year = 0
    venue_proof = ""
    title = ""
    doi = ""
    abstract = ""
    pdf_candidates: list[str] = list(ids["pdf_urls"])
    conflict_old_year = False

    # Step A: bioRxiv / medRxiv DOIs -> published 2025/2026 journal
    for srv, bx_doi in ids["bx_dois"]:
        pub = biorxiv_published_info(srv, bx_doi)
        if pub:
            p_doi = (pub.get("published_doi") or "").strip().lower()
            p_jour = pub.get("published_journal") or ""
            p_date = pub.get("published_date") or ""
            ym = re.match(r"(\d{4})", p_date)
            p_yr = int(ym.group(1)) if ym else 0
            if p_yr and p_yr < 2025:
                conflict_old_year = True
                break
            v = map_venue_name(p_jour) or map_doi_to_venue(p_doi)
            if v and p_yr in (2025, 2026):
                venue, pub_year, venue_proof = v, p_yr, f"biorxiv_pubs:{p_jour}"
                doi = p_doi
                title = html.unescape(pub.get("preprint_title") or "").strip()
                if p_doi and p_doi not in ids["dois"]:
                    ids["dois"].insert(0, p_doi)
                break

    if conflict_old_year:
        stats.inc("reject_pre2025")
        return

    # Step B: Publisher DOIs via Unpaywall + Crossref (authoritative year, venue & OA PDFs!)
    for cand_doi in ids["dois"][:2]:
        dv, dy, dt, dpdfs, dproof = resolve_doi_via_unpaywall_crossref(cand_doi)
        if dt and not title_matches_repo(dt, repo_name, desc, main_readme):
            continue
        if dy and dy < 2025:
            conflict_old_year = True
            break
        pdf_candidates.extend(dpdfs)
        if dv and dy in (2025, 2026):
            venue, pub_year, venue_proof = dv, dy, dproof
            doi = cand_doi
            if dt:
                title = dt
            break

    if conflict_old_year:
        stats.inc("reject_pre2025")
        return

    # Step C: Direct arXiv HTML metadata (fast, NO search API!)
    matched_ax_meta: dict[str, Any] = {}
    for aid in ids["arxiv_ids"][:2]:
        ax = fetch_arxiv_abs_meta(aid)
        if not ax or not ax.get("title"):
            continue
        if not title_matches_repo(ax["title"], repo_name, desc, main_readme):
            continue
        matched_ax_meta = ax
        pdf_candidates.insert(0, ax["pdf_url"])
        if not title:
            title = ax["title"]
        if ax.get("abstract"):
            abstract = ax["abstract"]

        ax_doi = ax.get("doi") or ""
        if ax_doi and not venue:
            dv, dy, dt, dpdfs, dproof = resolve_doi_via_unpaywall_crossref(ax_doi)
            if dy and dy < 2025:
                conflict_old_year = True
                break
            pdf_candidates.extend(dpdfs)
            if dv and dy in (2025, 2026):
                venue, pub_year, venue_proof = dv, dy, f"arxiv_doi_{dproof}"
                doi = ax_doi

        ax_pub_text = f"{ax.get('jref', '')}\n{ax.get('comments', '')}".strip()
        if ax_pub_text:
            if re.search(
                r"(?:accepted|published|appear|proceedings|miccai|midl|ipmi|isbi|icra|iros|rss|corl|neurips|icml|iclr|cvpr|iccv|aaai|tmi|tbme|tnsre|jbhi|tmc|t-ro|nature|science)\b[^\n]{0,35}\b(2019|2020|2021|2022|2023|2024)\b",
                ax_pub_text,
                re.I,
            ) and not re.search(r"\b(2025|2026)\b", ax_pub_text):
                conflict_old_year = True
                break
            if not venue:
                v, y, ev = extract_venue_year_from_text(ax_pub_text)
                if v and y in (2025, 2026):
                    venue, pub_year, venue_proof = v, y, f"arxiv_meta:{ev}"
        break

    if conflict_old_year:
        stats.inc("reject_pre2025")
        return

    # Step D: README own BibTeX & top header
    if not venue:
        bv, by, bt, bdoi = extract_venue_year_from_bibtex(bibtex_blocks, repo_name, desc)
        if bv and by in (2025, 2026):
            venue, pub_year, venue_proof = bv, by, f"readme_bibtex:{bv} {by}"
            if bt and not title:
                title = bt
            if bdoi and not doi:
                doi = bdoi
                # Also pull OA PDFs for BibTeX DOI!
                _, dy2, _, dpdfs2, _ = resolve_doi_via_unpaywall_crossref(bdoi)
                if dy2 and dy2 < 2025:
                    stats.inc("reject_pre2025")
                    return
                pdf_candidates.extend(dpdfs2)

    if not venue:
        header_text = f"{desc}\n{main_readme[:3600]}"
        rv, ry, ev = extract_venue_year_from_text(header_text)
        if rv and ry in (2025, 2026):
            venue, pub_year, venue_proof = rv, ry, f"readme_header:{ev}"

    # Pick best title so Crossref title lookup can work both for venue discovery AND PDF discovery!
    if not title:
        for b in bibtex_blocks[:2]:
            if b.get("title") and len(b["title"]) >= 16:
                title = b["title"]
                break
    if not title:
        title = ids["heading_title"]

    # Step E: Crossref exact-title promotion (for arXiv/README repos where author forgot to state venue!)
    # AND Crossref year-guard + Unpaywall OA PDF recovery when venue is already known!
    if title and len(title) >= 16 and not core.REJECT_TITLE_RE.search(title):
        want_venue_discovery = (not venue and (bool(matched_ax_meta) and matched_ax_meta.get("arxiv_year", 0) >= 2024 or bool(ids["pdf_urls"])))
        want_year_or_pdf = bool(venue) and (venue_proof.startswith("readme_") or not any("arxiv.org/pdf/" in u.lower() for u in pdf_candidates))
        if want_venue_discovery or want_year_or_pdf:
            cr_matches = crossref_by_title(title)
            for it in cr_matches:
                cy = crossref_extract_year(it)
                ct = it.get("container-title") or []
                cname = ct[0] if ct else ""
                cdoi = (it.get("DOI") or "").strip().lower()
                cv = map_venue_name(cname) or map_doi_to_venue(cdoi)
                if cv and cy and cy < 2025:
                    stats.inc("reject_cr_title_pre2025")
                    return
                if cv and cy in (2025, 2026):
                    if not venue:
                        venue, pub_year, venue_proof = cv, cy, f"crossref_title:{cname or cdoi}"
                        stats.inc("promoted_by_crossref_title")
                    if not doi and cdoi:
                        doi = cdoi
                    # If we still lack a working arXiv PDF, query Unpaywall on this Crossref DOI!
                    if cdoi and not any("arxiv.org/pdf/" in u.lower() for u in pdf_candidates):
                        if cdoi.startswith("10.1088/"):
                            pdf_candidates.append(f"https://iopscience.iop.org/article/{cdoi}/pdf")
                        uw = unpaywall_by_doi(cdoi)
                        if uw:
                            pdf_candidates.extend(extract_unpaywall_pdfs(uw))
                    break

    if not venue or pub_year not in (2025, 2026) or venue not in core.VENUE_TIERS:
        stats.inc("skip_no_verified_2025_2026_venue")
        return

    if matched_ax_meta and matched_ax_meta.get("arxiv_year", 2025) < 2024 and venue_proof.startswith("readme_"):
        stats.inc("reject_old_arxiv_readme_only")
        return

    if not title or len(title) < 14 or core.REJECT_TITLE_RE.search(title):
        stats.inc("skip_no_valid_title")
        return

    if venue not in core.PURE_BME_VENUES:
        if not core.BME_BROAD_FILTER_RE.search(f"{title} {desc} {abstract} {main_readme[:1500]}"):
            stats.inc("skip_non_bme_broad_venue")
            return

    pdf_url = pick_working_pdf_url(pdf_candidates)
    if not pdf_url:
        stats.inc("skip_no_working_pdf")
        return

    nt = core.norm_title(title)
    slug = core.make_slug(venue, pub_year, title)
    with dedup_lock:
        if repo_url in local_seen_repos or nt in local_seen_titles or slug in inflight_slugs:
            stats.inc("skip_dedup_pre_verify")
            return
        inflight_slugs.add(slug)

    final_theme = refine_hint_theme(hint_theme, title, abstract, desc)

    if dry_run:
        stats.inc("dry_run_candidates")
        log(f"[DRY-RUN HIT] {venue} ({pub_year}) | {final_theme} | {full_name} | {title[:70]} | pdf={pdf_url[:70]} | proof={venue_proof}")
        with dedup_lock:
            inflight_slugs.discard(slug)
        return

    stats.inc("verify_attempted")
    cand = {
        "title": title,
        "venue": venue,
        "pub_year": pub_year,
        "pdf_url": pdf_url,
        "doi": doi,
        "hint_repos": [repo_url],
        "hint_theme": final_theme,
        "abstract": abstract or desc,
    }

    try:
        with dedup_lock:
            snap_repos = set(local_seen_repos)
            snap_titles = set(local_seen_titles)
        rec = core.verify_and_store_seed(cand, "wave2_gapfill_gh", snap_repos, snap_titles)
        if rec:
            with dedup_lock:
                local_seen_repos.add(core.norm_repo(rec["repo_url"]))
                local_seen_titles.add(core.norm_title(rec["title"]))
            stats.record_seed(rec)
            log(
                f"VERIFIED [{stats.c['verified_seeds']}] {rec['venue']} ({rec['pub_year']}) "
                f"| {rec['hint_theme']} | {rec['repo_url']} | pages={rec['pdf_pages']} "
                f"code={rec['n_code_files']} | proof={venue_proof} | {rec['title'][:65]}"
            )
        else:
            stats.inc("verify_rejected_core")
    finally:
        with dedup_lock:
            inflight_slugs.discard(slug)


# ---------------------------------------------------------------------------
# 6. Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("wave2a", "wave2b"), default="wave2a", help="Query bank to run")
    ap.add_argument("--merge-summary", action="store_true", help="Merge into existing worker_wave2_gapfill_gh_summary.json")
    ap.add_argument("--max-queries", type=int, default=0, help="Limit number of GH search queries (0 = all)")
    ap.add_argument("--workers", type=int, default=8, help="Concurrent repo verification workers")
    ap.add_argument("--dry-run", action="store_true", help="Do not download PDFs or clone repos")
    args = ap.parse_args()

    core.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    gh_token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    bank = WAVE2B_QUERIES if args.mode == "wave2b" else WAVE2_QUERIES
    queries = bank[: args.max_queries] if args.max_queries > 0 else bank

    t0 = time.time()
    stats = Stats()
    dedup_lock = threading.Lock()
    local_seen_repos, local_seen_titles, _ = core.load_dedup_state()
    inflight_slugs: set[str] = set()
    dispatched_repos: set[str] = set()

    log(
        f"=== Starting Wave-2 Gap-Fill GH Harvester (4 Lagging Themes: T06/T09/T10/T08) | "
        f"queries={len(queries)} workers={args.workers} token={'YES' if gh_token else 'NO'} "
        f"existing_seeds_repos={len(local_seen_repos)} dry_run={args.dry_run} ==="
    )

    last_search = [0.0]
    futures: list[concurrent.futures.Future] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for qi, (hint_theme, q_core, per_page, page_num) in enumerate(queries, 1):
            if qi % 8 == 1 and qi > 1:
                r_disk, t_disk, _ = core.load_dedup_state()
                with dedup_lock:
                    local_seen_repos.update(r_disk)
                    local_seen_titles.update(t_disk)

            items = github_search_repos(q_core, per_page, page_num, gh_token, last_search)
            stats.inc("queries_executed")
            stats.inc("raw_items_returned", len(items))

            new_dispatched = 0
            for item in items:
                fn = (item.get("full_name") or "").lower()
                if not fn or fn in dispatched_repos:
                    continue
                dispatched_repos.add(fn)
                stats.inc("unique_repos_scanned")
                new_dispatched += 1
                fut = pool.submit(
                    process_repo_item,
                    item,
                    hint_theme,
                    stats,
                    dedup_lock,
                    local_seen_repos,
                    local_seen_titles,
                    inflight_slugs,
                    args.dry_run,
                )
                futures.append(fut)

            log(
                f"Query [{qi}/{len(queries)}] ({hint_theme}) dispatched={new_dispatched} "
                f"unique_total={stats.c['unique_repos_scanned']} verified_so_far={stats.c['verified_seeds']}"
            )

        log(f"All {len(queries)} Wave-2 GitHub queries complete. Waiting for {len(futures)} repo tasks to finish...")
        for fut in concurrent.futures.as_completed(futures):
            try:
                fut.result()
            except Exception as e:
                stats.inc("worker_exceptions")
                log(f"Worker exception: {e}")

    elapsed = round(time.time() - t0, 1)
    summary = {
        "worker": "wave2_gapfill_gh",
        "finished_utc": core.utc_now(),
        "elapsed_sec": elapsed,
        "dry_run": args.dry_run,
        "queries_executed": stats.c["queries_executed"],
        "raw_items_returned": stats.c["raw_items_returned"],
        "unique_repos_scanned": stats.c["unique_repos_scanned"],
        "repos_readme_fetched": stats.c["repos_readme_fetched"],
        "verify_attempted": stats.c["verify_attempted"],
        "verified_seeds": stats.c["verified_seeds"],
        "counters": dict(stats.c),
        "by_venue": dict(stats.by_venue.most_common()),
        "by_hint_theme": dict(stats.by_theme.most_common()),
        "by_pub_year": dict(stats.by_year),
        "seeds": stats.seeds,
    }
    if not args.dry_run:
        if args.merge_summary and SUMMARY_PATH.exists():
            try:
                prev = json.loads(SUMMARY_PATH.read_text())
                mc = Counter(prev.get("counters") or {})
                mc.update(stats.c)
                mv = Counter(prev.get("by_venue") or {})
                mv.update(stats.by_venue)
                mt = Counter(prev.get("by_hint_theme") or {})
                mt.update(stats.by_theme)
                my = Counter(prev.get("by_pub_year") or {})
                my.update(stats.by_year)
                seen_sl = {s["slug"] for s in (prev.get("seeds") or [])}
                mseeds = list(prev.get("seeds") or [])
                for s in stats.seeds:
                    if s["slug"] not in seen_sl:
                        seen_sl.add(s["slug"])
                        mseeds.append(s)
                summary = {
                    "worker": "wave2_gapfill_gh",
                    "finished_utc": core.utc_now(),
                    "elapsed_sec": round(float(prev.get("elapsed_sec") or 0) + elapsed, 1),
                    "dry_run": False,
                    "rounds": int(prev.get("rounds") or 1) + 1,
                    "queries_executed": int(prev.get("queries_executed") or 0) + stats.c["queries_executed"],
                    "raw_items_returned": int(prev.get("raw_items_returned") or 0) + stats.c["raw_items_returned"],
                    "unique_repos_scanned": int(prev.get("unique_repos_scanned") or 0) + stats.c["unique_repos_scanned"],
                    "repos_readme_fetched": int(prev.get("repos_readme_fetched") or 0) + stats.c["repos_readme_fetched"],
                    "verify_attempted": int(prev.get("verify_attempted") or 0) + stats.c["verify_attempted"],
                    "verified_seeds": len(mseeds),
                    "counters": dict(mc),
                    "by_venue": dict(mv.most_common()),
                    "by_hint_theme": dict(mt.most_common()),
                    "by_pub_year": dict(my),
                    "seeds": mseeds,
                }
            except Exception as e:
                log(f"Merge summary failed ({e}), writing standalone summary")
        SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    log(
        f"=== WAVE-2 FINISHED in {elapsed}s | unique_repos={stats.c['unique_repos_scanned']} "
        f"| verified_seeds={stats.c['verified_seeds']} | by_theme={dict(stats.by_theme)} ==="
    )


if __name__ == "__main__":
    main()
