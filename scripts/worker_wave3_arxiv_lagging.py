#!/usr/bin/env python3
"""Subagent 4 — Wave 3 Exclusive Polite arXiv Keyword Sweep for the 4 Lagging BME Themes (+ rPPG).

Queries export.arxiv.org directly by domain-specific engineering keywords for:
  - T06_CPS  (Cardiopulmonary Systems & Physiology-based Engineering)
  - T09_BRB  (Robotics, Biomechanics, Assistive & Augmentative Technologies)
  - T10_TDST (Therapeutic & Diagnostic Technologies)
  - T08_BSWS (Wearable Biomedical Sensors, Ubiquitous Computing, HMI & rPPG)
  - Bonus T07_NRE (Spike sorting / Neuropixels / DBS / TMS / Neuromodulation)

Guarantees:
  - Exclusive polite pacing: >= 4.2s between export.arxiv.org requests, graceful stop on persistent 429.
  - Strict 100% 2025-2026 top-venue proof in core.VENUE_TIERS (via arxiv:comment/journal_ref,
    arxiv:doi -> Crossref, linked GitHub README, or Crossref exact-title lookup).
  - Zero unaccepted preprints, zero workshops/demos/posters/under-review/pre-2025 papers.
  - Direct https://arxiv.org/pdf/<id>.pdf download + full PDF /URI GitHub extraction + two-way
    ownership verification via core.verify_and_store_seed(..., "wave3_arxiv_lagging", ...).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import html
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, "/data/shared/benchmarks/bme-bench/scripts")
import bme_harvest_core as core

LOG_PATH = core.LOGS_DIR / "worker_wave3_arxiv_lagging.log"
SUMMARY_PATH = core.LOGS_DIR / "worker_wave3_arxiv_lagging_summary.json"
POLITE_EMAIL = "bmebench@example.org"
API_HEADERS = {"User-Agent": f"BME-Bench-Wave3-ArXiv/1.0 (mailto:{POLITE_EMAIL})"}

ATOM_NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}

# ---------------------------------------------------------------------------
# 1. 38 Laser-Targeted arXiv Keyword Queries for the 4 Lagging Themes (+ rPPG + NRE bonus)
# ---------------------------------------------------------------------------
ARXIV_QUERIES: list[tuple[str, str, int]] = [
    # ==================== T06_CPS (9 queries) ====================
    ("T06_CPS", 'all:hemodynamics OR all:haemodynamics', 200),
    ("T06_CPS", 'all:"blood flow" AND (all:cardiac OR all:aortic OR all:coronary OR all:vascular OR all:arterial OR all:aneurysm)', 200),
    ("T06_CPS", 'all:"cardiac electrophysiology" OR all:myocardial OR all:"cardiac mechanics" OR all:"cardiac digital twin"', 200),
    ("T06_CPS", '(all:"fractional flow reserve" OR all:"wall shear stress" OR all:"coronary artery") AND (all:CFD OR all:simulation OR all:flow)', 200),
    ("T06_CPS", '(all:pulmonary OR all:respiratory OR all:lung OR all:airway OR all:ventilator) AND (all:mechanics OR all:airflow OR all:CFD OR all:simulation OR all:physiology)', 200),
    ("T06_CPS", '(all:atrial OR all:ventricular OR all:arrhythmia) AND (all:simulation OR all:electrophysiology OR all:ECGI OR all:inverse OR all:PINN)', 200),
    ("T06_CPS", 'all:"4D flow" AND (all:MRI OR all:aorta OR all:cardiac OR all:hemodynamic)', 200),
    ("T06_CPS", '(all:cardiovascular OR all:aorta OR all:aneurysm) AND (all:"physics-informed" OR all:PINN OR all:"neural operator" OR all:"finite element" OR all:FSI)', 200),
    ("T06_CPS", '(all:"heart valve" OR all:"left ventricle" OR all:coronary) AND (all:biomechanics OR all:simulation OR all:mechanics OR all:hemodynamic)', 200),

    # ==================== T09_BRB (10 queries) ====================
    ("T09_BRB", 'all:"surgical robot" OR all:"robot-assisted surgery" OR all:dVRK OR all:"da Vinci"', 200),
    ("T09_BRB", 'all:"continuum robot" OR all:"concentric tube" OR all:"catheter navigation" OR all:"needle steering"', 200),
    ("T09_BRB", '(all:laparoscopic OR all:endoscopic OR all:suturing) AND (all:robot OR all:control OR all:planning OR all:manipulation)', 200),
    ("T09_BRB", 'all:exoskeleton AND (all:control OR all:gait OR all:rehabilitation OR all:assistive OR all:walking)', 200),
    ("T09_BRB", '(all:prosthesis OR all:prosthetic OR all:orthosis) AND (all:control OR all:myoelectric OR all:gait OR all:rehabilitation)', 200),
    ("T09_BRB", 'all:biomechanics OR all:musculoskeletal OR all:OpenSim', 200),
    ("T09_BRB", '(all:"soft tissue" OR all:"organ deformation") AND (all:"finite element" OR all:FEM OR all:simulation OR all:surgery OR all:mechanics)', 200),
    ("T09_BRB", '(all:surgical OR all:surgery) AND (all:teleoperation OR all:haptic OR all:"force sensing" OR all:kinematics OR all:trajectory)', 200),
    ("T09_BRB", '(all:rehabilitation OR all:assistive) AND (all:robotic OR all:"wearable robot" OR all:"lower-limb" OR all:"upper-limb") AND (all:control OR all:gait)', 200),
    ("T09_BRB", '(all:catheter OR all:endoscope OR all:needle) AND (all:robot OR all:autonomous OR all:control OR all:steering OR all:insertion)', 200),

    # ==================== T10_TDST (9 queries) ====================
    ("T10_TDST", 'all:radiotherapy AND (all:dose OR all:IMRT OR all:VMAT OR all:planning OR all:optimization OR all:proton)', 200),
    ("T10_TDST", 'all:"radiation therapy" AND (all:dose OR all:planning OR all:optimization OR all:fluence)', 200),
    ("T10_TDST", 'all:"proton therapy" OR all:brachytherapy OR all:"dose prediction" OR all:"dose optimization"', 200),
    ("T10_TDST", 'all:"artificial pancreas" OR all:"automated insulin" OR all:"insulin delivery" OR all:"glucose control" OR all:"glycemic control"', 200),
    ("T10_TDST", '(all:anesthesia OR all:propofol OR all:vasopressor OR all:infusion) AND (all:"closed-loop" OR all:control OR all:MPC OR all:reinforcement)', 200),
    ("T10_TDST", 'all:"focused ultrasound" OR all:HIFU OR all:"thermal ablation" OR all:"radiofrequency ablation" OR all:photodynamic', 200),
    ("T10_TDST", '(all:"point-of-care" OR all:microfluidic OR all:biosensor) AND (all:diagnostic OR all:assay OR all:clinical)', 200),
    ("T10_TDST", '(all:dosimetry OR all:"treatment planning" OR all:"fluence map" OR all:"Monte Carlo") AND (all:radiotherapy OR all:radiation OR all:proton OR all:radionuclide)', 200),
    ("T10_TDST", '(all:pharmacokinetic OR all:pharmacodynamic OR all:"drug delivery") AND (all:control OR all:optimization OR all:dosing OR all:simulation)', 200),

    # ==================== T08_BSWS + rPPG (8 queries) ====================
    ("T08_BSWS", 'all:rPPG OR all:"remote photoplethysmography"', 200),
    ("T08_BSWS", '(all:"camera-based" OR all:"video-based" OR all:"non-contact" OR all:contactless) AND (all:"heart rate" OR all:"vital sign" OR all:"respiratory rate" OR all:"blood pressure")', 200),
    ("T08_BSWS", '(all:wearable OR all:smartwatch OR all:earable) AND (all:PPG OR all:ECG OR all:heart OR all:sleep OR all:health OR all:vital)', 200),
    ("T08_BSWS", 'all:"cuffless blood pressure" OR (all:"blood pressure estimation" AND (all:PPG OR all:ECG OR all:wearable))', 200),
    ("T08_BSWS", '(all:mmWave OR all:radar OR all:"Wi-Fi" OR all:acoustic) AND (all:"vital sign" OR all:"heart rate" OR all:breathing OR all:respiration OR all:ECG OR all:sleep)', 200),
    ("T08_BSWS", '(all:sEMG OR all:myoelectric) AND (all:wearable OR all:gesture OR all:interface OR all:prosthesis OR all:rehabilitation)', 200),
    ("T08_BSWS", '(all:PPG OR all:photoplethysmography) AND (all:wearable OR all:motion OR all:artifact OR all:SpO2 OR all:sleep OR all:atrial)', 200),
    ("T08_BSWS", '(all:"wearable sensor" OR all:"smart ring" OR all:"ear-EEG" OR all:"wrist-worn") AND (all:physiological OR all:health OR all:monitoring OR all:sleep OR all:gait)', 200),

    # ==================== Bonus T07_NRE (2 queries) ====================
    ("T07_NRE", 'all:"spike sorting" OR all:Neuropixels', 200),
    ("T07_NRE", 'all:"deep brain stimulation" OR all:"transcranial magnetic stimulation" OR all:neuromodulation', 200),
]

# Wave-3B: High-recall 2025+2026 comment/jref filtered + 2024-2026 all:github window (36 queries)
WAVE3B_QUERIES: list[tuple[str, str, int]] = [
    # --- Group 1: (co:2025 OR co:2026 OR jr:2025 OR jr:2026) pulls ALL 2025 & 2026 accepted papers! ---
    # T06_CPS (6)
    ("T06_CPS", '(all:hemodynamics OR all:haemodynamics OR all:"wall shear stress" OR all:"fractional flow reserve" OR all:"4D flow") AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 200),
    ("T06_CPS", '(all:"blood flow" OR all:aorta OR all:aortic OR all:aneurysm OR all:coronary) AND (all:CFD OR all:simulation OR all:hemodynamic OR all:PINN OR all:FSI OR all:flow) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 200),
    ("T06_CPS", '(all:"cardiac electrophysiology" OR all:"cardiac mechanics" OR all:"cardiac digital twin" OR all:myocardial OR all:ECGI) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 200),
    ("T06_CPS", '(all:atrial OR all:ventricular OR all:arrhythmia OR all:cardiac) AND (all:simulation OR all:electrophysiology OR all:biomechanics OR all:mechanics OR all:PINN) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 200),
    ("T06_CPS", '(all:pulmonary OR all:respiratory OR all:lung OR all:airway OR all:ventilator OR all:spirometry) AND (all:mechanics OR all:airflow OR all:CFD OR all:simulation OR all:physiology) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 200),
    ("T06_CPS", '(all:cardiovascular OR all:cardiac OR all:vascular) AND (all:"finite element" OR all:FEM OR all:"Navier-Stokes" OR all:SimVascular OR all:openCARP) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 200),
    # T09_BRB (5)
    ("T09_BRB", '(all:"surgical robot" OR all:"robot-assisted surgery" OR all:dVRK OR all:"da Vinci" OR all:suturing) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 200),
    ("T09_BRB", '(all:"continuum robot" OR all:"concentric tube" OR all:catheter OR all:"needle steering") AND (all:robot OR all:control OR all:planning OR all:kinematics OR all:surgical) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 200),
    ("T09_BRB", '(all:exoskeleton OR all:prosthesis OR all:prosthetic OR all:orthosis) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 200),
    ("T09_BRB", '(all:biomechanics OR all:musculoskeletal OR all:OpenSim OR all:"soft tissue" OR all:"organ deformation") AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 200),
    ("T09_BRB", '(all:laparoscopic OR all:endoscopic OR all:surgical) AND (all:robot OR all:teleoperation OR all:haptic OR all:control OR all:manipulation) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 200),
    # T10_TDST (5)
    ("T10_TDST", '(all:radiotherapy OR all:"radiation therapy" OR all:IMRT OR all:VMAT OR all:"proton therapy" OR all:brachytherapy) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 200),
    ("T10_TDST", '(all:"dose prediction" OR all:"dose optimization" OR all:dosimetry OR all:"treatment planning" OR all:"fluence map") AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 200),
    ("T10_TDST", '(all:"artificial pancreas" OR all:"automated insulin" OR all:"insulin delivery" OR all:"glucose control" OR all:glycemic OR all:"type 1 diabetes") AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 200),
    ("T10_TDST", '(all:anesthesia OR all:propofol OR all:vasopressor OR all:HIFU OR all:"focused ultrasound" OR all:"thermal ablation" OR all:ablation) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 200),
    ("T10_TDST", '(all:"point-of-care" OR all:microfluidic OR all:biosensor OR all:pharmacokinetic OR all:"drug delivery") AND (all:diagnostic OR all:clinical OR all:control OR all:optimization OR all:dosing) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 200),
    # T08_BSWS + rPPG (4)
    ("T08_BSWS", '(all:rPPG OR all:"remote photoplethysmography" OR all:"camera-based heart rate" OR all:"video-based heart rate" OR all:"non-contact heart rate") AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 200),
    ("T08_BSWS", '(all:wearable OR all:smartwatch OR all:earable OR all:"smart ring" OR all:"wrist-worn") AND (all:PPG OR all:ECG OR all:heart OR all:sleep OR all:health OR all:vital OR all:gait OR all:IMU) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 200),
    ("T08_BSWS", '(all:"cuffless blood pressure" OR all:"blood pressure estimation" OR all:PPG OR all:photoplethysmography) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 200),
    ("T08_BSWS", '(all:mmWave OR all:radar OR all:acoustic OR all:"Wi-Fi" OR all:sEMG OR all:myoelectric) AND (all:"vital sign" OR all:"heart rate" OR all:respiration OR all:breathing OR all:ECG OR all:sleep OR all:gesture OR all:wearable) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 200),

    # --- Group 2: 2024-06 to 2026-04 window with explicit all:github (verified via README/Crossref!) ---
    # T06_CPS (4)
    ("T06_CPS", '(all:hemodynamics OR all:haemodynamics OR all:"blood flow" OR all:"wall shear stress" OR all:"4D flow") AND all:github AND submittedDate:[202406010000 TO 202604010000]', 200),
    ("T06_CPS", '(all:"cardiac electrophysiology" OR all:"cardiac mechanics" OR all:"cardiac digital twin" OR all:myocardial OR all:ECGI OR all:arrhythmia) AND all:github AND submittedDate:[202406010000 TO 202604010000]', 200),
    ("T06_CPS", '(all:aorta OR all:aortic OR all:coronary OR all:aneurysm OR all:cardiovascular) AND (all:CFD OR all:simulation OR all:flow OR all:mechanics OR all:PINN) AND all:github AND submittedDate:[202406010000 TO 202604010000]', 200),
    ("T06_CPS", '(all:pulmonary OR all:respiratory OR all:lung OR all:ventilator OR all:airway) AND (all:mechanics OR all:simulation OR all:airflow OR all:physiology) AND all:github AND submittedDate:[202406010000 TO 202604010000]', 200),
    # T09_BRB (4)
    ("T09_BRB", '(all:"surgical robot" OR all:"robot-assisted surgery" OR all:dVRK OR all:"da Vinci" OR all:suturing) AND all:github AND submittedDate:[202406010000 TO 202604010000]', 200),
    ("T09_BRB", '(all:"continuum robot" OR all:"concentric tube" OR all:catheter OR all:"needle steering") AND all:github AND submittedDate:[202406010000 TO 202604010000]', 200),
    ("T09_BRB", '(all:exoskeleton OR all:prosthesis OR all:prosthetic OR all:orthosis) AND all:github AND submittedDate:[202406010000 TO 202604010000]', 200),
    ("T09_BRB", '(all:biomechanics OR all:musculoskeletal OR all:OpenSim OR all:"soft tissue") AND all:github AND submittedDate:[202406010000 TO 202604010000]', 200),
    # T10_TDST (4)
    ("T10_TDST", '(all:radiotherapy OR all:"radiation therapy" OR all:IMRT OR all:VMAT OR all:"proton therapy" OR all:brachytherapy) AND all:github AND submittedDate:[202406010000 TO 202604010000]', 200),
    ("T10_TDST", '(all:"dose prediction" OR all:"dose optimization" OR all:dosimetry OR all:"treatment planning") AND all:github AND submittedDate:[202406010000 TO 202604010000]', 200),
    ("T10_TDST", '(all:"artificial pancreas" OR all:insulin OR all:glycemic OR all:anesthesia OR all:propofol OR all:vasopressor) AND all:github AND submittedDate:[202406010000 TO 202604010000]', 200),
    ("T10_TDST", '(all:HIFU OR all:"focused ultrasound" OR all:"thermal ablation" OR all:ablation OR all:microfluidic OR all:pharmacokinetic) AND all:github AND submittedDate:[202406010000 TO 202604010000]', 200),
    # T08_BSWS + rPPG (4)
    ("T08_BSWS", '(all:rPPG OR all:"remote photoplethysmography") AND all:github AND submittedDate:[202406010000 TO 202604010000]', 200),
    ("T08_BSWS", '(all:wearable OR all:smartwatch OR all:earable) AND (all:PPG OR all:ECG OR all:heart OR all:sleep OR all:health OR all:vital) AND all:github AND submittedDate:[202406010000 TO 202604010000]', 200),
    ("T08_BSWS", '(all:"blood pressure" OR all:PPG OR all:photoplethysmography OR all:"sleep staging") AND all:github AND submittedDate:[202406010000 TO 202604010000]', 200),
    ("T08_BSWS", '(all:mmWave OR all:radar OR all:acoustic OR all:sEMG OR all:myoelectric) AND (all:"vital sign" OR all:"heart rate" OR all:breathing OR all:respiration OR all:wearable OR all:gesture) AND all:github AND submittedDate:[202406010000 TO 202604010000]', 200),
]

# ---------------------------------------------------------------------------
# 2. Full 71-Venue Canonical Registry & Strict 2025-2026 Venue Matching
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
        rf"(?:(?P<v1>{_vpat})[^\n]{{0,48}}?(?:\b(?P<y1>2025|2026)\b|'(?P<ys1>25|26)\b)|"
        rf"\b(?P<y2>2025|2026)\b[^\n]{{0,36}}?(?P<v2>{_vpat}))",
        re.I,
    )
    COMPILED_VENUE_YEAR.append((_vname, _pat))

# Also match venue-only when arXiv submission year is 2025/2026 AND comment explicitly says "Accepted to/at/by <Venue>" or "Published in <Venue>"
EXPLICIT_ACCEPT_NOYEAR_RE: list[tuple[str, re.Pattern]] = []
for _vname, _vpat in UNAMBIGUOUS_VENUE_PATTERNS:
    _pat = re.compile(
        rf"(?:accepted|published|to\s+appear|appearing|appears|forthcoming|early\s+accept)\s+"
        rf"(?:in|at|by|to|for)\s+(?:the\s+)?(?:proceedings\s+of\s+(?:the\s+)?)?(?:{_vpat})",
        re.I,
    )
    EXPLICIT_ACCEPT_NOYEAR_RE.append((_vname, _pat))

EXPLICIT_AMBIGUOUS_VENUE_RE = re.compile(
    r"(?:published|accepted|appearing|appears|forthcoming)\s+(?:in|at|by|to)\s+"
    r"(?:the\s+journal\s+)?(?P<venue>Bioinformatics|Optica|Nature|Science|Cell)\b"
    r"(?!\s+(?:Reviews|Communications|Methods|Biotechnology|Medicine|Photonics|Biomedical|Machine|Computational|Advances|Robotics|Translational|Systems|Reports|Biology|Scientific))"
    r"[^\n]{0,35}?\b(?P<year>2025|2026)\b",
    re.I,
)

# Strictly reject workshops, demos, posters, under-review, submitted-to, challenges, tutorials
NEG_VENUE_CTX_RE = re.compile(
    r"\b(under\s+review|submitted\s+to|in\s+review|under\s+revision|preprint\s+submitted|"
    r"to\s+be\s+submitted|rejected|workshop|challenge|tutorial|hackathon|summer\s+school|"
    r"extended\s+abstract|abstract\s+only|short\s+paper|demo\b|demonstration\s+track|"
    r"poster\b|doctoral\s+consortium|late[- ]breaking|work[- ]in[- ]progress|"
    r"unofficial|reimplementation|reproduction\s+of|baseline|adapted\s+from|"
    r"based\s+on|built\s+(?:on|upon)|inspired\s+by|compared\s+with|previously\s+published|"
    r"leaderboard|grand\s+challenge|satellite\s+event|special\s+session|mini-symposium|"
    r"art\s+gallery|sketches|emerging\s+technologies)\b",
    re.I,
)

CODE_SIGNAL_RE = re.compile(
    r"(github\.com/|gitlab\.com/|\.github\.io|source\s+code|our\s+code|code\s+(?:is|will\s+be)\s+(?:publicly\s+)?available|"
    r"open[- ]source|implementation\s+(?:is|will\s+be)\s+available|publicly\s+available\s+at|repository|toolkit|software\s+package)",
    re.I,
)


# ---------------------------------------------------------------------------
# 3. Helpers: Logging, Polite arXiv Client, Crossref Client, README/Project Scraper
# ---------------------------------------------------------------------------
log_lock = threading.Lock()
cr_lock = threading.Lock()
cr_last = [0.0]
pdf_pace_lock = threading.Lock()
pdf_pace_last = [0.0]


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


def map_venue_name(raw_name: str) -> str:
    if not raw_name:
        return ""
    s = html.unescape(raw_name).strip()
    if s in core.VENUE_TIERS:
        return s
    if re.search(r"\b(workshop|challenge|review|reviews|reports|letters|abstract|erratum|supplement|corrigendum|art gallery|poster|posters|demo|talks|sketches|courses|emerging technologies)\b", s, re.I):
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


def extract_venue_year_from_text(text: str, fallback_year: int = 0) -> tuple[str, int, str]:
    if not text:
        return "", 0, ""
    clean = re.sub(r"https?://\S+", " ", text)
    for vname, pat in COMPILED_VENUE_YEAR:
        for m in pat.finditer(clean):
            s, e = m.start(), m.end()
            ctx = clean[max(0, s - 110) : min(len(clean), e + 80)]
            if NEG_VENUE_CTX_RE.search(ctx):
                continue
            y_str = m.group("y1") or m.group("y2") or ""
            ys = m.group("ys1") or ""
            if not y_str and ys:
                y_str = "20" + ys
            if y_str not in ("2025", "2026"):
                continue
            near = clean[max(0, s - 12) : min(len(clean), e + 12)]
            if re.search(r"(?:MICCAI|MIDL|IPMI|ISBI|ICRA|IROS|NeurIPS|ICML|ICLR|CVPR|ICCV|AAAI|TMI|TBME|TNSRE|JBHI|TMC|T-RO)\s*['\-]?(?:20)?(19|20|21|22|23|24)\b", near, re.I):
                continue
            return vname, int(y_str), m.group(0)[:80]

    for m in EXPLICIT_AMBIGUOUS_VENUE_RE.finditer(clean):
        ctx = clean[max(0, m.start() - 80) : min(len(clean), m.end() + 60)]
        if NEG_VENUE_CTX_RE.search(ctx):
            continue
        v = map_venue_name(m.group("venue"))
        y = int(m.group("year"))
        if v and y in (2025, 2026):
            return v, y, m.group(0)[:80]

    # If arXiv itself was submitted in 2025/2026 and comment explicitly says "Accepted in/to <Venue>" without repeating year
    if fallback_year in (2025, 2026) and not re.search(r"\b(2019|2020|2021|2022|2023|2024)\b", clean):
        for vname, pat in EXPLICIT_ACCEPT_NOYEAR_RE:
            m = pat.search(clean)
            if m:
                ctx = clean[max(0, m.start() - 60) : min(len(clean), m.end() + 60)]
                if NEG_VENUE_CTX_RE.search(ctx):
                    continue
                return vname, fallback_year, m.group(0)[:80]

    return "", 0, ""


def crossref_extract_year(item: dict[str, Any]) -> int:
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


def paced_crossref(url: str) -> dict | None:
    for attempt in range(2):
        with cr_lock:
            wait = 0.35 - (time.time() - cr_last[0])
            if wait > 0:
                time.sleep(wait)
            cr_last[0] = time.time()
        res = core.fetch_json(url, headers=API_HEADERS, timeout=16)
        if isinstance(res, dict):
            return res
        if attempt == 0:
            time.sleep(1.5)
    return None


def crossref_by_doi(doi: str) -> dict[str, Any] | None:
    d = doi.strip().lower()
    url = f"https://api.crossref.org/works/{urllib.parse.quote(d, safe='/')}"
    res = paced_crossref(url)
    return res["message"] if isinstance(res, dict) and isinstance(res.get("message"), dict) else None


def crossref_by_title(title: str) -> list[dict[str, Any]]:
    q = re.sub(r"\s+", " ", title).strip()[:200]
    if len(q) < 15:
        return []
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode({"query.title": q, "rows": 4})
    res = paced_crossref(url)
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
            if jacc >= 0.80 and len(tw & ww) >= 3:
                matched.append(it)
    return matched


def fetch_github_readme_by_url(repo_url: str) -> str:
    m = re.match(r"https://github\.com/([^/]+/[^/]+)$", repo_url, re.I)
    if not m:
        return ""
    fn = m.group(1)
    for br in ("main", "master"):
        for fname in ("README.md", "readme.md"):
            url = f"https://raw.githubusercontent.com/{fn}/{br}/{fname}"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": core.UA})
                with urllib.request.urlopen(req, timeout=8) as r:
                    data = r.read(100_000)
                    if data:
                        return data.decode("utf-8", errors="ignore")
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    continue
                return ""
            except Exception:
                return ""
    return ""


def scrape_github_from_project_page(page_url: str) -> list[str]:
    repos: list[str] = []
    try:
        req = urllib.request.Request(page_url, headers={"User-Agent": core.UA})
        with urllib.request.urlopen(req, timeout=8) as r:
            body = r.read(120_000).decode("utf-8", errors="ignore")
        for m in re.finditer(r"https?://(?:www\.)?(github\.com|gitlab\.com)/([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+)", body, re.I):
            nr = core.norm_repo(f"https://{m.group(1)}/{m.group(2)}/{m.group(3)}")
            if nr and nr not in repos:
                owner = nr.split("/")[3]
                if owner not in core.BLOCKED_OWNERS and f"{owner}/{nr.split('/')[4]}" not in core.BLOCKED_REPOS:
                    repos.append(nr)
    except Exception:
        pass
    return repos[:3]


def fetch_arxiv_query(search_query: str, max_results: int, last_req: list[float]) -> tuple[list[dict[str, Any]], bool]:
    """Polite export.arxiv.org query (>= 4.2s gap). Returns (entries, persistent_429)."""
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode({
        "search_query": search_query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    })
    backoffs = [20.0, 45.0, 90.0]
    for attempt in range(4):
        elapsed = time.time() - last_req[0]
        if elapsed < 4.2:
            time.sleep(4.2 - elapsed)
        last_req[0] = time.time()
        try:
            req = urllib.request.Request(url, headers=API_HEADERS)
            with urllib.request.urlopen(req, timeout=30) as r:
                xml_bytes = r.read(8 * 1024 * 1024)
            root = ET.fromstring(xml_bytes)
            entries: list[dict[str, Any]] = []
            for ent in root.findall("a:entry", ATOM_NS):
                raw_id = (ent.findtext("a:id", "", ATOM_NS) or "").strip()
                m = re.search(r"arxiv\.org/abs/([0-9]{4}\.[0-9]{4,5})", raw_id)
                if not m:
                    continue
                aid = m.group(1)
                title = re.sub(r"\s+", " ", (ent.findtext("a:title", "", ATOM_NS) or "")).strip()
                summary = re.sub(r"\s+", " ", (ent.findtext("a:summary", "", ATOM_NS) or "")).strip()
                published = (ent.findtext("a:published", "", ATOM_NS) or "").strip()
                updated = (ent.findtext("a:updated", "", ATOM_NS) or "").strip()
                comment = re.sub(r"\s+", " ", (ent.findtext("x:comment", "", ATOM_NS) or "")).strip()
                jref = re.sub(r"\s+", " ", (ent.findtext("x:journal_ref", "", ATOM_NS) or "")).strip()
                doi = (ent.findtext("x:doi", "", ATOM_NS) or "").strip().lower()
                if doi.startswith("10.48550/"):
                    doi = ""
                pub_yr = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else 0
                upd_yr = int(updated[:4]) if len(updated) >= 4 and updated[:4].isdigit() else 0
                entries.append({
                    "arxiv_id": aid,
                    "title": html.unescape(title),
                    "summary": html.unescape(summary),
                    "published": published,
                    "updated": updated,
                    "pub_yr": pub_yr,
                    "upd_yr": upd_yr,
                    "comment": html.unescape(comment),
                    "jref": html.unescape(jref),
                    "doi": doi,
                    "pdf_url": f"https://arxiv.org/pdf/{aid}.pdf",
                })
            log(f"arXiv ok: got={len(entries)} | q={search_query[:90]}")
            return entries, False
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                if attempt < len(backoffs):
                    sl = backoffs[attempt]
                    log(f"arXiv HTTP {e.code} (attempt {attempt+1}), backing off {sl:.0f}s | q={search_query[:70]}")
                    time.sleep(sl)
                    continue
                log(f"arXiv persistent HTTP {e.code} after retries | q={search_query[:70]}")
                return [], True
            log(f"arXiv HTTP {e.code} error | q={search_query[:70]}")
            return [], False
        except Exception as e:
            log(f"arXiv err ({e}) attempt {attempt+1} | q={search_query[:70]}")
            if attempt < 2:
                time.sleep(8.0)
                continue
            return [], False
    return [], True


def refine_hint_theme(default_theme: str, title: str, abstract: str) -> str:
    blob = f"{title} {abstract[:900]}".lower()
    if re.search(r"\b(rppg|remote photoplethysmography|camera-based heart rate|video-based heart rate|non-contact heart rate|contactless vital|cuffless blood pressure|smartwatch|earable|mmwave|wearable ppg|wearable sensor|wrist-worn|smart ring)\b", blob):
        return "T08_BSWS"
    if re.search(r"\b(radiotherap|radiation therapy|imrt|vmat|proton therapy|brachytherap|fluence map|dosimetr|dose prediction|dose optimization|treatment planning|artificial pancreas|automated insulin|insulin delivery|glycemic control|glucose control|anesthesia|propofol|vasopressor|hifu|focused ultrasound|thermal ablation|radiofrequency ablation|photodynamic|point-of-care|microfluidic|biosensor|pharmacokinetic)\b", blob):
        return "T10_TDST"
    if re.search(r"\b(hemodynamic|haemodynamic|blood flow|wall shear stress|fractional flow reserve|ffr\b|4d flow|aortic|aorta|aneurysm|coronary|cardiac electrophysiology|cardiac digital twin|cardiac mechanics|myocardi|arrhythmia|ecgi|pulmonary|respiratory mechanics|airway|ventilator|cardiovascular cfd)\b", blob):
        return "T06_CPS"
    if re.search(r"\b(surgical robot|robot-assisted surgery|dvrk|da vinci|continuum robot|concentric tube|catheter navigation|needle steering|suturing|exoskeleton|prosthes|orthos|opensim|musculoskeletal|biomechanic|soft tissue|organ deformation|laparoscop|endoscop|teleoperation|rehabilitation robot)\b", blob):
        return "T09_BRB"
    if re.search(r"\b(spike sorting|neuropixels|deep brain stimulation|transcranial magnetic stimulation|neuromodulation|brain-computer interface|\bbci\b)\b", blob):
        return "T07_NRE"
    return default_theme


# ---------------------------------------------------------------------------
# 4. Entry Verifier & Stats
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

    def record_seed(self, rec: dict[str, Any], is_rppg: bool) -> None:
        with self.lock:
            self.c["verified_seeds"] += 1
            if is_rppg:
                self.c["verified_rppg_seeds"] += 1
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
                "is_rppg": is_rppg,
                "repo_url": rec["repo_url"],
                "paper_url": rec["paper_url"],
                "pdf_pages": rec["pdf_pages"],
                "n_code_files": rec["n_code_files"],
            })


def process_arxiv_entry(
    ent: dict[str, Any],
    hint_theme: str,
    stats: Stats,
    dedup_lock: threading.Lock,
    local_seen_repos: set[str],
    local_seen_titles: set[str],
    inflight_slugs: set[str],
    dry_run: bool = False,
) -> None:
    title = ent["title"]
    summary = ent["summary"]
    comment = ent["comment"]
    jref = ent["jref"]
    doi = ent["doi"]
    pub_yr = ent["pub_yr"]
    upd_yr = ent["upd_yr"]

    if not title or len(title) < 14 or core.REJECT_TITLE_RE.search(title):
        stats.inc("skip_bad_title")
        return

    # Skip ancient preprints (never updated since < 2024 and no 2025/2026 mention in comment/jref)
    if max(pub_yr, upd_yr) < 2024 and not re.search(r"\b(2025|2026)\b", f"{jref} {comment}"):
        stats.inc("skip_old_pre2024")
        return

    nt = core.norm_title(title)
    with dedup_lock:
        if nt in local_seen_titles:
            stats.inc("skip_already_seen_title")
            return

    # Extract any hint repos from summary + comment (+ github.io project pages)
    text_blob = f"{comment}\n{summary}"
    hint_repos: list[str] = []
    for m in re.finditer(r"https?://(?:www\.)?(github\.com|gitlab\.com)/([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+)", text_blob, re.I):
        nr = core.norm_repo(f"https://{m.group(1)}/{m.group(2)}/{m.group(3)}")
        if nr and nr not in hint_repos:
            hint_repos.append(nr)

    if not hint_repos:
        for pm in re.finditer(r"https?://[A-Za-z0-9_\-]+\.github\.io/[^\s\)\]\}\"'<>]*", text_blob, re.I):
            pu = pm.group(0).rstrip(".,;:)]}'\"")
            scraped = scrape_github_from_project_page(pu)
            if scraped:
                stats.inc("project_page_repo_found")
                hint_repos.extend(r for r in scraped if r not in hint_repos)
                break

    # -----------------------------------------------------------------------
    # Strict 2025-2026 Venue Proof (4 paths, zero unaccepted preprints!)
    # -----------------------------------------------------------------------
    venue = ""
    pub_year = 0
    proof = ""

    # Path 1: arxiv:journal_ref + arxiv:comment
    meta_text = f"{jref}\n{comment}".strip()
    if meta_text:
        # Reject immediately if comment/jref proves acceptance/publication in <= 2024 (and not 2025/2026)
        if re.search(
            r"(?:accepted|published|appear|proceedings|miccai|midl|ipmi|isbi|icra|iros|rss|corl|neurips|icml|iclr|cvpr|iccv|aaai|tmi|tbme|tnsre|jbhi|tmc|t-ro|nature|science)\b[^\n]{0,35}\b(2019|2020|2021|2022|2023|2024)\b",
            meta_text,
            re.I,
        ) and not re.search(r"\b(2025|2026)\b", meta_text):
            stats.inc("reject_pre2025_comment")
            return
        v, y, ev = extract_venue_year_from_text(meta_text, fallback_year=pub_yr)
        if v and y in (2025, 2026):
            venue, pub_year, proof = v, y, f"arxiv_meta:{ev}"

    # Path 2: arxiv:doi -> Crossref DOI lookup
    if not venue and doi:
        cr = crossref_by_doi(doi)
        if cr:
            cy = crossref_extract_year(cr)
            if cy and cy < 2025:
                stats.inc("reject_pre2025_doi")
                return
            ct = cr.get("container-title") or []
            cname = ct[0] if ct else ""
            cv = map_venue_name(cname) or map_doi_to_venue(doi)
            if cv and cy in (2025, 2026):
                venue, pub_year, proof = cv, cy, f"crossref_doi:{cname or doi}"

    # Path 3: Linked GitHub repo README check (super fast, catches updated READMEs!)
    if not venue and hint_repos and pub_yr >= 2024:
        for hr in hint_repos[:1]:
            if "github.com/" not in hr:
                continue
            rm = fetch_github_readme_by_url(hr)
            if not rm:
                continue
            # Cut before references/acknowledgements
            cut = re.search(r"\n#{1,3}\s+(?:acknowledg?ments?|references|related\s+work|baselines?|license)\b", rm[400:], re.I)
            rm_head = rm[: 400 + cut.start()] if cut else rm
            # Reject multi-paper hubs & multi-paper lab news lists
            if len(re.findall(r"arxiv\.org/(?:abs|pdf)/[0-9]{4}\.[0-9]{4,5}", rm_head[:7000])) >= 4:
                continue
            if len(re.findall(r"\[\s*(?:MICCAI|CVPR|ICCV|NeurIPS|ICML|ICLR|AAAI|ICRA|IROS)\s*['\-]?\s*202[0-6]", rm_head[:4000], re.I)) >= 3:
                continue
            v, y, ev = extract_venue_year_from_text(rm_head[:3600])
            if v and y in (2025, 2026):
                venue, pub_year, proof = v, y, f"gh_readme:{ev}"
                stats.inc("promoted_by_gh_readme")
                break

    # Path 4: Crossref exact-title promotion (ONLY for 2024-2026 entries with code/repo signal!)
    if not venue and pub_yr >= 2024 and (hint_repos or CODE_SIGNAL_RE.search(text_blob)):
        cr_hits = crossref_by_title(title)
        for it in cr_hits:
            cy = crossref_extract_year(it)
            ct = it.get("container-title") or []
            cname = ct[0] if ct else ""
            cdoi = (it.get("DOI") or "").strip().lower()
            cv = map_venue_name(cname) or map_doi_to_venue(cdoi)
            if cv and cy and cy < 2025:
                stats.inc("reject_pre2025_cr_title")
                return
            if cv and cy in (2025, 2026):
                venue, pub_year, proof = cv, cy, f"crossref_title:{cname or cdoi}"
                if not doi and cdoi:
                    doi = cdoi
                stats.inc("promoted_by_crossref_title")
                break

    if not venue or pub_year not in (2025, 2026) or venue not in core.VENUE_TIERS:
        stats.inc("skip_no_verified_2025_2026_venue")
        return

    # Broad venue BME pre-filter BEFORE downloading PDF
    if venue not in core.PURE_BME_VENUES:
        if not core.BME_BROAD_FILTER_RE.search(f"{title} {summary}"):
            stats.inc("skip_non_bme_broad_venue")
            return

    slug = core.make_slug(venue, pub_year, title)
    with dedup_lock:
        if nt in local_seen_titles or slug in inflight_slugs:
            stats.inc("skip_dedup_pre_verify")
            return
        if hint_repos and all(hr in local_seen_repos for hr in hint_repos):
            stats.inc("skip_already_seen_repo")
            return
        inflight_slugs.add(slug)

    final_theme = refine_hint_theme(hint_theme, title, summary)
    is_rppg = bool(re.search(r"\b(rppg|remote photoplethysmograph|camera[- ]based heart rate|video[- ]based heart rate|non[- ]contact photoplethysmograph)\b", f"{title} {summary}", re.I))

    if dry_run:
        stats.inc("dry_run_candidates")
        log(f"[DRY-RUN HIT] {venue} ({pub_year}) | {final_theme} | ax={ent['arxiv_id']} | hints={len(hint_repos)} | proof={proof} | {title[:70]}")
        with dedup_lock:
            inflight_slugs.discard(slug)
        return

    stats.inc("verify_attempted")
    cand = {
        "title": title,
        "venue": venue,
        "pub_year": pub_year,
        "pdf_url": ent["pdf_url"],
        "doi": doi,
        "hint_repos": hint_repos,
        "hint_theme": final_theme,
        "abstract": summary,
    }

    try:
        # Gentle pace on arxiv.org/pdf downloads so we never burst arXiv
        with pdf_pace_lock:
            w = 0.65 - (time.time() - pdf_pace_last[0])
            if w > 0:
                time.sleep(w)
            pdf_pace_last[0] = time.time()

        with dedup_lock:
            snap_repos = set(local_seen_repos)
            snap_titles = set(local_seen_titles)
        rec = core.verify_and_store_seed(cand, "wave3_arxiv_lagging", snap_repos, snap_titles)
        if rec:
            with dedup_lock:
                local_seen_repos.add(core.norm_repo(rec["repo_url"]))
                local_seen_titles.add(core.norm_title(rec["title"]))
            stats.record_seed(rec, is_rppg)
            log(
                f"VERIFIED [{stats.c['verified_seeds']}] {rec['venue']} ({rec['pub_year']}) "
                f"| {rec['hint_theme']}{'|rPPG' if is_rppg else ''} | {rec['repo_url']} "
                f"| pages={rec['pdf_pages']} code={rec['n_code_files']} | proof={proof} | {rec['title'][:65]}"
            )
        else:
            stats.inc("verify_rejected_core")
    finally:
        with dedup_lock:
            inflight_slugs.discard(slug)


# ---------------------------------------------------------------------------
# 5. Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("wave3a", "wave3b"), default="wave3a", help="Query bank to run")
    ap.add_argument("--merge-summary", action="store_true", help="Merge stats into worker_wave3_arxiv_lagging_summary.json")
    ap.add_argument("--max-queries", type=int, default=0, help="Limit number of arXiv queries (0 = all)")
    ap.add_argument("--workers", type=int, default=6, help="Concurrent verification workers")
    ap.add_argument("--dry-run", action="store_true", help="Do not download PDFs or clone repos")
    args = ap.parse_args()

    core.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    bank = WAVE3B_QUERIES if args.mode == "wave3b" else ARXIV_QUERIES
    queries = bank[: args.max_queries] if args.max_queries > 0 else bank

    t0 = time.time()
    stats = Stats()
    dedup_lock = threading.Lock()
    local_seen_repos, local_seen_titles, _ = core.load_dedup_state()
    inflight_slugs: set[str] = set()
    dispatched_aids: set[str] = set()

    log(
        f"=== Starting Wave-3 Exclusive Polite arXiv Sweep (4 Lagging Themes + rPPG) | "
        f"queries={len(queries)} workers={args.workers} existing_seeds={len(local_seen_titles)} dry_run={args.dry_run} ==="
    )

    last_req = [0.0]
    consec_429 = 0
    stopped_on_429 = False
    futures: list[concurrent.futures.Future] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for qi, (hint_theme, q_str, max_res) in enumerate(queries, 1):
            if qi % 6 == 1 and qi > 1:
                r_disk, t_disk, _ = core.load_dedup_state()
                with dedup_lock:
                    local_seen_repos.update(r_disk)
                    local_seen_titles.update(t_disk)

            entries, hit_429 = fetch_arxiv_query(q_str, max_res, last_req)
            stats.inc("queries_executed")
            if hit_429:
                consec_429 += 1
                stats.inc("persistent_429_queries")
                if consec_429 >= 2:
                    log("Stopping arXiv queries cleanly due to 2 consecutive persistent 429 responses.")
                    stopped_on_429 = True
                    break
                continue
            consec_429 = 0
            stats.inc("raw_entries_returned", len(entries))

            new_disp = 0
            for ent in entries:
                aid = ent["arxiv_id"]
                if aid in dispatched_aids:
                    continue
                dispatched_aids.add(aid)
                stats.inc("unique_arxiv_entries")
                new_disp += 1
                fut = pool.submit(
                    process_arxiv_entry,
                    ent,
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
                f"Query [{qi}/{len(queries)}] ({hint_theme}) dispatched={new_disp} "
                f"unique_arxiv={stats.c['unique_arxiv_entries']} verified_so_far={stats.c['verified_seeds']}"
            )

        log(f"arXiv queries finished (stopped_on_429={stopped_on_429}). Draining {len(futures)} entry tasks...")
        for fut in concurrent.futures.as_completed(futures):
            try:
                fut.result()
            except Exception as e:
                stats.inc("worker_exceptions")
                log(f"Worker exception: {e}")

    elapsed = round(time.time() - t0, 1)
    summary = {
        "worker": "wave3_arxiv_lagging",
        "finished_utc": core.utc_now(),
        "elapsed_sec": elapsed,
        "dry_run": args.dry_run,
        "stopped_on_429": stopped_on_429,
        "queries_executed": stats.c["queries_executed"],
        "raw_entries_returned": stats.c["raw_entries_returned"],
        "unique_arxiv_entries": stats.c["unique_arxiv_entries"],
        "verify_attempted": stats.c["verify_attempted"],
        "verified_seeds": stats.c["verified_seeds"],
        "verified_rppg_seeds": stats.c["verified_rppg_seeds"],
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
                    "worker": "wave3_arxiv_lagging",
                    "finished_utc": core.utc_now(),
                    "elapsed_sec": round(float(prev.get("elapsed_sec") or 0) + elapsed, 1),
                    "dry_run": False,
                    "rounds": int(prev.get("rounds") or 1) + 1,
                    "stopped_on_429": stopped_on_429,
                    "queries_executed": int(prev.get("queries_executed") or 0) + stats.c["queries_executed"],
                    "raw_entries_returned": int(prev.get("raw_entries_returned") or 0) + stats.c["raw_entries_returned"],
                    "unique_arxiv_entries": int(prev.get("unique_arxiv_entries") or 0) + stats.c["unique_arxiv_entries"],
                    "verify_attempted": int(prev.get("verify_attempted") or 0) + stats.c["verify_attempted"],
                    "verified_seeds": len(mseeds),
                    "verified_rppg_seeds": sum(1 for s in mseeds if s.get("is_rppg")),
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
        f"=== WAVE-3 FINISHED in {elapsed}s | unique_arxiv={stats.c['unique_arxiv_entries']} "
        f"| verified_seeds={stats.c['verified_seeds']} (rPPG={stats.c['verified_rppg_seeds']}) "
        f"| by_theme={dict(stats.by_theme)} ==="
    )


if __name__ == "__main__":
    main()
