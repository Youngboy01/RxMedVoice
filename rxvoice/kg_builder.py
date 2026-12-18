"""
kg_builder.py
Offline Clinical Knowledge Graph compiler for RxVoice.
Builds and validates data/pharmacy_kg.json (schema_version 1.0, < 100 KB)
from curated clinical seeds, pluggable DDI adapters, ISMP + precomputed POCA
LASA edges, and optional live RxNorm / RxClass / openFDA / MedlinePlus enrichment.
"""

from __future__ import annotations

import csv
import html
import json
import re
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from .knowledge_graph import (
    VALID_PHONETIC_STATUSES,
    PharmacyKG,
    _phonetic_key,
    poca_similarity,
    validate_kg_schema,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# ---------------------------------------------------------------------------
# Step A: Seed Formulary (Most Commonly Prescribed US Outpatient Drugs)
# ---------------------------------------------------------------------------

SEED_DRUGS: Dict[str, dict] = {
    # --- 15 Core RxVoice Drugs (mandatory) ---
    "amoxicillin-clavulanate": {
        "rxcui": "617993",
        "is_combination": True,
        "warning": "Penicillin-class antibiotic. Take with meals to reduce stomach upset; do not take if allergic to penicillin.",
        "phonetic": "uh-mok-sih-sil-in klav-yoo-luh-nate",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 12,
    },
    "apixaban": {
        "rxcui": "1364430",
        "is_combination": False,
        "warning": "Blood thinner. Watch for unusual bruising or bleeding.",
        "phonetic": "uh-pik-suh-ban",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 18,
    },
    "atorvastatin": {
        "rxcui": "83367",
        "is_combination": False,
        "warning": "Statin lipid-lowering agent. Report unexplained muscle pain, tenderness, or dark urine.",
        "phonetic": "uh-tor-vuh-stat-in",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 1,
    },
    "metformin": {
        "rxcui": "6809",
        "is_combination": False,
        "warning": "Take with meals to reduce stomach upset; avoid excessive alcohol.",
        "phonetic": "met-for-min",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 2,
    },
    "hydralazine": {
        "rxcui": "5470",
        "is_combination": False,
        "warning": "Antihypertensive vasodilator. Monitor blood pressure and rise slowly to prevent dizziness.",
        "phonetic": "hy-dral-uh-zeen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 46,
    },
    "hydroxyzine": {
        "rxcui": "5553",
        "is_combination": False,
        "warning": "Antihistamine. May cause drowsiness; avoid alcohol and driving until you know how it affects you.",
        "phonetic": "hy-drok-sih-zeen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 36,
    },
    "prednisone": {
        "rxcui": "8640",
        "is_combination": False,
        "warning": "Corticosteroid. Take with food and do not stop taking abruptly without medical advice.",
        "phonetic": "pred-nih-zone",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 22,
    },
    "prednisolone": {
        "rxcui": "8638",
        "is_combination": False,
        "warning": "Corticosteroid. Take with food and monitor blood glucose if you have diabetes.",
        "phonetic": "pred-nih-soh-lone",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 54,
    },
    "glipizide": {
        "rxcui": "4821",
        "is_combination": False,
        "warning": "Sulfonylurea. Take 30 minutes before breakfast and watch for low blood sugar.",
        "phonetic": "glip-ih-zide",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 41,
    },
    "glyburide": {
        "rxcui": "4815",
        "is_combination": False,
        "warning": "Sulfonylurea. Watch closely for prolonged low blood sugar, especially in older adults.",
        "phonetic": "gly-byoo-ride",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 68,
    },
    "celecoxib": {
        "rxcui": "140587",
        "is_combination": False,
        "warning": "NSAID pain reliever. Take with food and avoid combining with other NSAIDs.",
        "phonetic": "sel-uh-kok-sib",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 44,
    },
    "citalopram": {
        "rxcui": "2556",
        "is_combination": False,
        "warning": "SSRI antidepressant. Do not stop taking abruptly without consulting your doctor.",
        "phonetic": "sih-tal-oh-pram",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 26,
    },
    "levothyroxine": {
        "rxcui": "10582",
        "is_combination": False,
        "warning": "Take on an empty stomach 30 to 60 minutes before breakfast.",
        "phonetic": "lee-voe-thy-rok-seen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 3,
    },
    "ibuprofen": {
        "rxcui": "5640",
        "is_combination": False,
        "warning": "NSAID pain reliever. Take with food to reduce stomach irritation.",
        "phonetic": "eye-byoo-pro-fen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": True,
        "dispense_rank": 15,
    },
    "lisinopril": {
        "rxcui": "29046",
        "is_combination": False,
        "warning": "ACE inhibitor for blood pressure. Report swelling of the face or persistent cough.",
        "phonetic": "ly-sin-oh-pril",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 4,
    },
    # --- Combination & Ingredient Drugs ---
    "amoxicillin": {
        "rxcui": "723",
        "is_combination": False,
        "warning": "Penicillin-class antibiotic. Finish the full course; do not take if allergic to penicillin.",
        "phonetic": "uh-mok-sih-sil-in",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 11,
    },
    "clavulanate": {
        "rxcui": "48203",
        "is_combination": False,
        "warning": "Beta-lactamase inhibitor combined with amoxicillin to fight resistant bacteria.",
        "phonetic": "klav-yoo-luh-nate",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 95,
    },
    "hydrochlorothiazide": {
        "rxcui": "5487",
        "is_combination": False,
        "warning": "Thiazide diuretic. Take in the morning to avoid nighttime urination and stay hydrated.",
        "phonetic": "hy-dro-klor-oh-thy-uh-zide",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 14,
    },
    "trimethoprim": {
        "rxcui": "10829",
        "is_combination": False,
        "warning": "Antibacterial agent. Drink plenty of fluids and finish the full prescribed course.",
        "phonetic": "try-meth-oh-prim",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 88,
    },
    "sulfamethoxazole": {
        "rxcui": "10180",
        "is_combination": False,
        "warning": "Sulfonamide antibiotic. Drink plenty of water and report any new skin rash immediately.",
        "phonetic": "sul-fuh-meth-ok-suh-zole",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 85,
    },
    "sulfamethoxazole-trimethoprim": {
        "rxcui": "10831",
        "is_combination": True,
        "warning": "Sulfonamide antibiotic combination. Drink plenty of water and stop if a rash develops.",
        "phonetic": "sul-fuh-meth-ok-suh-zole try-meth-oh-prim",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 38,
    },
    "acetaminophen-hydrocodone": {
        "rxcui": "214182",
        "is_combination": True,
        "warning": "Opioid pain medication containing acetaminophen. Causes drowsiness; avoid alcohol and extra acetaminophen.",
        "phonetic": "uh-see-tuh-min-oh-fen hy-dro-koh-done",
        "prefer_phonetic": False,
        "dea_schedule": "C-II",
        "common_otc": False,
        "dispense_rank": 29,
    },
    # --- Cardiovascular / Anticoagulants ---
    "amlodipine": {
        "rxcui": "17767",
        "is_combination": False,
        "warning": "Calcium channel blocker for blood pressure. May cause mild ankle swelling or dizziness.",
        "phonetic": "am-loh-dih-peen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 5,
    },
    "losartan": {
        "rxcui": "52175",
        "is_combination": False,
        "warning": "ARB blood pressure medication. Avoid potassium supplements unless approved by your doctor.",
        "phonetic": "loh-sar-tan",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 8,
    },
    "metoprolol": {
        "rxcui": "6918",
        "is_combination": False,
        "warning": "Beta-blocker for heart rate and blood pressure. Do not stop taking abruptly.",
        "phonetic": "meh-toh-pro-lol",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 6,
    },
    "carvedilol": {
        "rxcui": "20352",
        "is_combination": False,
        "warning": "Beta-blocker. Take with food to reduce dizziness and do not stop abruptly.",
        "phonetic": "kar-veh-dih-lol",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 27,
    },
    "furosemide": {
        "rxcui": "4603",
        "is_combination": False,
        "warning": "Loop diuretic water pill. Take early in the day and monitor for dizziness or leg cramps.",
        "phonetic": "fyoo-roh-suh-mide",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 19,
    },
    "spironolactone": {
        "rxcui": "9997",
        "is_combination": False,
        "warning": "Potassium-sparing diuretic. Avoid potassium supplements and salt substitutes without doctor approval.",
        "phonetic": "spy-roh-no-lak-tone",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 39,
    },
    "simvastatin": {
        "rxcui": "36567",
        "is_combination": False,
        "warning": "Statin taken in the evening. Avoid grapefruit juice and report unexplained muscle pain.",
        "phonetic": "sim-vuh-stat-in",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 16,
    },
    "rosuvastatin": {
        "rxcui": "301542",
        "is_combination": False,
        "warning": "Statin lipid-lowering agent. Report unexplained muscle pain or weakness.",
        "phonetic": "roh-soo-vuh-stat-in",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 13,
    },
    "pravastatin": {
        "rxcui": "42463",
        "is_combination": False,
        "warning": "Statin cholesterol medication. Report unexplained muscle pain or tenderness.",
        "phonetic": "prav-uh-stat-in",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 32,
    },
    "enalapril": {
        "rxcui": "3827",
        "is_combination": False,
        "warning": "ACE inhibitor for blood pressure. Report facial swelling or persistent dry cough.",
        "phonetic": "eh-nal-uh-pril",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 58,
    },
    "ramipril": {
        "rxcui": "35296",
        "is_combination": False,
        "warning": "ACE inhibitor for blood pressure. Report facial swelling or persistent dry cough.",
        "phonetic": "ram-ih-pril",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 60,
    },
    "warfarin": {
        "rxcui": "11289",
        "is_combination": False,
        "warning": "Blood thinner requiring regular INR checks. Keep vitamin K intake consistent and watch for bleeding.",
        "phonetic": "wor-fuh-rin",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 40,
    },
    "rivaroxaban": {
        "rxcui": "1114195",
        "is_combination": False,
        "warning": "Anticoagulant blood thinner. Take higher doses with food and watch for unusual bleeding.",
        "phonetic": "riv-uh-rok-suh-ban",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 45,
    },
    "clopidogrel": {
        "rxcui": "32968",
        "is_combination": False,
        "warning": "Antiplatelet blood thinner. Watch for unusual bruising or bleeding and do not stop abruptly.",
        "phonetic": "kloh-pid-oh-grel",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 25,
    },
    "aspirin": {
        "rxcui": "1191",
        "is_combination": False,
        "warning": "Salicylate pain reliever and antiplatelet. Take with food and watch for stomach upset or bleeding.",
        "phonetic": "",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": True,
        "dispense_rank": 20,
    },
    "potassium chloride": {
        "rxcui": "8591",
        "is_combination": False,
        "warning": "Potassium supplement. Take with food and a full glass of water.",
        "phonetic": "",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 33,
    },
    "amiodarone": {
        "rxcui": "703",
        "is_combination": False,
        "warning": "Heart rhythm medication. Use sunscreen and report shortness of breath or vision changes.",
        "phonetic": "am-ee-oh-duh-rone",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 70,
    },
    "digoxin": {
        "rxcui": "3407",
        "is_combination": False,
        "warning": "Heart medication with a narrow safety range. Report nausea, vision halos, or slow pulse.",
        "phonetic": "dih-jok-sin",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 74,
    },
    "diltiazem": {
        "rxcui": "3443",
        "is_combination": False,
        "warning": "Calcium channel blocker for blood pressure and heart rate. Swallow extended-release capsules whole.",
        "phonetic": "dil-ty-uh-zem",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 49,
    },
    "clonidine": {
        "rxcui": "2599",
        "is_combination": False,
        "warning": "Blood pressure medication. May cause drowsiness; do not stop abruptly to avoid rebound hypertension.",
        "phonetic": "klon-ih-deen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 51,
    },
    # --- Endocrine / Diabetes ---
    "empagliflozin": {
        "rxcui": "1545653",
        "is_combination": False,
        "warning": "SGLT2 inhibitor for diabetes and heart health. Stay hydrated and report signs of infection.",
        "phonetic": "em-puh-glih-floh-zin",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 34,
    },
    "semaglutide": {
        "rxcui": "1991302",
        "is_combination": False,
        "warning": "GLP-1 medication. May cause nausea; report severe abdominal pain immediately.",
        "phonetic": "sem-uh-gloo-tide",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 30,
    },
    "sitagliptin": {
        "rxcui": "593411",
        "is_combination": False,
        "warning": "DPP-4 inhibitor for blood sugar. Report severe stomach pain or joint pain.",
        "phonetic": "sih-tuh-glip-tin",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 55,
    },
    "insulin glargine": {
        "rxcui": "274783",
        "route": "subcutaneous",
        "is_combination": False,
        "warning": "Long-acting basal insulin. Inject at the same time daily and monitor blood sugar.",
        "phonetic": "in-suh-lin glar-jeen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 28,
    },
    "insulin lispro": {
        "rxcui": "86009",
        "route": "subcutaneous",
        "is_combination": False,
        "warning": "Rapid-acting mealtime insulin. Inject right before eating and watch for low blood sugar.",
        "phonetic": "in-suh-lin lis-pro",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 47,
    },
    "methylprednisolone": {
        "rxcui": "6902",
        "is_combination": False,
        "warning": "Corticosteroid. Take with food and follow the tapering schedule exactly.",
        "phonetic": "meth-il-pred-nih-soh-lone",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 42,
    },
    # --- Antibiotics / Antifungals ---
    "ampicillin": {
        "rxcui": "733",
        "is_combination": False,
        "warning": "Penicillin-class antibiotic. Take on an empty stomach; do not take if allergic to penicillin.",
        "phonetic": "am-pih-sil-in",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 78,
    },
    "cephalexin": {
        "rxcui": "2231",
        "is_combination": False,
        "warning": "Cephalosporin antibiotic. Finish the entire prescribed course even if you feel better.",
        "phonetic": "sef-uh-lek-sin",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 31,
    },
    "azithromycin": {
        "rxcui": "18631",
        "is_combination": False,
        "warning": "Macrolide antibiotic. Finish all doses and report any irregular heartbeat or severe diarrhea.",
        "phonetic": "uh-zith-roh-my-sin",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 24,
    },
    "clarithromycin": {
        "rxcui": "21212",
        "is_combination": False,
        "warning": "Macrolide antibiotic with many drug interactions. Check with your pharmacist before combining medications.",
        "phonetic": "kluh-rith-roh-my-sin",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 75,
    },
    "ciprofloxacin": {
        "rxcui": "2551",
        "is_combination": False,
        "warning": "Fluoroquinolone antibiotic. Separate from dairy or calcium and report tendon pain immediately.",
        "phonetic": "sip-roh-flok-suh-sin",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 48,
    },
    "levofloxacin": {
        "rxcui": "82122",
        "is_combination": False,
        "warning": "Fluoroquinolone antibiotic. Stay hydrated and report tendon pain or swelling immediately.",
        "phonetic": "lee-voe-flok-suh-sin",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 59,
    },
    "doxycycline": {
        "rxcui": "3640",
        "is_combination": False,
        "warning": "Tetracycline antibiotic. Take with plenty of water, stay upright for 30 minutes, and use sunscreen.",
        "phonetic": "dok-sih-sy-kleen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 35,
    },
    "metronidazole": {
        "rxcui": "6922",
        "is_combination": False,
        "warning": "Nitroimidazole antibiotic. Avoid all alcohol during treatment and for 3 days after.",
        "phonetic": "met-roh-ny-duh-zole",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 50,
    },
    "nitrofurantoin": {
        "rxcui": "7454",
        "is_combination": False,
        "warning": "Urinary tract antibiotic. Take with food to improve absorption and reduce nausea.",
        "phonetic": "ny-tro-fyoo-ran-toh-in",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 52,
    },
    "fluconazole": {
        "rxcui": "4450",
        "is_combination": False,
        "warning": "Antifungal medication. Check with your pharmacist for potential drug interactions.",
        "phonetic": "floo-kon-uh-zole",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 43,
    },
    "terbinafine": {
        "rxcui": "37801",
        "is_combination": False,
        "warning": "Antifungal medication. Report yellowing of the skin or eyes, or unusual fatigue.",
        "phonetic": "ter-bin-uh-feen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 72,
    },
    "sulfasalazine": {
        "rxcui": "9524",
        "is_combination": False,
        "warning": "Sulfonamide anti-inflammatory. Take with food and drink plenty of water.",
        "phonetic": "sul-fuh-sal-uh-zeen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 79,
    },
    # --- CNS / Psych / Pain ---
    "sertraline": {
        "rxcui": "36437",
        "is_combination": False,
        "warning": "SSRI antidepressant. Take consistently every day and do not stop abruptly.",
        "phonetic": "ser-truh-leen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 10,
    },
    "fluoxetine": {
        "rxcui": "4493",
        "is_combination": False,
        "warning": "SSRI antidepressant. Take in the morning and do not stop abruptly without medical guidance.",
        "phonetic": "floo-ok-suh-teen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 21,
    },
    "escitalopram": {
        "rxcui": "321988",
        "is_combination": False,
        "warning": "SSRI antidepressant. Do not stop taking abruptly without consulting your prescriber.",
        "phonetic": "es-sih-tal-oh-pram",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 17,
    },
    "duloxetine": {
        "rxcui": "72625",
        "is_combination": False,
        "warning": "SNRI medication. Swallow capsules whole and do not stop abruptly.",
        "phonetic": "doo-lok-suh-teen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 23,
    },
    "venlafaxine": {
        "rxcui": "39786",
        "is_combination": False,
        "warning": "SNRI medication. Take with food and do not stop taking abruptly.",
        "phonetic": "ven-luh-fak-seen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 37,
    },
    "bupropion": {
        "rxcui": "42347",
        "is_combination": False,
        "warning": "Antidepressant. Swallow extended-release tablets whole and do not exceed your prescribed dose.",
        "phonetic": "byoo-pro-pee-on",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 20,
    },
    "trazodone": {
        "rxcui": "10737",
        "is_combination": False,
        "warning": "Sedating antidepressant. Take shortly after a meal or light snack at bedtime.",
        "phonetic": "traz-oh-done",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 24,
    },
    "amitriptyline": {
        "rxcui": "704",
        "is_combination": False,
        "warning": "Tricyclic medication. May cause drowsiness or dry mouth; rise slowly from sitting.",
        "phonetic": "am-ih-trip-tih-leen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 56,
    },
    "alprazolam": {
        "rxcui": "596",
        "is_combination": False,
        "warning": "Benzodiazepine. Causes drowsiness; avoid alcohol and opioids and do not stop abruptly.",
        "phonetic": "al-praz-oh-lam",
        "prefer_phonetic": False,
        "dea_schedule": "C-IV",
        "common_otc": False,
        "dispense_rank": 33,
    },
    "lorazepam": {
        "rxcui": "6470",
        "is_combination": False,
        "warning": "Benzodiazepine. Causes drowsiness; avoid alcohol and opioids and do not stop abruptly.",
        "phonetic": "lor-az-uh-pam",
        "prefer_phonetic": False,
        "dea_schedule": "C-IV",
        "common_otc": False,
        "dispense_rank": 46,
    },
    "clonazepam": {
        "rxcui": "2598",
        "is_combination": False,
        "warning": "Benzodiazepine. Causes drowsiness; avoid alcohol and opioids and do not stop abruptly.",
        "phonetic": "klon-az-uh-pam",
        "prefer_phonetic": False,
        "dea_schedule": "C-IV",
        "common_otc": False,
        "dispense_rank": 48,
    },
    "zolpidem": {
        "rxcui": "39993",
        "is_combination": False,
        "warning": "Sleep aid. Take right before bed only when you have 7 to 8 hours for sleep.",
        "phonetic": "zole-pih-dem",
        "prefer_phonetic": False,
        "dea_schedule": "C-IV",
        "common_otc": False,
        "dispense_rank": 45,
    },
    "gabapentin": {
        "rxcui": "25480",
        "is_combination": False,
        "warning": "Nerve pain and seizure medication. May cause drowsiness or dizziness; do not stop abruptly.",
        "phonetic": "gab-uh-pen-tin",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 7,
    },
    "pregabalin": {
        "rxcui": "187832",
        "is_combination": False,
        "warning": "Nerve pain medication. May cause dizziness or drowsiness; do not stop abruptly.",
        "phonetic": "preh-gab-uh-lin",
        "prefer_phonetic": False,
        "dea_schedule": "C-V",
        "common_otc": False,
        "dispense_rank": 53,
    },
    "lamotrigine": {
        "rxcui": "28439",
        "is_combination": False,
        "warning": "Anticonvulsant and mood stabilizer. Seek urgent medical care if any new skin rash appears.",
        "phonetic": "luh-moh-trih-jeen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 57,
    },
    "topiramate": {
        "rxcui": "38404",
        "is_combination": False,
        "warning": "Migraine and seizure medication. Drink plenty of water and report vision changes promptly.",
        "phonetic": "toh-peer-uh-mate",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 61,
    },
    "selegiline": {
        "rxcui": "9639",
        "is_combination": False,
        "warning": "MAOI medication. Check with your pharmacist before taking antidepressants, decongestants, or pain medicines.",
        "phonetic": "seh-lej-ih-leen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 90,
    },
    "phenelzine": {
        "rxcui": "8123",
        "is_combination": False,
        "warning": "MAOI antidepressant. Avoid high-tyramine foods and check every new medication with your pharmacist.",
        "phonetic": "fen-el-zeen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 92,
    },
    "tramadol": {
        "rxcui": "10689",
        "is_combination": False,
        "warning": "Opioid pain reliever. Causes drowsiness; avoid alcohol and sedatives.",
        "phonetic": "tram-uh-dol",
        "prefer_phonetic": False,
        "dea_schedule": "C-IV",
        "common_otc": False,
        "dispense_rank": 35,
    },
    "morphine sulfate": {
        "rxcui": "7052",
        "is_combination": False,
        "warning": "Schedule II opioid pain medication. Causes severe drowsiness; avoid alcohol and benzodiazepines.",
        "phonetic": "mor-feen sul-fate",
        "prefer_phonetic": False,
        "dea_schedule": "C-II",
        "common_otc": False,
        "dispense_rank": 65,
    },
    "oxycodone": {
        "rxcui": "7804",
        "is_combination": False,
        "warning": "Schedule II opioid pain medication. Causes drowsiness; avoid alcohol and benzodiazepines.",
        "phonetic": "ok-see-koh-done",
        "prefer_phonetic": False,
        "dea_schedule": "C-II",
        "common_otc": False,
        "dispense_rank": 42,
    },
    "oxycodone er": {
        "rxcui": "828576",
        "active_ingredient": "oxycodone",
        "salt": "hcl",
        "release_form": "ER",
        "dosage_form": "tablet",
        "route": "oral",
        "is_combination": False,
        "warning": "Extended-release Schedule II opioid. Swallow tablets whole; do not crush or chew.",
        "phonetic": "ok-see-koh-done extended release",
        "prefer_phonetic": False,
        "dea_schedule": "C-II",
        "common_otc": False,
        "dispense_rank": 66,
    },
    "naltrexone": {
        "rxcui": "7243",
        "is_combination": False,
        "warning": "Opioid antagonist. Do not use any opioid medications while taking naltrexone.",
        "phonetic": "nal-trek-sone",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 77,
    },
    "acetaminophen": {
        "rxcui": "161",
        "is_combination": False,
        "warning": "Pain reliever and fever reducer. Do not exceed 3000 mg per day from all sources.",
        "phonetic": "uh-see-tuh-min-oh-fen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": True,
        "dispense_rank": 15,
    },
    "naproxen": {
        "rxcui": "7258",
        "is_combination": False,
        "warning": "NSAID pain reliever. Take with food and avoid combining with other NSAIDs.",
        "phonetic": "nuh-prok-sen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": True,
        "dispense_rank": 32,
    },
    "meloxicam": {
        "rxcui": "41493",
        "is_combination": False,
        "warning": "NSAID pain reliever. Take with food and avoid taking with other NSAIDs.",
        "phonetic": "meh-lok-sih-kam",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 28,
    },
    "ketorolac": {
        "rxcui": "35827",
        "is_combination": False,
        "warning": "Strong short-term NSAID. Do not use for more than 5 days or combine with other NSAIDs.",
        "phonetic": "kee-tor-oh-lak",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 76,
    },
    # --- GI / Respiratory / Allergy / Other ---
    "omeprazole": {
        "rxcui": "7646",
        "is_combination": False,
        "warning": "Proton pump inhibitor for acid reflux. Take 30 to 60 minutes before a meal.",
        "phonetic": "oh-mep-ruh-zole",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": True,
        "dispense_rank": 9,
    },
    "pantoprazole": {
        "rxcui": "40790",
        "is_combination": False,
        "warning": "Proton pump inhibitor for acid reflux. Swallow tablets whole before a meal.",
        "phonetic": "pan-toh-pruh-zole",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 16,
    },
    "famotidine": {
        "rxcui": "4278",
        "is_combination": False,
        "warning": "H2 acid reducer for heartburn. Take before meals or at bedtime as directed.",
        "phonetic": "fuh-moh-tih-deen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": True,
        "dispense_rank": 31,
    },
    "albuterol sulfate": {
        "rxcui": "435",
        "route": "inhalation",
        "is_combination": False,
        "warning": "Rescue bronchodilator inhaler. Shake well before use and report worsening shortness of breath.",
        "phonetic": "al-byoo-ter-ol sul-fate",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 7,
    },
    "fluticasone": {
        "rxcui": "41126",
        "is_combination": False,
        "warning": "Corticosteroid spray or inhaler. Rinse mouth after oral inhaler use to prevent thrush.",
        "phonetic": "floo-tik-uh-sone",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": True,
        "dispense_rank": 19,
    },
    "montelukast": {
        "rxcui": "88249",
        "is_combination": False,
        "warning": "Asthma and allergy controller. Take once daily in the evening; not for acute asthma attacks.",
        "phonetic": "mon-teh-loo-kast",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 23,
    },
    "cetirizine": {
        "rxcui": "20610",
        "is_combination": False,
        "warning": "Antihistamine for allergies. Usually non-drowsy, though mild drowsiness can occur.",
        "phonetic": "seh-teer-ih-zeen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": True,
        "dispense_rank": 27,
    },
    "loratadine": {
        "rxcui": "28889",
        "is_combination": False,
        "warning": "Non-drowsy antihistamine for seasonal allergies. Take once daily.",
        "phonetic": "lor-at-uh-deen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": True,
        "dispense_rank": 34,
    },
    "diphenhydramine": {
        "rxcui": "3498",
        "is_combination": False,
        "warning": "Sedating antihistamine. Causes marked drowsiness; avoid driving and alcohol.",
        "phonetic": "dy-fen-hy-druh-meen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": True,
        "dispense_rank": 40,
    },
    "cyclobenzaprine": {
        "rxcui": "21949",
        "is_combination": False,
        "warning": "Muscle relaxant. Causes drowsiness and dry mouth; avoid alcohol.",
        "phonetic": "sy-kloh-ben-zuh-preen",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 38,
    },
    "allopurinol": {
        "rxcui": "519",
        "is_combination": False,
        "warning": "Gout prevention medication. Drink plenty of water and stop immediately if a skin rash appears.",
        "phonetic": "al-oh-pyoo-rih-nol",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 36,
    },
    "adalimumab": {
        "rxcui": "327361",
        "route": "subcutaneous",
        "is_combination": False,
        "warning": "Biologic injection. Keep refrigerated and report fever or signs of infection promptly.",
        "phonetic": "ad-uh-lim-yoo-mab",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 62,
    },
    "sumatriptan": {
        "rxcui": "37418",
        "is_combination": False,
        "warning": "Migraine medication. Take at first sign of migraine; report chest tightness promptly.",
        "phonetic": "soo-muh-trip-tan",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 50,
    },
    "hydrocodone": {
        "rxcui": "5489",
        "is_combination": False,
        "warning": "Schedule II opioid pain reliever. Causes drowsiness; avoid alcohol and sedatives.",
        "phonetic": "hy-dro-koh-done",
        "prefer_phonetic": False,
        "dea_schedule": "C-II",
        "common_otc": False,
        "dispense_rank": 73,
    },
    "rifampin": {
        "rxcui": "9384",
        "is_combination": False,
        "warning": "Antibiotic that speeds clearance of many medications and turns body fluids orange-red.",
        "phonetic": "rih-fam-pin",
        "prefer_phonetic": False,
        "dea_schedule": "UNSCHEDULED",
        "common_otc": False,
        "dispense_rank": 82,
    },
}

# Combination drug ingredient decomposition
COMBO_INGREDIENTS: List[Tuple[str, str]] = [
    ("amoxicillin-clavulanate", "amoxicillin"),
    ("amoxicillin-clavulanate", "clavulanate"),
    ("sulfamethoxazole-trimethoprim", "sulfamethoxazole"),
    ("sulfamethoxazole-trimethoprim", "trimethoprim"),
    ("acetaminophen-hydrocodone", "acetaminophen"),
    ("acetaminophen-hydrocodone", "hydrocodone"),
]

# ---------------------------------------------------------------------------
# Step B: Curated Brand -> Canonical Drug Mappings (120+ Brands)
# ---------------------------------------------------------------------------

CURATED_BRANDS: Dict[str, str] = {
    # Core 15 brands
    "augmentin": "amoxicillin-clavulanate",
    "eliquis": "apixaban",
    "lipitor": "atorvastatin",
    "glucophage": "metformin",
    "glucophage xr": "metformin",
    "fortamet": "metformin",
    "glumetza": "metformin",
    "apresoline": "hydralazine",
    "atarax": "hydroxyzine",
    "vistaril": "hydroxyzine",
    "deltasone": "prednisone",
    "rayos": "prednisone",
    "prelone": "prednisolone",
    "orapred": "prednisolone",
    "glucotrol": "glipizide",
    "glucotrol xl": "glipizide",
    "diabeta": "glyburide",
    "micronase": "glyburide",
    "celebrex": "celecoxib",
    "celexa": "citalopram",
    "synthroid": "levothyroxine",
    "levoxyl": "levothyroxine",
    "unithroid": "levothyroxine",
    "tirosint": "levothyroxine",
    "advil": "ibuprofen",
    "motrin": "ibuprofen",
    "prinivil": "lisinopril",
    "zestril": "lisinopril",
    # Combo & ingredient brands
    "amoxil": "amoxicillin",
    "moxatag": "amoxicillin",
    "microzide": "hydrochlorothiazide",
    "bactrim": "sulfamethoxazole-trimethoprim",
    "septra": "sulfamethoxazole-trimethoprim",
    "norco": "acetaminophen-hydrocodone",
    "vicodin": "acetaminophen-hydrocodone",
    "lortab": "acetaminophen-hydrocodone",
    # Cardiovascular / Anticoagulants
    "norvasc": "amlodipine",
    "cozaar": "losartan",
    "lopressor": "metoprolol",
    "toprol": "metoprolol",
    "toprol xl": "metoprolol",
    "coreg": "carvedilol",
    "lasix": "furosemide",
    "aldactone": "spironolactone",
    "zocor": "simvastatin",
    "crestor": "rosuvastatin",
    "pravachol": "pravastatin",
    "vasotec": "enalapril",
    "altace": "ramipril",
    "coumadin": "warfarin",
    "jantoven": "warfarin",
    "xarelto": "rivaroxaban",
    "plavix": "clopidogrel",
    "bayer": "aspirin",
    "ecotrin": "aspirin",
    "klor-con": "potassium chloride",
    "k-dur": "potassium chloride",
    "pacerone": "amiodarone",
    "cordarone": "amiodarone",
    "lanoxin": "digoxin",
    "cardizem": "diltiazem",
    "cardizem cd": "diltiazem",
    "cardizem la": "diltiazem",
    "tiazac": "diltiazem",
    "catapres": "clonidine",
    "kapvay": "clonidine",
    # Endocrine / Diabetes
    "jardiance": "empagliflozin",
    "ozempic": "semaglutide",
    "wegovy": "semaglutide",
    "rybelsus": "semaglutide",
    "januvia": "sitagliptin",
    "lantus": "insulin glargine",
    "basaglar": "insulin glargine",
    "toujeo": "insulin glargine",
    "humalog": "insulin lispro",
    "admelog": "insulin lispro",
    "medrol": "methylprednisolone",
    "solu-medrol": "methylprednisolone",
    # Antibiotics / Antifungals
    "keflex": "cephalexin",
    "zithromax": "azithromycin",
    "z-pak": "azithromycin",
    "biaxin": "clarithromycin",
    "cipro": "ciprofloxacin",
    "levaquin": "levofloxacin",
    "vibramycin": "doxycycline",
    "doryx": "doxycycline",
    "flagyl": "metronidazole",
    "macrobid": "nitrofurantoin",
    "macrodantin": "nitrofurantoin",
    "diflucan": "fluconazole",
    "lamisil": "terbinafine",
    "azulfidine": "sulfasalazine",
    # CNS / Psych / Pain
    "zoloft": "sertraline",
    "prozac": "fluoxetine",
    "sarafem": "fluoxetine",
    "lexapro": "escitalopram",
    "cymbalta": "duloxetine",
    "effexor": "venlafaxine",
    "effexor xr": "venlafaxine",
    "wellbutrin": "bupropion",
    "wellbutrin sr": "bupropion",
    "wellbutrin xl": "bupropion",
    "zyban": "bupropion",
    "desyrel": "trazodone",
    "elavil": "amitriptyline",
    "xanax": "alprazolam",
    "xanax xr": "alprazolam",
    "ativan": "lorazepam",
    "klonopin": "clonazepam",
    "ambien": "zolpidem",
    "ambien cr": "zolpidem",
    "neurontin": "gabapentin",
    "gralise": "gabapentin",
    "lyrica": "pregabalin",
    "lamictal": "lamotrigine",
    "topamax": "topiramate",
    "eldepryl": "selegiline",
    "emsam": "selegiline",
    "nardil": "phenelzine",
    "ultram": "tramadol",
    "ms contin": "morphine sulfate",
    "kadian": "morphine sulfate",
    "roxicodone": "oxycodone",
    "oxycontin": "oxycodone er",
    "vivitrol": "naltrexone",
    "revia": "naltrexone",
    "tylenol": "acetaminophen",
    "aleve": "naproxen",
    "naprosyn": "naproxen",
    "mobic": "meloxicam",
    "toradol": "ketorolac",
    # GI / Respiratory / Allergy / Other
    "prilosec": "omeprazole",
    "protonix": "pantoprazole",
    "pepcid": "famotidine",
    "proair": "albuterol sulfate",
    "ventolin": "albuterol sulfate",
    "proventil": "albuterol sulfate",
    "flonase": "fluticasone",
    "flovent": "fluticasone",
    "singulair": "montelukast",
    "zyrtec": "cetirizine",
    "claritin": "loratadine",
    "alavert": "loratadine",
    "benadryl": "diphenhydramine",
    "flexeril": "cyclobenzaprine",
    "amrix": "cyclobenzaprine",
    "zyloprim": "allopurinol",
    "humira": "adalimumab",
    "imitrex": "sumatriptan",
    "rifadin": "rifampin",
}

CURATED_BRAND_SPECS: Dict[str, dict] = {
    "lopressor": {"ingredient": "metoprolol", "salt": "tartrate", "release_form": "IR", "dosage_form": "tablet", "route": "oral"},
    "toprol": {"ingredient": "metoprolol", "salt": "succinate", "release_form": "ER", "dosage_form": "tablet", "route": "oral"},
    "toprol xl": {"ingredient": "metoprolol", "salt": "succinate", "release_form": "ER", "dosage_form": "tablet", "route": "oral"},
    "wellbutrin": {"ingredient": "bupropion", "salt": "hcl", "release_form": "IR", "dosage_form": "tablet", "route": "oral"},
    "wellbutrin sr": {"ingredient": "bupropion", "salt": "hcl", "release_form": "SR", "dosage_form": "tablet", "route": "oral"},
    "wellbutrin xl": {"ingredient": "bupropion", "salt": "hcl", "release_form": "XL", "dosage_form": "tablet", "route": "oral"},
    "zyban": {"ingredient": "bupropion", "salt": "hcl", "release_form": "SR", "dosage_form": "tablet", "route": "oral"},
    "cardizem": {"ingredient": "diltiazem", "salt": "hcl", "release_form": "IR", "dosage_form": "tablet", "route": "oral"},
    "cardizem cd": {"ingredient": "diltiazem", "salt": "hcl", "release_form": "CD", "dosage_form": "capsule", "route": "oral"},
    "cardizem la": {"ingredient": "diltiazem", "salt": "hcl", "release_form": "LA", "dosage_form": "tablet", "route": "oral"},
    "tiazac": {"ingredient": "diltiazem", "salt": "hcl", "release_form": "ER", "dosage_form": "capsule", "route": "oral"},
    "glucophage": {"ingredient": "metformin", "salt": "hcl", "release_form": "IR", "dosage_form": "tablet", "route": "oral"},
    "glucophage xr": {"ingredient": "metformin", "salt": "hcl", "release_form": "XR", "dosage_form": "tablet", "route": "oral"},
    "fortamet": {"ingredient": "metformin", "salt": "hcl", "release_form": "ER", "dosage_form": "tablet", "route": "oral"},
    "glumetza": {"ingredient": "metformin", "salt": "hcl", "release_form": "ER", "dosage_form": "tablet", "route": "oral"},
    "effexor": {"ingredient": "venlafaxine", "salt": "hcl", "release_form": "IR", "dosage_form": "tablet", "route": "oral"},
    "effexor xr": {"ingredient": "venlafaxine", "salt": "hcl", "release_form": "XR", "dosage_form": "capsule", "route": "oral"},
    "xanax": {"ingredient": "alprazolam", "salt": None, "release_form": "IR", "dosage_form": "tablet", "route": "oral"},
    "xanax xr": {"ingredient": "alprazolam", "salt": None, "release_form": "XR", "dosage_form": "tablet", "route": "oral"},
    "ambien": {"ingredient": "zolpidem", "salt": "tartrate", "release_form": "IR", "dosage_form": "tablet", "route": "oral"},
    "ambien cr": {"ingredient": "zolpidem", "salt": "tartrate", "release_form": "CR", "dosage_form": "tablet", "route": "oral"},
    "glucotrol": {"ingredient": "glipizide", "salt": None, "release_form": "IR", "dosage_form": "tablet", "route": "oral"},
    "glucotrol xl": {"ingredient": "glipizide", "salt": None, "release_form": "XL", "dosage_form": "tablet", "route": "oral"},
    "roxicodone": {"ingredient": "oxycodone", "salt": "hcl", "release_form": "IR", "dosage_form": "tablet", "route": "oral"},
    "oxycontin": {"ingredient": "oxycodone", "salt": "hcl", "release_form": "ER", "dosage_form": "tablet", "route": "oral"},
    "ms contin": {"ingredient": "morphine sulfate", "salt": "sulfate", "release_form": "ER", "dosage_form": "tablet", "route": "oral"},
    "kadian": {"ingredient": "morphine sulfate", "salt": "sulfate", "release_form": "ER", "dosage_form": "capsule", "route": "oral"},
    "macrobid": {"ingredient": "nitrofurantoin", "salt": "monohydrate/macrocrystals", "release_form": "ER", "dosage_form": "capsule", "route": "oral"},
    "macrodantin": {"ingredient": "nitrofurantoin", "salt": "macrocrystals", "release_form": "IR", "dosage_form": "capsule", "route": "oral"},
    "flonase": {"ingredient": "fluticasone", "salt": "propionate", "release_form": None, "dosage_form": "spray", "route": "nasal"},
    "flovent": {"ingredient": "fluticasone", "salt": "propionate", "release_form": None, "dosage_form": "inhaler", "route": "inhalation"},
}

_OTC_BRAND_STOPWORDS = (
    "pain relief",
    "allergy",
    "sleep aid",
    "extra strength",
    "cold",
    "flu",
    "fever",
    "headache",
    "sinus",
    "nighttime",
    "daytime",
    "adult",
    "children",
    "pm",
    "dm",
    "caplets",
    "tablets",
)


def _is_generic_otc_brand(brand: str) -> bool:
    low = brand.lower().strip()
    if not low:
        return True
    for sw in _OTC_BRAND_STOPWORDS:
        if re.search(rf"\b{re.escape(sw)}\b", low):
            return True
    return False


# ---------------------------------------------------------------------------
# Step C: Pharmacologic Classes (EPC / ATC)
# ---------------------------------------------------------------------------

PHARM_CLASSES: Dict[str, dict] = {
    "epc:factor_xa_inhibitor": {"label": "Factor Xa Inhibitor [EPC]", "source": "DAILYMED"},
    "epc:vitamin_k_antagonist": {"label": "Vitamin K Antagonist [EPC]", "source": "DAILYMED"},
    "epc:antiplatelet": {"label": "Platelet Aggregation Inhibitor [EPC]", "source": "DAILYMED"},
    "epc:nsaid": {"label": "Nonsteroidal Anti-inflammatory Drug [EPC]", "source": "DAILYMED"},
    "epc:salicylate": {"label": "Salicylate [EPC]", "source": "DAILYMED"},
    "epc:acetaminophen": {"label": "Acetaminophen Analgesic [EPC]", "source": "ATC"},
    "epc:statin": {"label": "HMG-CoA Reductase Inhibitor [EPC]", "source": "DAILYMED"},
    "epc:ace_inhibitor": {"label": "Angiotensin Converting Enzyme Inhibitor [EPC]", "source": "DAILYMED"},
    "epc:arb": {"label": "Angiotensin 2 Receptor Blocker [EPC]", "source": "DAILYMED"},
    "epc:beta_blocker": {"label": "beta-Adrenergic Blocker [EPC]", "source": "DAILYMED"},
    "epc:calcium_channel_blocker": {"label": "Calcium Channel Blocker [EPC]", "source": "DAILYMED"},
    "epc:arteriolar_vasodilator": {"label": "Arteriolar Vasodilator [EPC]", "source": "DAILYMED"},
    "epc:loop_diuretic": {"label": "Loop Diuretic [EPC]", "source": "DAILYMED"},
    "epc:thiazide_diuretic": {"label": "Thiazide Diuretic [EPC]", "source": "DAILYMED"},
    "epc:potassium_sparing_diuretic": {"label": "Potassium-sparing Diuretic [EPC]", "source": "DAILYMED"},
    "epc:potassium_supplement": {"label": "Potassium Supplement [EPC]", "source": "DAILYMED"},
    "epc:biguanide": {"label": "Biguanide [EPC]", "source": "DAILYMED"},
    "epc:sulfonylurea": {"label": "Sulfonylurea [EPC]", "source": "DAILYMED"},
    "epc:sglt2_inhibitor": {"label": "Sodium-Glucose Cotransporter 2 Inhibitor [EPC]", "source": "DAILYMED"},
    "epc:glp1_agonist": {"label": "GLP-1 Receptor Agonist [EPC]", "source": "DAILYMED"},
    "epc:dpp4_inhibitor": {"label": "Dipeptidyl Peptidase 4 Inhibitor [EPC]", "source": "DAILYMED"},
    "epc:insulin": {"label": "Insulin [EPC]", "source": "DAILYMED"},
    "epc:corticosteroid": {"label": "Corticosteroid [EPC]", "source": "DAILYMED"},
    "epc:penicillin": {"label": "Penicillin-class Antibacterial [EPC]", "source": "DAILYMED"},
    "epc:beta_lactamase_inhibitor": {"label": "beta-Lactamase Inhibitor [EPC]", "source": "DAILYMED"},
    "epc:cephalosporin": {"label": "Cephalosporin Antibacterial [EPC]", "source": "DAILYMED"},
    "epc:macrolide": {"label": "Macrolide Antimicrobial [EPC]", "source": "DAILYMED"},
    "epc:strong_cyp3a4_inhibitor": {"label": "Strong CYP3A4 Inhibitor", "source": "CURATED"},
    "epc:strong_cyp3a4_inducer": {"label": "Strong CYP3A4 Inducer", "source": "CURATED"},
    "epc:fluoroquinolone": {"label": "Fluoroquinolone Antibacterial [EPC]", "source": "DAILYMED"},
    "epc:tetracycline": {"label": "Tetracycline-class Drug [EPC]", "source": "DAILYMED"},
    "epc:nitroimidazole": {"label": "Nitroimidazole Antimicrobial [EPC]", "source": "DAILYMED"},
    "epc:sulfonamide_antibacterial": {"label": "Sulfonamide Antibacterial [EPC]", "source": "DAILYMED"},
    "epc:dhfr_inhibitor": {"label": "Dihydrofolate Reductase Inhibitor [EPC]", "source": "DAILYMED"},
    "epc:ssri": {"label": "Selective Serotonin Reuptake Inhibitor [EPC]", "source": "DAILYMED"},
    "epc:snri": {"label": "Serotonin and Norepinephrine Reuptake Inhibitor [EPC]", "source": "DAILYMED"},
    "epc:tca": {"label": "Tricyclic Antidepressant [EPC]", "source": "DAILYMED"},
    "epc:maoi": {"label": "Monoamine Oxidase Inhibitor [EPC]", "source": "DAILYMED"},
    "epc:benzodiazepine": {"label": "Benzodiazepine [EPC]", "source": "DAILYMED"},
    "epc:opioid_agonist": {"label": "Opioid Agonist [EPC]", "source": "DAILYMED"},
    "epc:opioid_antagonist": {"label": "Opioid Antagonist [EPC]", "source": "DAILYMED"},
    "epc:ppi": {"label": "Proton Pump Inhibitor [EPC]", "source": "DAILYMED"},
    "epc:h1_antihistamine": {"label": "Histamine-1 Receptor Antagonist [EPC]", "source": "DAILYMED"},
    "epc:thyroid_hormone": {"label": "L-Thyroxine [EPC]", "source": "DAILYMED"},
    "epc:qt_prolonging": {"label": "QT-Prolonging Agent", "source": "CURATED"},
    "epc:anticonvulsant": {"label": "Anticonvulsant [EPC]", "source": "DAILYMED"},
    "epc:beta2_agonist": {"label": "beta2-Adrenergic Agonist [EPC]", "source": "DAILYMED"},
    "epc:h2_blocker": {"label": "Histamine-2 Receptor Antagonist [EPC]", "source": "DAILYMED"},
    "epc:leukotriene_antagonist": {"label": "Leukotriene Receptor Antagonist [EPC]", "source": "DAILYMED"},
    "epc:muscle_relaxant": {"label": "Skeletal Muscle Relaxant [EPC]", "source": "DAILYMED"},
    "epc:xanthine_oxidase_inhibitor": {"label": "Xanthine Oxidase Inhibitor [EPC]", "source": "DAILYMED"},
    "epc:tnf_blocker": {"label": "Tumor Necrosis Factor Blocker [EPC]", "source": "DAILYMED"},
    "epc:triptan": {"label": "Serotonin-1b and Serotonin-1d Receptor Agonist [EPC]", "source": "DAILYMED"},
    "epc:antifungal": {"label": "Antifungal [EPC]", "source": "DAILYMED"},
    "epc:nitrofuran": {"label": "Nitrofuran Antibacterial [EPC]", "source": "DAILYMED"},
    "epc:antiarrhythmic": {"label": "Antiarrhythmic [EPC]", "source": "DAILYMED"},
    "epc:cardiac_glycoside": {"label": "Cardiac Glycoside [EPC]", "source": "DAILYMED"},
    "epc:alpha2_agonist": {"label": "Central alpha-2 Adrenergic Agonist [EPC]", "source": "DAILYMED"},
    "epc:atypical_antidepressant": {"label": "Atypical Antidepressant [EPC]", "source": "ATC"},
    "epc:sedative_hypnotic": {"label": "Sedative Hypnotic [EPC]", "source": "ATC"},
}

DRUG_CLASSES: Dict[str, List[str]] = {
    "amoxicillin-clavulanate": ["epc:penicillin", "epc:beta_lactamase_inhibitor"],
    "apixaban": ["epc:factor_xa_inhibitor"],
    "atorvastatin": ["epc:statin"],
    "metformin": ["epc:biguanide"],
    "hydralazine": ["epc:arteriolar_vasodilator"],
    "hydroxyzine": ["epc:h1_antihistamine", "epc:qt_prolonging"],
    "prednisone": ["epc:corticosteroid"],
    "prednisolone": ["epc:corticosteroid"],
    "glipizide": ["epc:sulfonylurea"],
    "glyburide": ["epc:sulfonylurea"],
    "celecoxib": ["epc:nsaid"],
    "citalopram": ["epc:ssri", "epc:qt_prolonging"],
    "levothyroxine": ["epc:thyroid_hormone"],
    "ibuprofen": ["epc:nsaid"],
    "lisinopril": ["epc:ace_inhibitor"],
    "amoxicillin": ["epc:penicillin"],
    "clavulanate": ["epc:beta_lactamase_inhibitor"],
    "hydrochlorothiazide": ["epc:thiazide_diuretic"],
    "trimethoprim": ["epc:dhfr_inhibitor"],
    "sulfamethoxazole": ["epc:sulfonamide_antibacterial"],
    "sulfamethoxazole-trimethoprim": ["epc:sulfonamide_antibacterial", "epc:dhfr_inhibitor"],
    "acetaminophen-hydrocodone": ["epc:acetaminophen", "epc:opioid_agonist"],
    "amlodipine": ["epc:calcium_channel_blocker"],
    "losartan": ["epc:arb"],
    "metoprolol": ["epc:beta_blocker"],
    "carvedilol": ["epc:beta_blocker"],
    "furosemide": ["epc:loop_diuretic"],
    "spironolactone": ["epc:potassium_sparing_diuretic"],
    "simvastatin": ["epc:statin"],
    "rosuvastatin": ["epc:statin"],
    "pravastatin": ["epc:statin"],
    "enalapril": ["epc:ace_inhibitor"],
    "ramipril": ["epc:ace_inhibitor"],
    "warfarin": ["epc:vitamin_k_antagonist"],
    "rivaroxaban": ["epc:factor_xa_inhibitor"],
    "clopidogrel": ["epc:antiplatelet"],
    "aspirin": ["epc:salicylate", "epc:antiplatelet"],
    "potassium chloride": ["epc:potassium_supplement"],
    "amiodarone": ["epc:antiarrhythmic", "epc:qt_prolonging"],
    "digoxin": ["epc:cardiac_glycoside"],
    "diltiazem": ["epc:calcium_channel_blocker"],
    "clonidine": ["epc:alpha2_agonist"],
    "empagliflozin": ["epc:sglt2_inhibitor"],
    "semaglutide": ["epc:glp1_agonist"],
    "sitagliptin": ["epc:dpp4_inhibitor"],
    "insulin glargine": ["epc:insulin"],
    "insulin lispro": ["epc:insulin"],
    "methylprednisolone": ["epc:corticosteroid"],
    "ampicillin": ["epc:penicillin"],
    "cephalexin": ["epc:cephalosporin"],
    "azithromycin": ["epc:macrolide", "epc:qt_prolonging"],
    "clarithromycin": ["epc:macrolide", "epc:strong_cyp3a4_inhibitor", "epc:qt_prolonging"],
    "ciprofloxacin": ["epc:fluoroquinolone", "epc:qt_prolonging"],
    "levofloxacin": ["epc:fluoroquinolone", "epc:qt_prolonging"],
    "doxycycline": ["epc:tetracycline"],
    "metronidazole": ["epc:nitroimidazole"],
    "nitrofurantoin": ["epc:nitrofuran"],
    "fluconazole": ["epc:antifungal", "epc:qt_prolonging"],
    "terbinafine": ["epc:antifungal"],
    "sulfasalazine": ["epc:sulfonamide_antibacterial"],
    "sertraline": ["epc:ssri"],
    "fluoxetine": ["epc:ssri"],
    "escitalopram": ["epc:ssri", "epc:qt_prolonging"],
    "duloxetine": ["epc:snri"],
    "venlafaxine": ["epc:snri"],
    "bupropion": ["epc:atypical_antidepressant"],
    "trazodone": ["epc:atypical_antidepressant"],
    "amitriptyline": ["epc:tca", "epc:qt_prolonging"],
    "alprazolam": ["epc:benzodiazepine"],
    "lorazepam": ["epc:benzodiazepine"],
    "clonazepam": ["epc:benzodiazepine"],
    "zolpidem": ["epc:sedative_hypnotic"],
    "gabapentin": ["epc:anticonvulsant"],
    "pregabalin": ["epc:anticonvulsant"],
    "lamotrigine": ["epc:anticonvulsant"],
    "topiramate": ["epc:anticonvulsant"],
    "selegiline": ["epc:maoi"],
    "phenelzine": ["epc:maoi"],
    "tramadol": ["epc:opioid_agonist"],
    "morphine sulfate": ["epc:opioid_agonist"],
    "oxycodone": ["epc:opioid_agonist"],
    "oxycodone er": ["epc:opioid_agonist"],
    "naltrexone": ["epc:opioid_antagonist"],
    "acetaminophen": ["epc:acetaminophen"],
    "naproxen": ["epc:nsaid"],
    "meloxicam": ["epc:nsaid"],
    "ketorolac": ["epc:nsaid"],
    "omeprazole": ["epc:ppi"],
    "pantoprazole": ["epc:ppi"],
    "famotidine": ["epc:h2_blocker"],
    "albuterol sulfate": ["epc:beta2_agonist"],
    "fluticasone": ["epc:corticosteroid"],
    "montelukast": ["epc:leukotriene_antagonist"],
    "cetirizine": ["epc:h1_antihistamine"],
    "loratadine": ["epc:h1_antihistamine"],
    "diphenhydramine": ["epc:h1_antihistamine"],
    "cyclobenzaprine": ["epc:muscle_relaxant"],
    "allopurinol": ["epc:xanthine_oxidase_inhibitor"],
    "adalimumab": ["epc:tnf_blocker"],
    "sumatriptan": ["epc:triptan"],
    "hydrocodone": ["epc:opioid_agonist"],
    "rifampin": ["epc:strong_cyp3a4_inducer"],
}

# ---------------------------------------------------------------------------
# Step D: Immunological Allergy Groups (20 Groups; strictly Allergy != EPC)
# ---------------------------------------------------------------------------

ALLERGY_GROUPS: Dict[str, dict] = {
    "beta_lactam_penicillin": {
        "label": "Penicillin-class Beta-Lactam",
        "aliases": ["penicillin", "penicillins", "amoxicillin", "ampicillin"],
        "exclude_terms": [],
        "drugs": ["amoxicillin", "ampicillin"],
    },
    "beta_lactam_cephalosporin": {
        "label": "Cephalosporin Beta-Lactam",
        "aliases": ["cephalosporin", "cephalosporins", "cephalexin"],
        "exclude_terms": [],
        "drugs": ["cephalexin"],
    },
    "sulfonamide_antibacterial": {
        "label": "Sulfonamide Antibacterial (Sulfa)",
        "aliases": ["sulfa", "sulfonamide", "sulfonamides", "bactrim"],
        "exclude_terms": [
            "sulfate",
            "morphine sulfate",
            "albuterol sulfate",
            "ferrous sulfate",
            "magnesium sulfate",
        ],
        # NEVER include glipizide, glyburide, celecoxib, furosemide, hydrochlorothiazide, or sulfate salts!
        "drugs": ["sulfamethoxazole", "sulfasalazine"],
    },
    "nsaid": {
        "label": "NSAID Hypersensitivity",
        "aliases": ["nsaid", "nsaids", "nonsteroidal anti-inflammatory"],
        "exclude_terms": [],
        "drugs": ["ibuprofen", "naproxen", "celecoxib", "meloxicam", "ketorolac", "aspirin"],
    },
    "salicylate": {
        "label": "Salicylate / Aspirin",
        "aliases": ["aspirin", "salicylate", "salicylates"],
        "exclude_terms": [],
        "drugs": ["aspirin"],
    },
    "statin": {
        "label": "Statin",
        "aliases": ["statin", "statins"],
        "exclude_terms": [],
        "drugs": ["atorvastatin", "simvastatin", "rosuvastatin", "pravastatin"],
    },
    "ace_inhibitor": {
        "label": "ACE Inhibitor",
        "aliases": ["ace inhibitor", "ace inhibitors"],
        "exclude_terms": [],
        "drugs": ["lisinopril", "enalapril", "ramipril"],
    },
    "arb": {
        "label": "Angiotensin Receptor Blocker (ARB)",
        "aliases": ["arb", "angiotensin receptor blocker"],
        "exclude_terms": [],
        "drugs": ["losartan"],
    },
    "beta_blocker": {
        "label": "Beta-Blocker",
        "aliases": ["beta blocker", "beta-blocker"],
        "exclude_terms": [],
        "drugs": ["metoprolol", "carvedilol"],
    },
    "opioid_agonist": {
        "label": "Opioid Agonist",
        "aliases": ["opioid", "opioids", "narcotic", "morphine", "codeine", "hydrocodone"],
        "exclude_terms": [],
        "drugs": ["morphine sulfate", "oxycodone", "oxycodone er", "hydrocodone", "acetaminophen-hydrocodone", "tramadol"],
    },
    "corticosteroid": {
        "label": "Corticosteroid",
        "aliases": ["steroid", "steroids", "corticosteroid", "corticosteroids"],
        "exclude_terms": [],
        "drugs": ["prednisone", "prednisolone", "methylprednisolone", "fluticasone"],
    },
    "macrolide": {
        "label": "Macrolide Antibiotic",
        "aliases": ["macrolide", "macrolides", "erythromycin"],
        "exclude_terms": [],
        "drugs": ["azithromycin", "clarithromycin"],
    },
    "fluoroquinolone": {
        "label": "Fluoroquinolone Antibiotic",
        "aliases": ["fluoroquinolone", "fluoroquinolones", "quinolone"],
        "exclude_terms": [],
        "drugs": ["ciprofloxacin", "levofloxacin"],
    },
    "tetracycline": {
        "label": "Tetracycline Antibiotic",
        "aliases": ["tetracycline", "tetracyclines"],
        "exclude_terms": [],
        "drugs": ["doxycycline"],
    },
    "ssri": {
        "label": "SSRI Antidepressant",
        "aliases": ["ssri", "ssris"],
        "exclude_terms": [],
        "drugs": ["citalopram", "escitalopram", "sertraline", "fluoxetine"],
    },
    "sulfonylurea": {
        "label": "Sulfonylurea",
        "aliases": ["sulfonylurea", "sulfonylureas"],
        "exclude_terms": [],
        "drugs": ["glipizide", "glyburide"],
    },
    "benzodiazepine": {
        "label": "Benzodiazepine",
        "aliases": ["benzodiazepine", "benzodiazepines", "benzo"],
        "exclude_terms": [],
        "drugs": ["alprazolam", "lorazepam", "clonazepam"],
    },
    "ppi": {
        "label": "Proton Pump Inhibitor (PPI)",
        "aliases": ["ppi", "proton pump inhibitor"],
        "exclude_terms": [],
        "drugs": ["omeprazole", "pantoprazole"],
    },
    "h1_antihistamine": {
        "label": "H1 Antihistamine",
        "aliases": ["antihistamine", "antihistamines"],
        "exclude_terms": [],
        "drugs": ["hydroxyzine", "diphenhydramine", "cetirizine", "loratadine"],
    },
    "nitroimidazole": {
        "label": "Nitroimidazole Antibiotic",
        "aliases": ["metronidazole", "nitroimidazole"],
        "exclude_terms": [],
        "drugs": ["metronidazole"],
    },
}


# ---------------------------------------------------------------------------
# Step E: Pluggable DDI Adapters (ONC + Curated, DDInter, Prod Compendium Stub)
# ---------------------------------------------------------------------------

SUPPRESSED_FALSE_POSITIVE_PAIRS: Dict[FrozenSet[str], str] = {
    frozenset({"apixaban", "acetaminophen"}): (
        "Clinically verified non-interacting analgesic option for patients on Factor Xa anticoagulants (unlike NSAIDs)."
    ),
}


def _normalize_ddi_edge(
    a: str,
    b: str,
    severity: str,
    guidance: str,
    source: str,
) -> dict:
    a_low, b_low = a.lower().strip(), b.lower().strip()
    if a_low > b_low:
        a_low, b_low = b_low, a_low
    a_is_cls = a_low.startswith("epc:")
    b_is_cls = b_low.startswith("epc:")
    level = "class" if (a_is_cls and b_is_cls) else ("mixed" if (a_is_cls or b_is_cls) else "drug")
    return {
        "a": a_low,
        "b": b_low,
        "level": level,
        "severity": severity,
        "guidance": guidance,
        "source": source,
        "evidence_sources": [source],
        "has_source_conflict": False,
    }


class DDIAdapter(ABC):
    """Pluggable DDI source interface (supports ONC, DDInter CSV, or licensed FDB/Medi-Span feeds)."""

    @abstractmethod
    def load_edges(self, known_drugs: Set[str], known_classes: Set[str]) -> List[dict]:
        """Return normalized INTERACTS_WITH edge dicts."""


class ONCAndCuratedDDIAdapter(DDIAdapter):
    """Always-on commercial-safe DDI adapter: ONC High-Priority + outpatient FDA-curated pairs."""

    _ONC_EDGES: List[Tuple[str, str, str, str]] = [
        ("epc:ssri", "epc:maoi", "contraindicated", "Do not combine SSRIs with MAOIs due to life-threatening serotonin syndrome risk."),
        ("epc:snri", "epc:maoi", "contraindicated", "Do not combine SNRIs with MAOIs due to life-threatening serotonin syndrome risk."),
        ("epc:tca", "epc:maoi", "contraindicated", "Do not combine tricyclic antidepressants with MAOIs due to serotonin syndrome and hypertensive crisis risk."),
        ("epc:tca", "selegiline", "contraindicated", "Do not combine tricyclic antidepressants with selegiline due to serotonin syndrome risk."),
        ("fluoxetine", "epc:maoi", "contraindicated", "Do not combine fluoxetine with MAOIs; a five-week washout is required after stopping fluoxetine."),
        ("simvastatin", "epc:strong_cyp3a4_inhibitor", "contraindicated", "Do not combine simvastatin with strong CYP3A4 inhibitors like clarithromycin due to severe muscle injury risk."),
        ("epc:potassium_supplement", "epc:potassium_sparing_diuretic", "contraindicated", "Combining potassium supplements with potassium-sparing diuretics can cause dangerously high potassium levels."),
        ("epc:opioid_antagonist", "epc:opioid_agonist", "contraindicated", "Do not combine opioid antagonists like naltrexone with opioids; it blocks pain relief and causes acute withdrawal."),
        ("epc:qt_prolonging", "epc:qt_prolonging", "major", "Combining two QT-prolonging medications increases the risk of dangerous heart rhythm changes."),
        ("citalopram", "amiodarone", "major", "Combining citalopram with amiodarone increases the risk of dangerous QT heart rhythm prolongation."),
        ("tramadol", "epc:maoi", "contraindicated", "Do not combine tramadol with MAOIs due to severe serotonin syndrome and seizure risk."),
        ("bupropion", "epc:maoi", "contraindicated", "Do not combine bupropion with MAOIs due to severe hypertensive reaction risk."),
        ("sumatriptan", "epc:maoi", "contraindicated", "Do not combine sumatriptan with MAOIs due to increased risk of serotonin toxicity and elevated drug levels."),
        ("cyclobenzaprine", "epc:maoi", "contraindicated", "Do not combine cyclobenzaprine with MAOIs due to life-threatening serotonin syndrome and fever risk."),
        ("simvastatin", "amiodarone", "major", "Amiodarone increases simvastatin levels and muscle injury risk; check with your pharmacist on dose limits."),
    ]

    _CURATED_EDGES: List[Tuple[str, str, str, str]] = [
        ("atorvastatin", "epc:strong_cyp3a4_inhibitor", "major", "Strong CYP3A4 inhibitors like clarithromycin raise atorvastatin levels and muscle injury risk; limit atorvastatin dose or hold temporarily."),
        ("epc:factor_xa_inhibitor", "epc:nsaid", "major", "Avoid combining apixaban or rivaroxaban with NSAIDs like ibuprofen or naproxen due to bleeding risk."),
        ("epc:factor_xa_inhibitor", "epc:salicylate", "major", "Combining Factor Xa blood thinners with aspirin significantly increases bleeding risk unless specifically directed by your doctor."),
        ("epc:factor_xa_inhibitor", "epc:antiplatelet", "major", "Combining Factor Xa blood thinners with antiplatelets like clopidogrel significantly increases bleeding risk."),
        ("epc:factor_xa_inhibitor", "epc:strong_cyp3a4_inhibitor", "major", "Strong CYP3A4 inhibitors like clarithromycin raise blood thinner levels and increase bleeding risk."),
        ("epc:factor_xa_inhibitor", "epc:vitamin_k_antagonist", "major", "Combining Factor Xa blood thinners with warfarin significantly increases bleeding risk unless specifically supervised for bridging."),
        ("epc:factor_xa_inhibitor", "epc:factor_xa_inhibitor", "major", "Avoid taking two Factor Xa blood thinners together due to duplicate therapy and serious bleeding risk."),
        ("epc:factor_xa_inhibitor", "epc:strong_cyp3a4_inducer", "major", "Strong CYP3A4 inducers like rifampin markedly lower apixaban and rivaroxaban levels, reducing clot protection."),
        ("epc:vitamin_k_antagonist", "epc:strong_cyp3a4_inducer", "major", "Rifampin strongly accelerates warfarin breakdown and can drop INR sharply; close monitoring is required."),
        ("epc:vitamin_k_antagonist", "epc:nsaid", "major", "Avoid combining warfarin with NSAIDs such as ibuprofen or naproxen due to serious stomach and systemic bleeding risk."),
        ("epc:vitamin_k_antagonist", "epc:salicylate", "major", "Combining warfarin with aspirin increases serious bleeding risk; verify with your prescriber."),
        ("epc:vitamin_k_antagonist", "metronidazole", "major", "Metronidazole can sharply elevate INR and bleeding risk with warfarin; check with your pharmacist."),
        ("epc:vitamin_k_antagonist", "sulfamethoxazole", "major", "Sulfamethoxazole markedly increases warfarin effect and bleeding risk; close INR monitoring is required."),
        ("epc:vitamin_k_antagonist", "amoxicillin", "moderate", "Amoxicillin may elevate INR in patients taking warfarin; monitor closely for unusual bruising or bleeding."),
        ("epc:vitamin_k_antagonist", "fluconazole", "major", "Fluconazole significantly raises warfarin levels and bleeding risk; speak with your prescriber before combining."),
        ("epc:vitamin_k_antagonist", "amiodarone", "major", "Amiodarone strongly increases warfarin levels and bleeding risk; warfarin dose adjustment is usually required."),
        ("epc:corticosteroid", "epc:nsaid", "major", "Combining corticosteroids like prednisone with NSAIDs like ibuprofen increases the risk of stomach ulcers and gastrointestinal bleeding."),
        ("epc:corticosteroid", "epc:salicylate", "moderate", "Combining corticosteroids with aspirin increases the risk of stomach irritation and gastrointestinal bleeding."),
        ("epc:corticosteroid", "epc:fluoroquinolone", "major", "Combining corticosteroids with fluoroquinolone antibiotics increases the risk of tendon inflammation and tendon rupture."),
        ("epc:ace_inhibitor", "epc:potassium_supplement", "major", "Combining ACE inhibitors with potassium supplements can cause dangerously high blood potassium levels."),
        ("epc:ace_inhibitor", "epc:potassium_sparing_diuretic", "major", "Combining ACE inhibitors with spironolactone increases the risk of dangerously high potassium levels."),
        ("epc:ace_inhibitor", "epc:nsaid", "moderate", "Frequent NSAID use with ACE inhibitors can reduce blood pressure control and strain kidney function."),
        ("epc:ace_inhibitor", "epc:arb", "major", "Combining an ACE inhibitor with an ARB increases the risk of kidney injury, low blood pressure, and high potassium."),
        ("epc:arb", "epc:potassium_supplement", "major", "Combining ARBs like losartan with potassium supplements can cause dangerously high potassium levels."),
        ("epc:arb", "epc:potassium_sparing_diuretic", "major", "Combining ARBs with spironolactone increases the risk of dangerously high blood potassium."),
        ("epc:arb", "epc:nsaid", "moderate", "Combining ARBs with NSAIDs may reduce blood pressure control and increase kidney injury risk."),
        ("epc:ssri", "epc:nsaid", "moderate", "Combining SSRIs with NSAIDs increases the risk of gastrointestinal bleeding."),
        ("epc:ssri", "epc:salicylate", "moderate", "Combining SSRIs with aspirin increases the risk of stomach bleeding."),
        ("epc:ssri", "tramadol", "major", "Combining SSRIs with tramadol increases the risk of serotonin syndrome and seizures."),
        ("epc:ssri", "sumatriptan", "moderate", "Combining SSRIs with sumatriptan carries a risk of serotonin syndrome; report agitation or rapid heartbeat."),
        ("epc:snri", "tramadol", "major", "Combining SNRIs with tramadol increases the risk of serotonin syndrome and seizures."),
        ("epc:benzodiazepine", "epc:opioid_agonist", "contraindicated", "Combining benzodiazepines with opioids carries a boxed warning for severe sedation and fatal breathing depression."),
        ("gabapentin", "epc:opioid_agonist", "major", "Combining gabapentin with opioids increases the risk of severe drowsiness and dangerous breathing depression."),
        ("pregabalin", "epc:opioid_agonist", "major", "Combining pregabalin with opioids increases the risk of severe sedation and breathing depression."),
        ("clopidogrel", "omeprazole", "major", "Omeprazole reduces the activation of clopidogrel via CYP2C19 and may lower its heart-protective effect."),
        ("epc:sulfonylurea", "sulfamethoxazole", "major", "Sulfamethoxazole can cause severe low blood sugar when combined with sulfonylureas like glipizide or glyburide."),
        ("epc:sulfonylurea", "epc:fluoroquinolone", "major", "Fluoroquinolones can cause severe blood sugar swings or hypoglycemia when combined with sulfonylureas."),
        ("epc:beta_blocker", "diltiazem", "major", "Combining beta-blockers with diltiazem can cause dangerously slow heart rate or heart block."),
        ("digoxin", "amiodarone", "major", "Amiodarone raises digoxin levels and increases digoxin toxicity risk; dose reduction is typically needed."),
        ("allopurinol", "amoxicillin", "moderate", "Taking allopurinol with amoxicillin or ampicillin increases the chance of developing a skin rash."),
        ("levothyroxine", "epc:ppi", "moderate", "Proton pump inhibitors may reduce levothyroxine absorption; monitor thyroid levels with your doctor."),
        ("epc:nsaid", "epc:nsaid", "major", "Avoid taking two NSAIDs together due to duplicate therapy and high risk of stomach bleeding and kidney injury."),
        ("epc:salicylate", "epc:nsaid", "major", "Combining aspirin with NSAIDs like ibuprofen or naproxen increases stomach bleeding risk and can blunt aspirin's heart-protective effect."),
        ("epc:antiplatelet", "epc:nsaid", "major", "Combining antiplatelets like clopidogrel with NSAIDs increases the risk of serious stomach and systemic bleeding."),
    ]

    def load_edges(self, known_drugs: Set[str], known_classes: Set[str]) -> List[dict]:
        valid = known_drugs | known_classes
        edges: List[dict] = []
        for a, b, sev, guidance in self._ONC_EDGES:
            if a in valid and b in valid:
                edges.append(_normalize_ddi_edge(a, b, sev, guidance, "ONC-DDI"))
        for a, b, sev, guidance in self._CURATED_EDGES:
            if a in valid and b in valid:
                edges.append(_normalize_ddi_edge(a, b, sev, guidance, "FDA-CURATED"))
        return edges


class DDInterAdapter(DDIAdapter):
    """Optional hackathon CSV enricher for DDInter downloads (never overwrites curated edges)."""

    def __init__(self, ddinter_dir: Optional[Path] = None, brand_map: Optional[Dict[str, str]] = None):
        self.ddinter_dir = ddinter_dir
        self.brand_map = brand_map or {}

    def load_edges(self, known_drugs: Set[str], known_classes: Set[str]) -> List[dict]:
        if not self.ddinter_dir or not self.ddinter_dir.exists():
            return []
        edges: List[dict] = []
        required_cols = {"Drug_A", "Drug_B", "Level"}
        for csv_path in sorted(self.ddinter_dir.glob("ddinter_downloads_code_*.csv")):
            with csv_path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                fieldnames = set(reader.fieldnames or [])
                if not required_cols.issubset(fieldnames):
                    raise ValueError(
                        f"Malformed DDInter CSV {csv_path.name}: missing columns {sorted(required_cols - fieldnames)}"
                    )
                for row in reader:
                    raw_a = (row.get("Drug_A") or "").strip().lower()
                    raw_b = (row.get("Drug_B") or "").strip().lower()
                    level = (row.get("Level") or "").strip()
                    if level not in ("Major", "Moderate"):
                        continue
                    canon_a = raw_a if raw_a in known_drugs else self.brand_map.get(raw_a)
                    canon_b = raw_b if raw_b in known_drugs else self.brand_map.get(raw_b)
                    if not canon_a or not canon_b or canon_a == canon_b:
                        continue
                    if frozenset({canon_a, canon_b}) in SUPPRESSED_FALSE_POSITIVE_PAIRS:
                        continue
                    sev = "major" if level == "Major" else "moderate"
                    guidance = (
                        f"{level} interaction reported between {canon_a} and {canon_b}; "
                        "please consult your pharmacist before combining them."
                    )
                    edges.append(_normalize_ddi_edge(canon_a, canon_b, sev, guidance, "DDInter"))
        return edges


class CompendiumDDIAdapter(DDIAdapter):
    """Production swap-in interface for licensed commercial DDI compendia (FDB / Medi-Span / DrugBank Clinical)."""

    def load_edges(self, known_drugs: Set[str], known_classes: Set[str]) -> List[dict]:
        raise NotImplementedError("Configure licensed compendium feed for production")


# ---------------------------------------------------------------------------
# Step F: 50 Curated ISMP LASA Pairs + Build-Time Precomputed POCA
# ---------------------------------------------------------------------------

ISMP_LASA_PAIRS: List[Tuple[str, str, str]] = [
    ("hydralazine", "hydroxyzine", "Blood pressure vs. antihistamine/anxiety"),
    ("prednisone", "prednisolone", "Prodrug vs. active corticosteroid"),
    ("glipizide", "glyburide", "Sulfonylurea hypoglycemia risk"),
    ("celebrex", "celexa", "NSAID vs. SSRI antidepressant"),
    ("humalog", "humira", "Rapid-acting insulin vs. biologic"),
    ("lamictal", "lamisil", "Anticonvulsant vs. antifungal"),
    ("metformin", "metronidazole", "Diabetes medication vs. antibiotic"),
    ("clonidine", "klonopin", "Blood pressure vs. benzodiazepine"),
    ("tramadol", "trazodone", "Opioid analgesic vs. sedating antidepressant"),
    ("buspirone", "bupropion", "Anxiolytic vs. antidepressant"),
    ("topamax", "toprol", "Anticonvulsant/migraine vs. beta-blocker"),
    ("zyrtec", "zyprexa", "Antihistamine vs. antipsychotic"),
    ("albuterol", "atenolol", "Bronchodilator vs. beta-blocker"),
    ("amlodipine", "amiloride", "Calcium channel blocker vs. potassium-sparing diuretic"),
    ("celecoxib", "citalopram", "NSAID vs. SSRI antidepressant"),
    ("diltiazem", "diazepam", "Calcium channel blocker vs. benzodiazepine"),
    ("fluoxetine", "fluticasone", "SSRI antidepressant vs. corticosteroid"),
    ("duloxetine", "fluoxetine", "SNRI vs. SSRI antidepressant"),
    ("gabapentin", "gemfibrozil", "Anticonvulsant/nerve pain vs. lipid agent"),
    ("hydroxyzine", "hydromorphone", "Antihistamine vs. potent opioid"),
    ("levothyroxine", "liothyronine", "T4 vs. T3 thyroid hormone"),
    ("lisinopril", "loperamide", "ACE inhibitor vs. antidiarrheal"),
    ("lorazepam", "alprazolam", "Different potency benzodiazepines"),
    ("losartan", "valsartan", "Different ARB dosing profiles"),
    ("metoprolol", "metoclopramide", "Beta-blocker vs. GI prokinetic"),
    ("morphine sulfate", "hydromorphone", "Different potency Schedule II opioids"),
    ("naproxen", "naloxone", "NSAID vs. opioid reversal agent"),
    ("omeprazole", "esomeprazole", "Racemic vs. single-enantiomer PPI"),
    ("oxycodone", "oxycontin", "Immediate-release vs. extended-release opioid"),
    ("pantoprazole", "aripiprazole", "Acid reflux PPI vs. antipsychotic"),
    ("pravastatin", "atorvastatin", "Different potency statins"),
    ("sertraline", "cetirizine", "SSRI antidepressant vs. antihistamine"),
    ("simvastatin", "lovastatin", "Different potency statins"),
    ("sulfasalazine", "sulfamethoxazole", "Anti-inflammatory vs. sulfa antibiotic"),
    ("sumatriptan", "sitagliptin", "Migraine triptan vs. diabetes DPP-4 inhibitor"),
    ("venlafaxine", "desvenlafaxine", "Parent vs. active metabolite SNRI"),
    ("warfarin", "xarelto", "Vitamin K antagonist vs. Factor Xa inhibitor"),
    ("zoloft", "zocor", "SSRI antidepressant vs. statin"),
    ("xanax", "zantac", "Benzodiazepine vs. acid reducer"),
    ("advil", "aleve", "Ibuprofen vs. naproxen NSAIDs"),
    ("prilosec", "prozac", "Acid reflux PPI vs. SSRI antidepressant"),
    ("plavix", "paxil", "Antiplatelet vs. SSRI antidepressant"),
    ("norvasc", "navane", "Calcium channel blocker vs. antipsychotic"),
    ("cozaar", "zocor", "ARB blood pressure vs. statin"),
    ("lasix", "luvox", "Loop diuretic vs. SSRI antidepressant"),
    ("claritin", "clarinex", "Loratadine vs. desloratadine antihistamine"),
    ("benadryl", "benazepril", "Antihistamine vs. ACE inhibitor"),
    ("flagyl", "flomax", "Antibiotic vs. prostate alpha-blocker"),
    ("diflucan", "diprivan", "Antifungal vs. anesthetic"),
    ("prelone", "prilosec", "Corticosteroid vs. acid reflux PPI"),
]


def build_poca_lasa_edges(
    drug_names: Sequence[str],
    threshold: float = 0.65,
) -> List[dict]:
    """Compute build-time POCA LASA edges using phonetic-prefix + >=2 bigram blocking (M3)."""
    names = sorted({d.lower().strip() for d in drug_names if d and d.strip()})
    phon_buckets: Dict[str, List[int]] = {}
    bigram_postings: Dict[str, List[int]] = {}
    for idx, name in enumerate(names):
        pk = _phonetic_key(name)
        if pk:
            phon_buckets.setdefault(pk[0], []).append(idx)
        bgs = {name[i : i + 2] for i in range(len(name) - 1)}
        for bg in bgs:
            bigram_postings.setdefault(bg, []).append(idx)

    edges: List[dict] = []
    for i, a in enumerate(names):
        cand_counts: Dict[int, int] = {}
        bgs_a = {a[k : k + 2] for k in range(len(a) - 1)}
        for bg in bgs_a:
            for j in bigram_postings.get(bg, ()):
                if j > i:
                    cand_counts[j] = cand_counts.get(j, 0) + 1
        candidate_indices: Set[int] = {j for j, cnt in cand_counts.items() if cnt >= 2}
        pk = _phonetic_key(a)
        if pk:
            for j in phon_buckets.get(pk[0], ()):
                if j > i:
                    candidate_indices.add(j)

        for j in sorted(candidate_indices):
            b = names[j]
            score = poca_similarity(a, b)
            if score >= threshold:
                edges.append(
                    {
                        "a": a,
                        "b": b,
                        "source": "POCA",
                        "score": round(score, 3),
                        "risk": "High phonetic/orthographic similarity",
                    }
                )
    return edges


# ---------------------------------------------------------------------------
# Step G: Layman Term -> PharmClass Mappings
# ---------------------------------------------------------------------------

LAYMAN_TERMS: Dict[str, dict] = {
    "blood thinner": {
        "require_context_guard": False,
        "classes": ["epc:factor_xa_inhibitor", "epc:vitamin_k_antagonist", "epc:antiplatelet"],
    },
    "cholesterol": {
        "require_context_guard": False,
        "classes": ["epc:statin"],
    },
    "diabetes": {
        "require_context_guard": False,
        "classes": ["epc:biguanide", "epc:sulfonylurea", "epc:sglt2_inhibitor", "epc:glp1_agonist", "epc:dpp4_inhibitor", "epc:insulin"],
    },
    "blood sugar": {
        "require_context_guard": False,
        "classes": ["epc:biguanide", "epc:sulfonylurea", "epc:sglt2_inhibitor", "epc:glp1_agonist", "epc:dpp4_inhibitor", "epc:insulin"],
    },
    "antibiotic": {
        "require_context_guard": False,
        "classes": ["epc:penicillin", "epc:cephalosporin", "epc:macrolide", "epc:fluoroquinolone", "epc:tetracycline", "epc:nitroimidazole", "epc:sulfonamide_antibacterial", "epc:dhfr_inhibitor", "epc:nitrofuran"],
    },
    "blood pressure": {
        "require_context_guard": False,
        "classes": ["epc:ace_inhibitor", "epc:arb", "epc:beta_blocker", "epc:calcium_channel_blocker", "epc:arteriolar_vasodilator", "epc:thiazide_diuretic", "epc:loop_diuretic", "epc:potassium_sparing_diuretic", "epc:alpha2_agonist"],
    },
    "allergy": {
        "require_context_guard": True,
        "classes": ["epc:h1_antihistamine", "epc:leukotriene_antagonist"],
    },
    "itching": {
        "require_context_guard": False,
        "classes": ["epc:h1_antihistamine"],
    },
    "steroid": {
        "require_context_guard": False,
        "classes": ["epc:corticosteroid"],
    },
    "thyroid": {
        "require_context_guard": False,
        "classes": ["epc:thyroid_hormone"],
    },
    "acid reflux": {
        "require_context_guard": False,
        "classes": ["epc:ppi", "epc:h2_blocker"],
    },
    "heartburn": {
        "require_context_guard": False,
        "classes": ["epc:ppi", "epc:h2_blocker"],
    },
    "pain": {
        "require_context_guard": True,
        "classes": ["epc:nsaid", "epc:acetaminophen", "epc:opioid_agonist"],
    },
    "depression": {
        "require_context_guard": False,
        "classes": ["epc:ssri", "epc:snri", "epc:tca", "epc:atypical_antidepressant"],
    },
    "anxiety": {
        "require_context_guard": False,
        "classes": ["epc:benzodiazepine", "epc:ssri", "epc:snri", "epc:h1_antihistamine"],
    },
}


# ---------------------------------------------------------------------------
# Hardened openFDA / MedlinePlus Warning Cleaner & Optional Live Enrichment
# ---------------------------------------------------------------------------

_ABBREV_PATTERN = re.compile(
    r"\b(U\.S\.P|e\.g|i\.e|Dr|Mr|Mrs|Ms|mg|mcg|mL|approx|vs|no|vol|etc)\.",
    re.IGNORECASE,
)

_SPL_BOILERPLATE_PATTERN = re.compile(
    r"(?:advise the patient to read|fda-approved patient labeling|medication guide|"
    r"tell your healthcare provider about all|tell your doctor about all|"
    r"what is the most important information|call your doctor for medical advice|"
    r"report side effects to fda|see full prescribing information|"
    r"^TABLE\s+\d+|^Store\s+at\b|^Keep\s+out\s+of\s+reach\b)",
    re.IGNORECASE,
)


def _clean_fda_warning(raw_text: str, max_words: int = 32) -> str:
    """Extract a clean, complete sentence from raw openFDA/MedlinePlus text without mid-clause truncation."""
    if not raw_text:
        return ""
    text = html.unescape(raw_text)
    text = re.sub(r"<[^>]+>", " ", text)
    # Strip inline SPL cross-references like "(see Dosage (2.1) and Warnings (5.1))" or "[see Section 2.3]"
    text = re.sub(
        r"(?:\(\s*see\s+(?:[^()]|\([^()]*\))*\)|\[\s*see\s+(?:[^\[\]]|\[[^\[\]]*\])*\])",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"^(?:BOXED\s+WARNING|WARNING|WARNINGS\s+AND\s+PRECAUTIONS|DRUG\s+INTERACTIONS|"
        r"17\s+INFORMATION\s+FOR\s+PATIENTS|PATIENT\s+MEDICATION\s+INFORMATION|MEDICATION\s+GUIDE)[:\s-]*",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    )
    # Strip numbered SPL headers only when ending with an explicit colon or in ALL-CAPS (case-sensitive)
    text = re.sub(r"^\d+(?:\.\d+)?\s+[A-Za-z][A-Za-z\s/-]{1,35}:\s*", "", text)
    text = re.sub(r"^\d+(?:\.\d+)?\s+[A-Z][A-Z\s/-]{2,35}(?=\s+[A-Z][a-z]|\s*$)", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)

    protected = _ABBREV_PATTERN.sub(lambda m: f"{m.group(1)}<DOT>", text)
    sentences = [s.replace("<DOT>", ".").strip() for s in re.split(r"(?<=[.!?])\s+", protected) if s.strip()]

    clean_sentences = [s for s in sentences if not _SPL_BOILERPLATE_PATTERN.search(s)]
    for sent in clean_sentences:
        sent = re.sub(r"^\d+(?:\.\d+)?\s+(?=[A-Z])", "", sent).strip()
        sent = re.sub(r"\s+([.,;:!?])", r"\1", sent)
        words = sent.split()
        if 4 <= len(words) <= max_words:
            return sent if sent.endswith((".", "!", "?")) else f"{sent}."

    for sent in clean_sentences:
        sent = re.sub(r"^\d+(?:\.\d+)?\s+(?=[A-Z])", "", sent).strip()
        for clause in sent.split(";"):
            clause = re.sub(r"\s+([.,;:!?])", r"\1", clause.strip().rstrip(",;:"))
            words = clause.split()
            if 4 <= len(words) <= max_words:
                return f"{clause}."
    return ""


def _fetch_json(url: str, timeout: int = 6):
    req = urllib.request.Request(url, headers={"User-Agent": "RxVoice/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_medlineplus_summary(rxcui: str) -> str:
    if not rxcui or rxcui == "unknown":
        return ""
    try:
        url = (
            "https://connect.medlineplus.gov/service"
            "?mainSearchCriteria.v.cs=2.16.840.1.113883.6.88"
            f"&mainSearchCriteria.v.c={urllib.parse.quote(str(rxcui))}"
            "&knowledgeResponseType=application/json"
        )
        data = _fetch_json(url)
        entries = data.get("feed", {}).get("entry", [])
        if entries:
            summary_obj = entries[0].get("summary", {})
            raw_summary = summary_obj.get("_value") or summary_obj.get("value") or ""
            return _clean_fda_warning(raw_summary, max_words=32)
    except Exception:
        pass
    return ""


def _enrich_drug_live(drug_name: str, drug_meta: dict, brand_to_drug: Dict[str, str]) -> Set[str]:
    """Optional offline-build enrichment from RxNorm, openFDA (combo-first + OTC stopword filter), and MedlinePlus."""
    contributed_sources: Set[str] = set()
    ingredients = [p.strip() for p in re.split(r"[-/]", drug_name) if p.strip()]
    if not drug_meta.get("rxcui") or drug_meta["rxcui"] == "unknown":
        try:
            q = urllib.parse.quote(drug_name)
            rx_data = _fetch_json(f"https://rxnav.nlm.nih.gov/REST/rxcui.json?name={q}")
            ids = rx_data.get("idGroup", {}).get("rxnormId", [])
            if ids:
                drug_meta["rxcui"] = ids[0]
                contributed_sources.add("RxNorm")
        except Exception:
            pass

    # Query openFDA with full drug name first (fixes Bug #13 combo query), falling back to primary ingredient
    fda_results = []
    matched_query_term = ""
    queries = [drug_name] + ([ingredients[0]] if len(ingredients) > 1 else [])
    for query_term in queries:
        q = urllib.parse.quote(query_term)
        for product_type in ("HUMAN PRESCRIPTION DRUG", "HUMAN OTC DRUG"):
            try:
                pt_q = urllib.parse.quote(product_type)
                url = (
                    f'https://api.fda.gov/drug/label.json?search=openfda.generic_name:"{q}"'
                    f'+AND+openfda.product_type:"{pt_q}"&sort=effective_time:desc&limit=5'
                )
                fda_data = _fetch_json(url)
                fda_results = fda_data.get("results", [])
                if fda_results:
                    matched_query_term = query_term
                    contributed_sources.add("openFDA")
                    break
            except Exception:
                continue
        if fda_results:
            break

    fda_warning = ""
    added_brands = 0
    allow_brand_ingest = matched_query_term.lower().strip() == drug_name.lower().strip()
    for rec in fda_results:
        if allow_brand_ingest:
            for bn in rec.get("openfda", {}).get("brand_name", []):
                clean_bn = bn.strip().lower()
                if (
                    clean_bn
                    and clean_bn != drug_name.lower()
                    and not _is_generic_otc_brand(clean_bn)
                    and len(clean_bn.split()) <= 2
                    and re.fullmatch(r"[a-z][a-z\s-]{2,24}", clean_bn)
                    and clean_bn not in brand_to_drug
                    and added_brands < 3
                ):
                    brand_to_drug[clean_bn] = drug_name.lower()
                    added_brands += 1
        if not fda_warning:
            for field in (
                "spl_medguide",
                "patient_medication_information",
                "information_for_patients",
                "warnings_and_cautions",
                "warnings",
            ):
                arr = rec.get(field)
                if arr:
                    cleaned = _clean_fda_warning(" ".join(arr), max_words=32)
                    if cleaned:
                        fda_warning = cleaned
                        break

    if not drug_meta.get("warning"):
        medline_warning = _fetch_medlineplus_summary(drug_meta.get("rxcui", ""))
        if medline_warning:
            contributed_sources.add("MedlinePlus")
        drug_meta["warning"] = (
            medline_warning
            or fda_warning
            or "Follow prescriber instructions and consult your pharmacist with any questions."
        )
    return contributed_sources


# ---------------------------------------------------------------------------
# Step H: Build-Time Clinical Integrity Validator
# ---------------------------------------------------------------------------

def validate_kg(kg_dict: dict) -> None:
    """Validate schema, counts, referential integrity, and clinical safety invariants before writing artifact."""
    validate_kg_schema(kg_dict)
    nodes = kg_dict.get("nodes", {})
    edges = kg_dict.get("edges", {})

    drugs = nodes.get("drugs", {})
    brands = nodes.get("brands", [])
    pharm_classes = nodes.get("pharm_classes", {})
    allergy_groups = nodes.get("allergy_groups", {})

    interacts_with = edges.get("interacts_with", [])
    lasa_risk = edges.get("lasa_risk", [])

    # 1. Count checks
    if len(drugs) < 70:
        raise ValueError(f"KG validation failed: expected >= 70 drugs, got {len(drugs)}")
    if len(brands) < 100:
        raise ValueError(f"KG validation failed: expected >= 100 brands, got {len(brands)}")
    if len(pharm_classes) < 30:
        raise ValueError(f"KG validation failed: expected >= 30 pharm_classes, got {len(pharm_classes)}")
    if len(allergy_groups) < 18:
        raise ValueError(f"KG validation failed: expected >= 18 allergy_groups, got {len(allergy_groups)}")
    if len(interacts_with) < 50:
        raise ValueError(f"KG validation failed: expected >= 50 interacts_with edges, got {len(interacts_with)}")
    if len(lasa_risk) < 50:
        raise ValueError(f"KG validation failed: expected >= 50 lasa_risk edges, got {len(lasa_risk)}")

    # 2. Clinical invariants
    kg = PharmacyKG.from_dict(kg_dict, validate=False)
    checks = [
        (kg.canonicalize("Eliquis") == "apixaban", "Eliquis must canonicalize to apixaban"),
        (kg.canonicalize("Augmentin") == "amoxicillin-clavulanate", "Augmentin must canonicalize to amoxicillin-clavulanate"),
        (kg.canonicalize("Toprol XL") == "metoprolol", "Toprol XL must canonicalize to metoprolol"),
        (kg.canonicalize("paxil") is None, "warning-only LASA term paxil must NOT canonicalize"),
        (kg.check_allergy_conflict("Amoxicillin", "ampicillin") is not None, "Amoxicillin allergy must conflict with ampicillin"),
        (kg.check_allergy_conflict("Penicillin", "amoxicillin-clavulanate") is not None, "Penicillin allergy must conflict with amoxicillin-clavulanate"),
        (kg.check_allergy_conflict("Morphine", "acetaminophen-hydrocodone") is not None, "Morphine/opioid allergy must conflict with acetaminophen-hydrocodone"),
        (kg.check_allergy_conflict("Ibuprofen", "celecoxib") is not None, "Ibuprofen allergy must conflict with celecoxib"),
        (kg.check_allergy_conflict("Sulfa", "morphine sulfate") is None, "Sulfa allergy must NOT conflict with morphine sulfate"),
        (kg.check_allergy_conflict("Sulfa", "albuterol sulfate") is None, "Sulfa allergy must NOT conflict with albuterol sulfate"),
        (kg.check_allergy_conflict("Sulfa", "glipizide") is None, "Sulfa allergy must NOT conflict with glipizide"),
        (kg.check_allergy_conflict("Sulfa", "sulfamethoxazole") is not None, "Sulfa allergy must conflict with sulfamethoxazole"),
        (kg.check_interaction("apixaban", "ibuprofen") is not None, "apixaban + ibuprofen must have a DDI edge"),
        (kg.check_interaction("apixaban", "rifampin") is not None, "apixaban + rifampin must have a DDI edge"),
        (kg.check_interaction("apixaban", "warfarin") is not None, "apixaban + warfarin must have a DDI edge"),
        (kg.check_interaction("prednisone", "ibuprofen") is not None, "prednisone + ibuprofen must have a DDI edge"),
        (kg.check_interaction("pravastatin", "clarithromycin") is None, "pravastatin + clarithromycin must NOT falsely trigger CYP3A4 statin DDI"),
        (kg.check_interaction("simvastatin", "clarithromycin") is not None, "simvastatin + clarithromycin must trigger CYP3A4 DDI"),
        (kg.check_interaction("apixaban", "acetaminophen") is None, "apixaban + acetaminophen must NOT have a DDI edge"),
        (kg.is_lasa_pair("hydralazine", "hydroxyzine") is True, "hydralazine/hydroxyzine must be a LASA pair"),
        (kg.is_lasa_pair("celecoxib", "citalopram") is True, "celecoxib/citalopram must be a LASA pair"),
        (kg.get_schedule_status("oxycodone") == "C-II", "oxycodone must be DEA C-II"),
        (kg.get_schedule_status("oxycodone HCl") == "C-II", "oxycodone HCl must resolve to DEA C-II"),
        (kg.get_schedule_status("morphine sulfate") == "C-II", "morphine sulfate must be DEA C-II"),
        (kg.get_schedule_status("apixaban") == "UNSCHEDULED", "apixaban must be UNSCHEDULED"),
        (kg.get_schedule_status("blorpril") == "UNKNOWN", "unknown drug must fail closed to UNKNOWN"),
    ]
    for ok, msg in checks:
        if not ok:
            raise ValueError(f"KG clinical invariant failed: {msg}")


# ---------------------------------------------------------------------------
# Main Compiler Entry Point
# ---------------------------------------------------------------------------

_DDI_SEVERITY_ORDER = {"contraindicated": 3, "major": 2, "moderate": 1}
_CURATED_DDI_SOURCES = frozenset({"ONC-DDI", "FDA-CURATED"})


def build_kg(
    output_path: Optional[Path] = None,
    fetch_live: bool = False,
    ddinter_dir: Optional[Path] = None,
) -> dict:
    """Compile, validate, and write data/pharmacy_kg.json (v1.0)."""
    out_path = Path(output_path) if output_path is not None else (DATA_DIR / "pharmacy_kg.json")

    # Step A: Drugs (closed dea_schedule enum + phonetic_status tracking)
    drugs: Dict[str, dict] = {}
    for k, v in SEED_DRUGS.items():
        d_low = k.lower().strip()
        meta = dict(v)
        if meta.get("dea_schedule") is None:
            meta["dea_schedule"] = "UNSCHEDULED"
        pstatus = meta.get("phonetic_status")
        if pstatus not in VALID_PHONETIC_STATUSES:
            meta["phonetic_status"] = "prefer_phonetic" if meta.get("prefer_phonetic") else "unreviewed"
        drugs[d_low] = meta

    # Step B: Brands & Brand ProductSpecs (with optional live enrichment)
    brand_to_drug: Dict[str, str] = {
        b.lower().strip(): d.lower().strip()
        for b, d in CURATED_BRANDS.items()
        if d.lower().strip() in drugs
    }
    live_sources: Set[str] = set()
    if fetch_live:
        for drug_name, drug_meta in drugs.items():
            live_sources.update(_enrich_drug_live(drug_name, drug_meta, brand_to_drug))

    brands = sorted(brand_to_drug.keys())
    brand_set = set(brands)
    tradename_of = [[b, brand_to_drug[b]] for b in brands]
    brand_specs: Dict[str, dict] = {
        b.lower().strip(): dict(spec)
        for b, spec in CURATED_BRAND_SPECS.items()
        if b.lower().strip() in brand_set and str(spec.get("ingredient", "")).lower().strip() in drugs
    }

    # Combination ingredients
    contains_ingredient = [
        [combo.lower().strip(), ing.lower().strip()]
        for combo, ing in COMBO_INGREDIENTS
        if combo.lower().strip() in drugs and ing.lower().strip() in drugs
    ]

    # Step C: Pharmacologic classes
    pharm_classes = {k.lower().strip(): dict(v) for k, v in PHARM_CLASSES.items()}
    has_class: List[List[str]] = []
    for drug_name, cls_list in DRUG_CLASSES.items():
        d_low = drug_name.lower().strip()
        if d_low not in drugs:
            continue
        for cid in cls_list:
            c_low = cid.lower().strip()
            if c_low in pharm_classes:
                has_class.append([d_low, c_low])

    # Step D: Immunological Allergy Groups
    allergy_groups: Dict[str, dict] = {}
    in_allergy_group: List[List[str]] = []
    for grp_id, grp_def in ALLERGY_GROUPS.items():
        g_low = grp_id.lower().strip()
        allergy_groups[g_low] = {
            "label": grp_def["label"],
            "aliases": [a.lower().strip() for a in grp_def.get("aliases", [])],
            "exclude_terms": [e.lower().strip() for e in grp_def.get("exclude_terms", [])],
        }
        for d in grp_def.get("drugs", []):
            d_low = d.lower().strip()
            if d_low in drugs:
                in_allergy_group.append([d_low, g_low])

    # Step E: DDI Edges merged across adapters by highest severity + conflict provenance (H9)
    known_drugs = set(drugs.keys())
    known_classes = set(pharm_classes.keys())
    adapters: List[DDIAdapter] = [
        ONCAndCuratedDDIAdapter(),
        DDInterAdapter(ddinter_dir=ddinter_dir, brand_map=brand_to_drug),
    ]
    raw_edges_by_pair: Dict[Tuple[str, str], List[dict]] = {}
    for adapter in adapters:
        for edge in adapter.load_edges(known_drugs, known_classes):
            pair = (edge["a"], edge["b"])
            raw_edges_by_pair.setdefault(pair, []).append(edge)

    interacts_with: List[dict] = []
    active_ddi_sources: Set[str] = set()
    for pair in sorted(raw_edges_by_pair.keys()):
        contributing = raw_edges_by_pair[pair]
        ev_sources: List[str] = []
        for e in contributing:
            src = e["source"]
            if src not in ev_sources:
                ev_sources.append(src)
            active_ddi_sources.add(src)
        severities = {e["severity"] for e in contributing}
        has_conflict = len(severities) > 1
        max_sev_edge = max(contributing, key=lambda e: _DDI_SEVERITY_ORDER.get(e["severity"], 0))
        curated_edges = [e for e in contributing if e["source"] in _CURATED_DDI_SOURCES]
        if curated_edges:
            guidance_edge = max(
                curated_edges,
                key=lambda e: (1 if e["source"] == "ONC-DDI" else 0, _DDI_SEVERITY_ORDER.get(e["severity"], 0)),
            )
        else:
            guidance_edge = max_sev_edge

        merged_edge = {
            "a": pair[0],
            "b": pair[1],
            "level": max_sev_edge["level"],
            "severity": max_sev_edge["severity"],
            "guidance": guidance_edge["guidance"],
            "source": guidance_edge["source"],
            "evidence_sources": ev_sources,
            "has_source_conflict": has_conflict,
        }
        interacts_with.append(merged_edge)

    # Step F: LASA Edges (50 ISMP + brand-to-generic propagation + precomputed POCA >= 0.65)
    lasa_by_pair: Dict[Tuple[str, str], dict] = {}

    def _put_lasa(x: str, y: str, source: str, score: float, risk: str) -> None:
        a_low, b_low = x.lower().strip(), y.lower().strip()
        if not a_low or not b_low or a_low == b_low:
            return
        if a_low > b_low:
            a_low, b_low = b_low, a_low
        pair = (a_low, b_low)
        existing = lasa_by_pair.get(pair)
        if existing is None:
            lasa_by_pair[pair] = {
                "a": a_low,
                "b": b_low,
                "source": source,
                "score": round(score, 3),
                "risk": risk,
            }
        elif existing["source"] != "ISMP" and source == "ISMP":
            lasa_by_pair[pair] = {
                "a": a_low,
                "b": b_low,
                "source": "ISMP",
                "score": round(max(score, existing["score"]), 3),
                "risk": risk,
            }

    for raw_a, raw_b, risk in ISMP_LASA_PAIRS:
        a_low, b_low = raw_a.lower().strip(), raw_b.lower().strip()
        score = poca_similarity(a_low, b_low)
        _put_lasa(a_low, b_low, "ISMP", score, risk)
        canon_a = brand_to_drug.get(a_low, a_low)
        canon_b = brand_to_drug.get(b_low, b_low)
        if (canon_a, canon_b) != (a_low, b_low) and canon_a != canon_b and canon_a in drugs and canon_b in drugs:
            _put_lasa(canon_a, canon_b, "ISMP", poca_similarity(canon_a, canon_b), risk)

    for edge in build_poca_lasa_edges(list(drugs.keys()), threshold=0.65):
        _put_lasa(edge["a"], edge["b"], edge["source"], edge["score"], edge["risk"])

    lasa_risk = [lasa_by_pair[k] for k in sorted(lasa_by_pair.keys())]
    warning_only_lasa_terms = sorted(
        {
            ep
            for edge in lasa_risk
            for ep in (edge["a"], edge["b"])
            if ep not in drugs and ep not in brand_set
        }
    )

    # Step G: Layman Terms
    layman_terms: Dict[str, dict] = {}
    layman_maps_to_class: List[List[str]] = []
    for phrase, cfg in LAYMAN_TERMS.items():
        p_low = phrase.lower().strip()
        layman_terms[p_low] = {"require_context_guard": bool(cfg.get("require_context_guard", False))}
        for cid in cfg.get("classes", []):
            c_low = cid.lower().strip()
            if c_low in pharm_classes:
                layman_maps_to_class.append([p_low, c_low])

    # Dynamic provenance sources (H9): only include sources that actually ran and contributed
    dynamic_sources: List[str] = ["Curated-Seed"]
    for src in ("ONC-DDI", "FDA-CURATED", "DDInter"):
        if src in active_ddi_sources:
            dynamic_sources.append(src)
    if lasa_risk:
        dynamic_sources.append("ISMP-POCA")
    for src in ("RxNorm", "openFDA", "MedlinePlus"):
        if src in live_sources:
            dynamic_sources.append(src)

    kg_dict = {
        "schema_version": "1.0",
        "scale_profile": "hackathon_top80",
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sources": dynamic_sources,
        "nodes": {
            "drugs": drugs,
            "brands": brands,
            "brand_specs": brand_specs,
            "warning_only_lasa_terms": warning_only_lasa_terms,
            "pharm_classes": pharm_classes,
            "allergy_groups": allergy_groups,
            "layman_terms": layman_terms,
        },
        "edges": {
            "tradename_of": tradename_of,
            "contains_ingredient": contains_ingredient,
            "has_class": has_class,
            "in_allergy_group": in_allergy_group,
            "interacts_with": interacts_with,
            "lasa_risk": lasa_risk,
            "layman_maps_to_class": layman_maps_to_class,
        },
    }

    # Step H: Mandatory Build-Time Clinical Integrity Validation
    validate_kg(kg_dict)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Compact-indented JSON keeps file clean, readable, and < 100 KB
    out_path.write_text(json.dumps(kg_dict, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    return kg_dict


if __name__ == "__main__":
    kg = build_kg(fetch_live=False)
    print(
        f"Built validated PharmacyKG: {len(kg['nodes']['drugs'])} drugs, "
        f"{len(kg['nodes']['brands'])} brands, "
        f"{len(kg['nodes']['pharm_classes'])} classes, "
        f"{len(kg['nodes']['allergy_groups'])} allergy groups, "
        f"{len(kg['edges']['interacts_with'])} DDIs, "
        f"{len(kg['edges']['lasa_risk'])} LASA edges."
    )
