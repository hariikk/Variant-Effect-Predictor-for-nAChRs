#!/bin/bash
cd "C:/Users/harik/Downloads/Computational Chemistry/Variant-Effect-Predictor-for-nAChRs"
export PYTHONIOENCODING=utf8
python -I -X utf8 data_hunt/extract_rows.py PMC3676432 PMC8382285 PMC9531584 PMC5834227 PMC12896272 > data_hunt/extract_cit.log 2>&1
python -I -X utf8 data_hunt/abstract_llm.py --src candidates_pubmed2.csv --out abstract_llm2.csv > data_hunt/abstract_llm2.log 2>&1
python -I -X utf8 data_hunt/abstract_llm.py --src candidates_citations.csv --out abstract_llm3.csv > data_hunt/abstract_llm3.log 2>&1
