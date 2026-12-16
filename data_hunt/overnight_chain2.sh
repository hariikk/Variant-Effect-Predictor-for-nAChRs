#!/bin/bash
cd "C:/Users/harik/Downloads/Computational Chemistry/Variant-Effect-Predictor-for-nAChRs"
export PYTHONIOENCODING=utf8
python -I -X utf8 data_hunt/extract_rows.py $(cat data_hunt/_scan_queue.txt) > data_hunt/extract_scan.log 2>&1
