"""

Regression tests for the species selected in a camera-trap CSV report.

"""

import csv
import json

from megadetector.postprocessing.generate_csv_report import generate_csv_report


def test_csv_selects_top_scoring_classification(tmp_path):
    candidates = [
        [['1',0.2],['2',0.8]],
        [['2',0.8],['1',0.2]],
        [['2',0.8],['1',0.8]],
        [['1',0.1],['2',0.2]],
    ]
    source = tmp_path / 'detections.json'
    report = tmp_path / 'report.csv'
    detections = [
        {'category':'1','conf':0.9,'classifications':items}
        for items in candidates
    ]
    source.write_text(json.dumps({
        'detection_categories': {'1':'animal'},
        'classification_categories': {'1':'jaguar','2':'tapir'},
        'images': [{'file':'station/image.jpg','detections':detections}]
    }))
    generate_csv_report(str(source),str(report),detection_confidence_threshold=0.5,
                        classification_confidence_threshold=0.8)
    with report.open(newline='',encoding='utf-8') as stream:
        rows = {r['classification_category']:r for r in csv.DictReader(stream)}
    assert set(rows) == {'tapir',''}
    assert rows['tapir']['count'] == '3'
    assert float(rows['tapir']['max_classification_confidence']) == 0.8
    assert rows['']['count'] == '1'
