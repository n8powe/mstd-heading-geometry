"""Original simple-XLSX reader, extracted without project dependencies."""
from __future__ import annotations
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET
from typing import List,Dict
import numpy as np
import pandas as pd
XLSX_NS={"m":"http://schemas.openxmlformats.org/spreadsheetml/2006/main"}

def column_index(cell_ref: str) -> int:
    letters = ''.join((ch for ch in str(cell_ref) if ch.isalpha()))
    idx = 0
    for ch in letters.upper():
        idx = idx * 26 + ord(ch) - ord('A') + 1
    return idx - 1

def read_simple_xlsx(path: Path) -> pd.DataFrame:
    """Read the first sheet from a simple xlsx without requiring openpyxl."""
    path = Path(path)
    with ZipFile(path) as zf:
        shared_strings: List[str] = []
        if 'xl/sharedStrings.xml' in zf.namelist():
            root = ET.fromstring(zf.read('xl/sharedStrings.xml'))
            for si in root.findall('m:si', XLSX_NS):
                shared_strings.append(''.join((t.text or '' for t in si.findall('.//m:t', XLSX_NS))))
        workbook = ET.fromstring(zf.read('xl/workbook.xml'))
        first_sheet = workbook.find('.//m:sheets/m:sheet', XLSX_NS)
        if first_sheet is None:
            raise ValueError(f'{path} does not contain a worksheet')
        sheet_xml = 'xl/worksheets/sheet1.xml'
        root = ET.fromstring(zf.read(sheet_xml))
    rows: List[Dict[int, object]] = []
    for row in root.findall('.//m:sheetData/m:row', XLSX_NS):
        values: Dict[int, object] = {}
        for cell in row.findall('m:c', XLSX_NS):
            value_node = cell.find('m:v', XLSX_NS)
            if value_node is None:
                continue
            raw = value_node.text
            if cell.attrib.get('t') == 's':
                value: object = shared_strings[int(raw)]
            else:
                try:
                    value = float(raw)
                except (TypeError, ValueError):
                    value = raw
            values[column_index(cell.attrib.get('r', ''))] = value
        rows.append(values)
    if not rows:
        raise ValueError(f'{path} contains no rows')
    max_col = max((max(row.keys(), default=0) for row in rows))
    header = [str(rows[0].get(i, '')).strip() for i in range(max_col + 1)]
    data = [[row.get(i, np.nan) for i in range(max_col + 1)] for row in rows[1:]]
    df = pd.DataFrame(data, columns=header)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    return df
