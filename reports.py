"""Session-only downloads. Nothing is written to a temporary file."""
from io import BytesIO
import re

import pandas as pd
from openpyxl import Workbook


def csv_text(value: object) -> object:
    """Keep spreadsheet-like text literal in both CSV reports and table downloads."""
    if isinstance(value, str) and re.match(r"^[\s\x00-\x1f\ufeff\u200b]*[=+@\-＝＋－＠]", value):
        return "'" + value
    return value


def report_bytes(frame: pd.DataFrame, excel: bool = False) -> bytes:
    """Export the ranking or rejection list, keeping identifiers as text."""
    data = frame.copy()
    if excel:
        book = Workbook()
        sheet = book.active
        sheet.title = "Customers"
        sheet.append(list(data.columns))
        id_col = data.columns.get_loc("customerID") + 1
        for i, row in enumerate(data.itertuples(index=False, name=None), start=2):
            sheet.append(row)
            sheet.cell(i, id_col).data_type = "s"
        stream = BytesIO()
        book.save(stream)
        return stream.getvalue()
    data["customerID"] = data["customerID"].map(csv_text)
    return data.to_csv(index=False).encode("utf-8-sig")
