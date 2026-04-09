# src/common/date_utils.py
from datetime import date, datetime

def today() -> date:
    """Return today's date (system local date)."""
    return date.today()

def quarter_end(d: date) -> date:
    """Return the last day of the quarter for the given date."""
    q = (d.month - 1) // 3 + 1
    if q == 1:
        return date(d.year, 3, 31)
    elif q == 2:
        return date(d.year, 6, 30)
    elif q == 3:
        return date(d.year, 9, 30)
    else:
        return date(d.year, 12, 31)
    

def parse_iso_date(s: str) -> date:
    """Parse a date string in ISO format (YYYY-MM-DD) and return a date object."""
    return datetime.fromisoformat(s).date()
