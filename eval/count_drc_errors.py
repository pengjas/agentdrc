# KLayout script: print the number of DRC violations in a report database.
# Usage: klayout -b -rd report=<report.lyrdb> -r count_drc_errors.py
import pya

IGNORED = {"V5.M6.AUX.2"}  # auxiliary rule of the ASAP7 deck, not a real violation

db = pya.ReportDatabase()
db.load(report)  # noqa: F821  (`report` is injected by `klayout -rd`)
print(sum(1 for item in db.each_item() if db.category_by_id(item.category_id()).name() not in IGNORED))
