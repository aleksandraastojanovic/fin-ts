"""Annual walk-forward evaluation shared by all models.

Planned (Phase 2): for each test year, fit on data before that year, forecast each
day using information up to the previous day, and store predictions with regime labels.
"""
