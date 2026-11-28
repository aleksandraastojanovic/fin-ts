"""Rolling input windows for the neural models.

Planned (Phase 3): build (window -> next-day return) samples in which the input
for day t ends at t-1, and fit scalers on training data only.
"""
