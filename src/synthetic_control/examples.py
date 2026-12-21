"""Controlled artificial example used for intuition and regression checks."""
import numpy as np
import pandas as pd


def artificial_panel(effect=-5.0, shift=0.0):
    years = np.arange(1, 25)
    a = 20 + 2 * years
    b = 70 - years + 0.2 * years ** 2
    treated = .25 * a + .75 * b + effect * (years >= 13) + shift
    return pd.DataFrame({"Treated": treated, "A": a, "B": b}, index=pd.Index(years, name="year"))
