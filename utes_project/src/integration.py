import pandas as pd

def demand_aware_score(base_score, forecast_visits, current_visits):
    ratio = (forecast_visits + 1) / (current_visits + 1)
    multiplier = min(2.0, max(0.5, 1.0 + 0.5*(ratio-1)))
    return base_score * multiplier

if __name__ == '__main__':
    print('Integration helper loaded')