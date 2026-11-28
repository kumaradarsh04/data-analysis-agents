import pandas as pd
import numpy as np

def predict(bundle, frame):
    missing=set(bundle["features"])-set(frame.columns)
    if missing: raise ValueError("Missing features: "+str(sorted(missing)))
    frame=frame[bundle["features"]].copy()
    for c in bundle["numeric"]:
        frame[c]=pd.to_numeric(frame[c],errors="raise").replace([np.inf,-np.inf],np.nan)
    for c in bundle["categorical"]:
        frame[c]=frame[c].map(lambda v: np.nan if pd.isna(v) else str(v))
    return bundle["model"].predict(frame)
