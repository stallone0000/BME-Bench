sed -i 's/raise NotImplementedError/return np.r_[record["nominal"],0.] if len(record["width"])%2 else record["nominal"]*np.nan/' unit_cell.py
