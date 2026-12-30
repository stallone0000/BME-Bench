"""In-memory adapter for normalized bins and phased pileups."""
import numpy as np
import pandas as pd


def prep_input_table(data):
    shape = data['A'].shape
    cell_table = pd.DataFrame({k: data[k].ravel() for k in ('A', 'B')})
    b = pd.DataFrame({k: data[k].ravel() for k in ('obs', 'expected')})
    rdr = b['obs'].values/b['expected'].values
    cell_table.loc[:,'TOTAL'] = cell_table['A'] + cell_table['B']
    cell_table.loc[:,'pBAF'] = cell_table['B'] / (cell_table['TOTAL'] + 1e-10)
    cell_table.loc[:,'BAF'] = cell_table['pBAF'].apply(lambda x: min(x, 1-x))
    cell_table.loc[:,'MAJOR'] = cell_table[['A','B']].max(axis=1)
    cell_table.loc[:,'MINOR'] = cell_table[['A','B']].min(axis=1)
    cell_table['RDR'] = rdr
    cell_table['OBS'] = b['obs']
    cell_table['EXP'] = b['expected']
    return {k: cell_table[k].to_numpy().reshape(shape) for k in cell_table}


# EDIT BELOW
def evidence(table, qc, states):
    """Return log evidence by cell, bin, integer state and amplification state."""
    raise NotImplementedError
