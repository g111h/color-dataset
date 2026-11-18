"""Regression checks for custom five-seed data alignment after relocation."""
from pathlib import Path
import runpy
import numpy as np
import pandas as pd
import pytest

MODULE=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/summarize_five_seed.py'))

@pytest.fixture
def inputs():
    manifest=pd.DataFrame({'sample_id':['s1','s2'],'color_a':['C1-1','C2-1'],'color_b':['C3-1','C4-1']})
    targets=np.array([[30.,1.,2.],[60.,3.,4.]])
    frame=pd.DataFrame({'sample_id':['s2','s1'],'true_L':[60.,30.],'true_a':[3.,1.],
                        'true_b':[4.,2.],'pred_L':[61.,31.],'pred_a':[3.,1.],'pred_b':[4.,2.]})
    return frame,manifest,['s1','s2'],targets

def test_minimal_custom_csv_recovers_state_ids_and_order(inputs):
    frame=MODULE['align_predictions'](*inputs,42)
    assert frame.sample_id.tolist()==['s1','s2']
    assert frame.color_a.tolist()==['C1-1','C2-1']
    assert frame.color_b.tolist()==['C3-1','C4-1']

@pytest.mark.parametrize('problem',['duplicate','wrong_state','wrong_seed','wrong_target','nonfinite'])
def test_invalid_predictions_are_rejected(inputs,problem):
    frame,manifest,ids,targets=inputs
    if problem=='duplicate':frame.loc[0,'sample_id']='s1'
    if problem=='wrong_state':frame['color_a']='C12-1'
    if problem=='wrong_seed':frame['training_seed']=0
    if problem=='wrong_target':frame.loc[0,'true_L']=999.
    if problem=='nonfinite':frame.loc[0,'pred_L']=np.inf
    with pytest.raises((ValueError,AssertionError)):
        MODULE['align_predictions'](frame,manifest,ids,targets,42)

def test_both_colour_metrics_are_zero_for_exact_predictions():
    lab=np.array([[10.,2.,3.],[70.,-4.,8.]])
    result,de76,de00=MODULE['metrics'](lab,lab)
    np.testing.assert_array_equal(de76,0)
    np.testing.assert_array_equal(de00,0)
    assert result['de76_mean']==result['de00_mean']==result['mae_Lab']==0
