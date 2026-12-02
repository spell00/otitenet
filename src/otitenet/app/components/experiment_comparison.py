"""Validation-selected, paired validation/test comparison UI."""
import streamlit as st
from otitenet.app.services.experiment_comparison import select_comparisons, comparison_wide


def render_experiment_comparison(candidates, rejected):
    st.markdown('#### Model comparison — validation selection, paired test evaluation')
    st.caption('Each result is one model and one configuration across all required repeats. '
               'Test scores never choose the winner. Missing experiments are not substituted.')
    protocol=st.selectbox('Evaluation protocol',sorted(candidates['protocol'].unique()),key='comparison_protocol')
    frame=candidates[candidates['protocol'].eq(protocol)]
    protocol_frame=frame.copy()
    models=sorted(frame['model'].unique())
    selected_models=st.multiselect('Models',models,default=[m for m in models if m not in ('CNN scratch','MLP')])
    frame=frame[frame['model'].isin(selected_models)]
    if frame.empty:
        st.info('Select at least one model with completed repeats.'); return
    if protocol != 'patient_inductive_v2':
        st.warning('Legacy results: patient separation is not verified and known filename-split '
                   'runs share patients across splits. Do not interpret these as leakage-free test results.')
    mode=st.radio('Comparison rule',['Independently tuned winners','Matched configuration across fractions'],
                  key='comparison_rule')
    anchor='0p02'
    if mode.startswith('Matched'):
        fractions=sorted(frame['fraction'].unique(),key=lambda v:float(v.replace('p','.')))
        anchor=st.selectbox('Validation-selected anchor fraction',fractions,
                            index=fractions.index(anchor) if anchor in fractions else 0)
        st.caption('The anchor selects a configuration using validation MCC. Only exact configuration '
                   'matches at other fractions appear; this retrospective view is not a prospective ablation.')
    selected=select_comparisons(frame,'matched' if mode.startswith('Matched') else 'tuned',anchor)
    from otitenet.app.components.fraction_charts import render_fraction_charts, render_cnn_transfer_vs_rest
    render_fraction_charts(selected)
    render_cnn_transfer_vs_rest(protocol_frame)
    wide=comparison_wide(selected)
    if not wide.empty:
        wide.columns=[' / '.join(str(v) for v in col if str(v)) if isinstance(col,tuple) else col for col in wide.columns]
    st.dataframe(wide,use_container_width=True,hide_index=True)
    details=['model','condition','fraction','valid_mcc_mean','valid_mcc_sd','test_mcc_mean','test_mcc_sd',
             'repeats','trial','config_id','valid_scores','test_scores','params','study','protocol','selection_split','run_dirs']
    st.dataframe(selected[details],use_container_width=True,hide_index=True)
    st.download_button('Download validation + test comparison',selected.to_csv(index=False),
                       file_name='validation_selected_test_comparison.csv',mime='text/csv')
    if not rejected.empty:
        with st.expander(f'Excluded incomplete or inconsistent trials ({len(rejected)})'):
            st.dataframe(rejected,use_container_width=True,hide_index=True)
