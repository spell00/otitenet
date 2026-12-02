"""Repeat-level plots of validation-selected configurations; never rank on test."""
import json
import ast
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

FRACTIONS = ['0p0', '0p02', '0p05', '0p1', '0p25', '0p5']


def repeat_frame(selected):
    rows = []
    for _, item in selected.iterrows():
        if item['fraction'] not in FRACTIONS:
            continue
        for split in ('valid', 'test'):
            values = item[f'{split}_scores']
            if isinstance(values, str):
                try:
                    values = json.loads(values)
                except json.JSONDecodeError:
                    values = ast.literal_eval(values)
            for repeat, value in enumerate(values, 1):
                if not np.isfinite(float(value)):
                    continue
                rows.append(dict(fraction=item['fraction'], series=f"{item['model']} [{item['condition']}]",
                                 split=split, repeat=repeat, MCC=float(value),
                                 trial=item['trial'], config_id=item['config_id']))
    return pd.DataFrame(rows, columns=['fraction','series','split','repeat','MCC','trial','config_id'])


def figures(frame, series):
    categories = dict(fraction=FRACTIONS, series=series, split=['valid','test'])
    box = px.box(frame, x='fraction', y='MCC', color='split', facet_col='series',
                 facet_col_wrap=2, points='all', boxmode='group',
                 category_orders=categories, hover_data=['repeat','trial','config_id'],
                 color_discrete_map={'valid':'#636EFA','test':'#EF553B'},
                 title='Repeat distributions — validation and paired test')
    box.update_traces(jitter=.35, pointpos=0, marker_size=6)
    box.update_layout(height=max(400, 330*((len(series)+1)//2)))
    plots = [box]
    colors = {name:px.colors.qualitative.Dark24[i % 24] for i,name in enumerate(series)}
    for split in ('valid','test'):
        # Include missing fractions explicitly: never connect across unfinished cells.
        means = (frame[frame['split'].eq(split)].groupby(['series','fraction'])['MCC'].mean()
                 .reindex(pd.MultiIndex.from_product([series,FRACTIONS],names=['series','fraction']))
                 .rename('MCC').reset_index())
        chart = px.line(means, x='fraction', y='MCC', color='series', markers=True,
                        category_orders=categories, color_discrete_map=colors,
                        title=f'{split.capitalize()} MCC — repeat mean')
        chart.update_traces(connectgaps=False)
        plots.append(chart)
    for chart in plots:
        chart.update_xaxes(type='category', categoryorder='array', categoryarray=FRACTIONS, title='Support fraction')
        chart.update_yaxes(range=[-1,1], title='MCC')
    return plots


def render_fraction_charts(selected):
    st.markdown('#### MCC across support fractions')
    frame = repeat_frame(selected)
    options = sorted(frame['series'].unique())
    key = 'comparison_plot_series'
    if key in st.session_state:
        st.session_state[key] = [v for v in st.session_state[key] if v in options]
    chosen = st.multiselect('Graph columns / experiment series', options, default=options[:4], key=key,
                           help='Click or type to search all available model [condition] columns. Select multiple series.')
    st.caption('Same validation-selected configurations as the table below. Boxes show repeats with individual dots; '
               'validation and test are side-by-side in each model panel. Lines connect repeat means. '
               'Missing fractions remain empty; test scores never select configurations.')
    if not chosen:
        st.info('Select at least one graph column.'); return
    frame = frame[frame['series'].isin(chosen)]
    for index, chart in enumerate(figures(frame, chosen)):
        st.plotly_chart(chart, use_container_width=True, key=f'comparison_fraction_chart_{index}')



def _params_dict(value):
    if isinstance(value, dict):
        return value
    try:
        parsed = json.loads(value or '{}')
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}


def _plain_cnn_transfer_mask(frame):
    if frame.empty:
        return pd.Series(False, index=frame.index)
    def is_baseline(row):
        params = _params_dict(row.get('params', '{}'))
        model = str(row.get('model', '')).strip().lower()
        condition = str(row.get('condition', '')).strip().lower()
        loss = str(params.get('classif_loss', '')).strip().lower()
        dloss = str(params.get('dloss', '')).strip().lower()
        fgsm = str(params.get('fgsm', '')).strip().lower()
        return (
            model == 'cnn transfer'
            and condition == 'vanilla'
            and loss in {'ce', 'cross_entropy', 'cross-entropy'}
            and dloss in {'', 'no', 'none'}
            and fgsm in {'', '0', '0.0', 'false', 'no'}
        )
    return frame.apply(is_baseline, axis=1)


def _method_label(row):
    params = _params_dict(row.get('params', '{}'))
    pieces = [str(row.get('model', '')).strip()]
    condition = str(row.get('condition', '')).strip()
    if condition and condition.lower() != 'vanilla':
        pieces.append(condition)
    loss = str(params.get('classif_loss', '')).strip()
    if loss and loss.lower() not in {'ce'}:
        pieces.append(loss)
    mode = str(params.get('support_triplet_mode', '')).strip()
    support_epochs = params.get('support_final_epochs', 0)
    try:
        enabled = float(support_epochs or 0) > 0
    except (TypeError, ValueError):
        enabled = False
    if enabled and mode:
        pieces.append(mode)
    return ' · '.join([piece for piece in pieces if piece]) or 'Other method'


def baseline_vs_rest_table(candidates):
    """Validation-select plain CNN transfer and the best non-baseline per fraction."""
    if candidates is None or candidates.empty:
        return pd.DataFrame()
    frame = candidates.copy()
    frame = frame[frame['fraction'].isin(FRACTIONS)].copy()
    if frame.empty:
        return pd.DataFrame()
    frame['_valid'] = pd.to_numeric(frame['valid_mcc_mean'], errors='coerce')
    frame['_test'] = pd.to_numeric(frame['test_mcc_mean'], errors='coerce')
    frame['_baseline'] = _plain_cnn_transfer_mask(frame)
    rows = []
    for fraction in FRACTIONS:
        current = frame[frame['fraction'].eq(fraction)].copy()
        if current.empty:
            continue
        baseline = current[current['_baseline'] & current['_valid'].notna()].sort_values(
            ['_valid', 'study', 'trial'], ascending=[False, True, True]
        )
        other = current[~current['_baseline'] & current['_valid'].notna()].sort_values(
            ['_valid', 'study', 'trial'], ascending=[False, True, True]
        )
        if baseline.empty:
            continue
        b = baseline.iloc[0]
        o = other.iloc[0] if not other.empty else None
        b_valid = float(b['_valid']) if pd.notna(b['_valid']) else np.nan
        b_test = float(b['_test']) if pd.notna(b['_test']) else np.nan
        o_valid = float(o['_valid']) if o is not None and pd.notna(o['_valid']) else np.nan
        o_test = float(o['_test']) if o is not None and pd.notna(o['_test']) else np.nan
        rows.append({
            'fraction': fraction,
            'support': f"{float(fraction.replace('p','.'))*100:g}%",
            'baseline_method': 'CNN transfer · CE · vanilla',
            'baseline_valid_mcc': b_valid,
            'baseline_test_mcc': b_test,
            'baseline_valid_sd': float(b['valid_mcc_sd']) if pd.notna(b.get('valid_mcc_sd')) else np.nan,
            'baseline_test_sd': float(b['test_mcc_sd']) if pd.notna(b.get('test_mcc_sd')) else np.nan,
            'other_method': _method_label(o) if o is not None else '—',
            'other_valid_mcc': o_valid,
            'other_test_mcc': o_test,
            'other_valid_sd': float(o['valid_mcc_sd']) if o is not None and pd.notna(o.get('valid_mcc_sd')) else np.nan,
            'other_test_sd': float(o['test_mcc_sd']) if o is not None and pd.notna(o.get('test_mcc_sd')) else np.nan,
            'valid_delta': o_valid - b_valid if np.isfinite(o_valid) and np.isfinite(b_valid) else np.nan,
            'test_delta': o_test - b_test if np.isfinite(o_test) and np.isfinite(b_test) else np.nan,
            'baseline_trial': int(b['trial']),
            'other_trial': int(o['trial']) if o is not None else None,
        })
    return pd.DataFrame(rows)


def render_cnn_transfer_vs_rest(candidates):
    """Two-column, fraction-specific comparison requested for the paper dashboard."""
    table = baseline_vs_rest_table(candidates)
    if table.empty:
        return

    st.markdown('#### CNN transfer baseline vs the rest')
    st.caption(
        'Each support fraction is handled independently. The baseline is plain CNN transfer '
        '(cross-entropy, no FGSM, no domain adaptation). The right-hand method is the best '
        'non-baseline configuration selected by validation MCC only; its paired test MCC is then '
        'reported without using test performance for selection.'
    )

    compact = table[[
        'support','baseline_valid_mcc','baseline_test_mcc','other_method',
        'other_valid_mcc','other_test_mcc','valid_delta','test_delta'
    ]].rename(columns={
        'support':'Support',
        'baseline_valid_mcc':'CNN transfer valid MCC',
        'baseline_test_mcc':'CNN transfer test MCC',
        'other_method':'Best other method',
        'other_valid_mcc':'Best other valid MCC',
        'other_test_mcc':'Best other test MCC',
        'valid_delta':'Valid Δ vs baseline',
        'test_delta':'Test Δ vs baseline',
    })
    st.dataframe(compact, use_container_width=True, hide_index=True)

    plot = table.set_index('support')
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('**Validation MCC**')
        st.bar_chart(plot[['baseline_valid_mcc','other_valid_mcc']].rename(columns={
            'baseline_valid_mcc':'CNN transfer', 'other_valid_mcc':'Best other'
        }))
    with c2:
        st.markdown('**Paired test MCC**')
        st.bar_chart(plot[['baseline_test_mcc','other_test_mcc']].rename(columns={
            'baseline_test_mcc':'CNN transfer', 'other_test_mcc':'Best other'
        }))

    st.markdown('**Two-column comparison at every support fraction**')
    for _, row in table.iterrows():
        st.markdown(f"##### Support {row['support']}")
        left, right = st.columns(2)
        with left:
            st.markdown('**CNN transfer baseline**')
            st.caption('CE · vanilla · no FGSM · no domain adaptation')
            st.metric('Validation MCC', f"{row['baseline_valid_mcc']:.3f}")
            st.metric('Test MCC', f"{row['baseline_test_mcc']:.3f}")
            if np.isfinite(row['baseline_valid_sd']) or np.isfinite(row['baseline_test_sd']):
                st.caption(
                    f"Repeat SD — valid {row['baseline_valid_sd']:.3f} · test {row['baseline_test_sd']:.3f}"
                )
        with right:
            st.markdown('**Best of the rest**')
            st.caption(str(row['other_method']))
            valid_delta = row['valid_delta'] if np.isfinite(row['valid_delta']) else None
            test_delta = row['test_delta'] if np.isfinite(row['test_delta']) else None
            st.metric('Validation MCC', f"{row['other_valid_mcc']:.3f}",
                      delta=f"{valid_delta:+.3f}" if valid_delta is not None else None)
            st.metric('Test MCC', f"{row['other_test_mcc']:.3f}",
                      delta=f"{test_delta:+.3f}" if test_delta is not None else None)
            if np.isfinite(row['other_valid_sd']) or np.isfinite(row['other_test_sd']):
                st.caption(
                    f"Repeat SD — valid {row['other_valid_sd']:.3f} · test {row['other_test_sd']:.3f}"
                )
