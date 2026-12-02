"""Read-only 0.8/0.9 confidence-abstention tables from prior patient predictions."""
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT=Path("paper_outputs/confidence_cutoffs_20261021")
SUPPORTED={
    "patient-v2-full-20260916": "1 077 configurations historiques (sortie binaire)",
    "four_classes_table1_20261017": "24 configurations sélectionnées (sortie à 4 classes)",
}

@st.cache_data(show_spinner=False)
def _load(path: str,mtime: int) -> pd.DataFrame:
    return pd.read_csv(path)


def render(task: str):
    if task not in SUPPORTED:return
    path=ROOT/"all_models_cutoff_summary.csv"
    if not path.is_file():
        st.info("Les tableaux des seuils de confiance n'ont pas encore été produits.")
        return
    st.subheader("Confidence cutoffs — MCC, accuracy, Brier et couverture")
    st.caption(
        "Comparaison sans réentraînement; 5 répétitions par configuration. "
        "Cutoff = probabilité maximale prédite parmi les classes originales. "
        "Les images sous le seuil sont abstentions. Scores sur la partie conservée seulement. "
        "La sélection doit être basée sur validation, jamais sur test."
    )
    df=_load(str(path),path.stat().st_mtime_ns)
    df=df[df["task"].eq(task)]
    if df.empty:return
    cutoff=st.select_slider(
        "Seuil de probabilité prédite",
        options=[0.,.8,.9],value=.9,
        format_func=lambda x:"Aucun (100 %)" if x==0 else f"{x:.2f}",
        key="audit_confidence_cutoff_"+task,
    )
    valid=df[(df["split"].eq("valid"))&(df["confidence_cutoff"].eq(cutoff))]
    test=df[(df["split"].eq("test"))&(df["confidence_cutoff"].eq(cutoff))]
    join=valid.merge(test,on=["task","configuration","confidence_cutoff","n_repeats"],
                     suffixes=("_valid","_test"),validate="one_to_one")
    order=st.radio(
        "Trier selon validation",
        ["MCC", "Brier"],horizontal=True,key="audit_confidence_rank_"+task,
    )
    col="mcc_mean_valid" if order=="MCC" else "brier_binary_mean_valid"
    join=join.sort_values([col,"configuration"],ascending=[order!="MCC",True])
    st.caption(
        f"{len(join)} configurations; taux de couverture en proportion des images, "
        "MCC et accuracy moyens sur cinq répétitions. Brier binaire : plus petit = meilleur."
    )
    names={
        "configuration":"Modèle","mcc_mean_valid":"MCC valid",
        "mcc_mean_test":"MCC test","accuracy_mean_valid":"Accuracy valid",
        "accuracy_mean_test":"Accuracy test","brier_binary_mean_valid":"Brier valid",
        "brier_binary_mean_test":"Brier test","coverage_mean_valid":"Couverture valid",
        "coverage_mean_test":"Couverture test",
        "n_abstained_sum_valid":"Exclusions valid / 5 répétitions",
        "n_abstained_sum_test":"Exclusions test / 5 répétitions",
    }
    columns=[c for c in names if c in join.columns]
    if task=="four_classes_table1_20261017":
        for key,val in [("brier_fourclass_mean_valid","Brier 4 classes valid"),
                        ("brier_fourclass_mean_test","Brier 4 classes test")]:
            names[key]=val;columns.append(key)
    st.dataframe(join[columns].rename(columns=names),hide_index=True,use_container_width=True)
    selection=st.selectbox("Voir un modèle avec les trois seuils",join["configuration"].tolist(),
                           key="audit_confidence_model_"+task)
    sm=df[df.configuration.eq(selection)].copy()
    compare=sm.pivot(index="confidence_cutoff",columns="split",
        values=["mcc_mean","accuracy_mean","brier_binary_mean","coverage_mean"])
    compare.columns=[f"{metric} {split}" for metric,split in compare.columns]
    st.dataframe(compare, use_container_width=True)
    patient=ROOT/"selected_models_patient_predictions.csv.gz"
    if patient.is_file():
        # One small compressed cache holding only explicitly selected winners.
        z=_load(str(patient),patient.stat().st_mtime_ns)
        z=z[(z.task==task)&(z.configuration==selection)]
        if not z.empty:
            st.download_button(
                "Télécharger les prédictions patient du modèle",
                z.to_csv(index=False).encode(),
                file_name=selection+"_cutoffs_predictions.csv",mime="text/csv",
                key="audit_confidence_patients_"+task,
            )
    with path.open("rb") as f:
        st.download_button("Télécharger les scores de toutes les configurations",
            f.read(),file_name="all_models_cutoff_summary.csv",
            mime="text/csv",key="audit_confidence_all_"+task)
