"""Patient-level binary clinical views of unchanged four-class model predictions."""
from pathlib import Path

import pandas as pd
import streamlit as st

TASK = "four_classes_full_20261019"
BASE = Path("paper_outputs") / TASK / "patient_views"
VIEW_LABELS = {
    "notnormal_vs_rest": "NotNormal vs rest (Wax/Tube grouped with Normal)",
    "notnormal_vs_rest_abstain_wax": "NotNormal vs rest; Wax = wash and reassess",
}


def render(task: str) -> None:
    if str(task) != TASK:
        return
    summary_path = BASE / "summary_by_configuration.csv"
    if not summary_path.is_file():
        st.info("Les nouveaux scores NotNormal vs rest seront affichés après le premier calcul.")
        return

    df = pd.read_csv(summary_path)
    if df.empty:
        return
    st.subheader("Scores cliniques dérivés — classifieur 4 classes")
    st.caption(
        "Le réseau et ses prédictions restent à 4 classes. Pour l'évaluation NotNormal vs rest, "
        "Normal, Wax et Tube sont regroupés dans le groupe négatif (appelé Normal ici). "
        "Tube n'est pas cliniquement normal : le nombre de prédictions Tube reste indiqué. "
        "Le score avec abstention retire seulement les prédictions Wax de son dénominateur, "
        "sans perdre leur décompte. Classement par MCC VALIDATION uniquement."
    )

    view = st.selectbox(
        "Évaluation",
        list(VIEW_LABELS),
        format_func=lambda x: VIEW_LABELS[x],
        key="fourclass_derived_view",
    )
    selected = df[df["view"].eq(view)].copy()
    vals = selected[selected["split"].eq("valid")].copy()
    tests = selected[selected["split"].eq("test")].copy()
    if vals.empty or tests.empty:
        st.info("En attente de scores complets sur validation et test.")
        return
    use = [
        "configuration", "mcc_mean", "mcc_sd", "accuracy_mean", "coverage_mean",
        "n_scored_over_repeats", "n_abstained_over_repeats", "pred_wax_over_repeats",
        "pred_tube_over_repeats",
    ]
    ranked = vals[["configuration", "fraction", "family", "condition"] +
                  [c for c in use if c != "configuration"]].merge(
        tests[use], on="configuration", suffixes=("_valid", "_test"),
        validate="one_to_one"
    )
    ranked = ranked.sort_values(
        ["mcc_mean_valid", "configuration"], ascending=[False, True]
    )
    ranked.rename(columns={
        "configuration": "Modèle",
        "fraction": "Support",
        "family": "Famille",
        "condition": "Condition",
        "mcc_mean_valid": "MCC valid",
        "mcc_sd_valid": "SD MCC valid",
        "mcc_mean_test": "MCC test",
        "mcc_sd_test": "SD MCC test",
        "accuracy_mean_valid": "Accuracy valid",
        "accuracy_mean_test": "Accuracy test",
        "coverage_mean_valid": "Couverture valid",
        "coverage_mean_test": "Couverture test",
        "n_abstained_over_repeats_valid": "Wax à laver valid (5 répétitions)",
        "n_abstained_over_repeats_test": "Wax à laver test (5 répétitions)",
        "pred_tube_over_repeats_valid": "Tube prédits valid",
        "pred_tube_over_repeats_test": "Tube prédits test",
    }, inplace=True)
    show_cols = [
        "Modèle", "Support", "Famille", "Condition", "MCC valid", "MCC test",
        "Accuracy valid", "Accuracy test", "Couverture valid", "Couverture test",
        "Wax à laver valid (5 répétitions)", "Wax à laver test (5 répétitions)",
        "Tube prédits valid", "Tube prédits test",
    ]
    st.caption(
        f"{len(ranked)} configurations avec 5 répétitions, valid et test. "
        "Les nombres de patients exclus sont des comptes cumulés sur les 5 répétitions."
    )
    st.dataframe(ranked[show_cols], use_container_width=True, hide_index=True)
    pick = st.selectbox(
        "Prédictions individuelles (5 répétitions, valid + test)",
        ranked["Modèle"].tolist(),
        key="fourclass_derived_model",
    )
    row = selected[selected["configuration"].eq(pick)].iloc[0]
    patient_path = Path(str(row["patients_csv"]))
    if not patient_path.is_file():
        st.warning(f"Fichier de prédictions individuelles introuvable : {patient_path}")
        return
    patient_df = pd.read_csv(patient_path)
    st.caption(
        "Toutes les observations sont conservées, même celles exclues du score "
        "avec abstention; leurs étiquettes originales ne sont pas modifiées."
    )
    st.dataframe(
        patient_df[[
            "repeat", "split", "patient_image", "true_four_class",
            "pred_four_class", "true_binary", "pred_binary",
            "needs_ear_washing", "included_when_abstaining",
        ]], use_container_width=True, hide_index=True
    )
    st.download_button(
        "Télécharger les prédictions patient (CSV)",
        data=patient_path.read_bytes(),
        file_name=patient_path.name,
        mime="text/csv",
        key="fourclass_derived_download",
    )
